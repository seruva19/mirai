"""Contracts for routed SharQ NVFP4 activation decomposition."""

from __future__ import annotations

import builtins
import importlib
import sys
import types
from itertools import product

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    _decode_e2m1,
    _decode_e4m3,
    _unpack_nibbles,
    dequantize_microscaling,
    quantize_microscaling,
)
from mirai.core.models.compressed_weights.quantization.sharq_fp4 import (
    SharQBackend,
    _dense_activation_payload,
    _load_native_provider,
    _mask,
    prepare_sharq_activation,
    sharq_decompose,
    sharq_grouped_fp4,
    sharq_weight_scale_views,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.moe.runtime import gemm
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


def _payload(k=32, n=8):
    torch.manual_seed(19)
    packed = [quantize_microscaling("nvfp4", torch.randn(n, k) * scale) for scale in (1, 2, 4)]
    return GroupedFP4Payload(torch.stack([x[0] for x in packed]), torch.stack([x[1] for x in packed]),
                             torch.stack([x[2] for x in packed]), packed[0][3])


def test_native_provider_rejects_official_extension_as_implicit_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", None)
    official = types.SimpleNamespace(
        fused_sparse_residual_quantize_x=lambda *args: pytest.fail("unexpected fallback")
    )
    monkeypatch.setitem(sys.modules, "sharq_ops", official)
    with pytest.raises(RuntimeError, match="prepared_nvfp4_v1"):
        _load_native_provider()

    def legacy_provider(*args):
        return None

    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(prepared_nvfp4_v1=None, grouped_nvfp4_v1=legacy_provider),
    )
    name, provider = _load_native_provider()
    assert name == "grouped_nvfp4_v1" and provider is legacy_provider

    def prepared_provider(*args):
        return None

    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(
            prepared_nvfp4_v1=prepared_provider,
            grouped_nvfp4_v1=legacy_provider,
        ),
    )
    name, provider = _load_native_provider()
    assert name == "prepared_nvfp4_v1" and provider is prepared_provider
    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="legacy grouped_nvfp4_v1"):
        _load_native_provider()


def test_legacy_provider_keeps_grouped_boundary_when_prepared_entrypoint_is_absent(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    payload = _shared_sharq_payload()
    rows = torch.randn(3, 128, dtype=torch.float32).to(torch.bfloat16)
    calls = []

    def legacy_provider(inputs, codes, sparse, dense, global_scales, ends):
        calls.append((inputs, codes, sparse, dense, global_scales, ends))
        return torch.zeros((inputs.shape[0], payload.meta.shape[0]), dtype=inputs.dtype)

    monkeypatch.setattr(sharq_fp4, "_require_sm120_device", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(prepared_nvfp4_v1=None, grouped_nvfp4_v1=legacy_provider),
    )
    result = sharq_fp4._native_forward(rows, payload, (1, 1, 3), "pair48")
    assert result.shape == (3, payload.meta.shape[0]) and result.dtype == torch.bfloat16
    assert len(calls) == 1
    inputs, codes, sparse, dense, global_scales, ends = calls[0]
    expected_views = sharq_weight_scale_views(payload)
    assert inputs is rows and codes is payload.codes and ends == (1, 1, 3)
    assert sparse.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
    assert dense.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
    assert global_scales is payload.global_scales
    assert sparse.stride(-1) == 2 and torch.equal(sparse, expected_views.sparse)
    assert torch.equal(dense, expected_views.dense)


def test_native_backend_probe_reports_official_numerical_incompatibility(monkeypatch):
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (12, 0))
    monkeypatch.setattr(gemm.importlib.util, "find_spec", lambda name: None)
    device = types.SimpleNamespace(type="cuda")
    probe = gemm.probe_backend("sharq_nvfp4_sm120", device=device)
    assert not probe.available
    assert "mirai_sharq_provider.prepared_nvfp4_v1" in probe.reason
    assert "legacy grouped_nvfp4_v1" in probe.reason
    assert "different activation quantization" in probe.reason
    assert "rounds to BF16 before the residual" in probe.reason
    monkeypatch.setattr(
        gemm.importlib.util,
        "find_spec",
        lambda name: object() if name == "mirai_sharq_provider" else None,
    )
    assert gemm.probe_backend("sharq_nvfp4_sm120", device=device).available
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (8, 0))
    assert not gemm.probe_backend("sharq_nvfp4_sm120", device=device).available


def _shared_sharq_payload(n=32, k=128):
    from mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact import (
        quantize_sharq_shared_weight,
    )

    encoded = [
        quantize_sharq_shared_weight(torch.randn(n, k), max_elements=n * k)
        for _ in range(3)
    ]
    return GroupedFP4Payload(
        torch.stack([value[0] for value in encoded]),
        torch.stack([value[1] for value in encoded]),
        torch.stack([value[2] for value in encoded]),
        encoded[0][3],
    )


def _install_cpu_prepared_native_mocks(monkeypatch, *, dense_result):
    from mirai.core.models.compressed_weights.quantization import native_fp4, sharq_fp4

    class Packed:
        def __init__(self, codes, rows, columns, padded_rows):
            self.codes = codes
            self.rows = rows
            self.columns = columns
            self.padded_rows = padded_rows

        def t(self):
            return self

    def native_payload(codes, scales, rows, columns, *, block_size, scale_dtype,
                       padded_rows, padded_columns):
        assert block_size == 16 and padded_columns % 128 == 0
        return Packed(codes, rows, columns, padded_rows), scales

    def scaled_mm(a, b, sa, sb, *, out_dtype, use_fast_accum):
        assert out_dtype == torch.float32 and not use_fast_accum
        return torch.full(
            (a.padded_rows, b.padded_rows), dense_result,
            dtype=torch.float32, device=a.codes.device,
        )

    monkeypatch.setattr(sharq_fp4, "_require_sm120_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gemm, "probe_backend",
        lambda *args, **kwargs: types.SimpleNamespace(available=True, reason="mock"),
    )
    monkeypatch.setattr(native_fp4, "_native_payload", native_payload)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm, raising=False)
    monkeypatch.setattr(torch, "float8_e4m3fn", object(), raising=False)


def test_prepared_provider_receives_compact_inputs_and_skips_empty_group(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    _install_cpu_prepared_native_mocks(monkeypatch, dense_result=0.0)
    payload = _shared_sharq_payload()
    rows = torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128).to(torch.bfloat16)
    calls = []

    def prepared_provider(activation_codes, pair_ids, activation_scales, weight_codes,
                          weight_scales):
        calls.append((activation_codes, pair_ids, activation_scales, weight_codes, weight_scales))
        return torch.zeros(
            (activation_codes.shape[0], payload.meta.shape[0]),
            dtype=torch.float32, device=activation_codes.device,
        )

    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(
            prepared_nvfp4_v1=prepared_provider,
            grouped_nvfp4_v1=lambda *args: pytest.fail("prepared entrypoint must take priority"),
        ),
    )
    result = sharq_fp4._native_forward(rows, payload, (1, 1, 3), "pair48")
    assert result.shape == (3, payload.meta.shape[0]) and result.dtype == torch.bfloat16
    assert len(calls) == 2
    for (codes, ids, scales, weight_codes, weight_scales), expert, source in (
        (calls[0], 0, rows[:1]),
        (calls[1], 2, rows[1:]),
    ):
        expected = prepare_sharq_activation(source, selector="pair48")
        assert torch.equal(codes, expected.pair48_sparse.packed_codes)
        assert torch.equal(ids, expected.pair48_sparse.pair_ids)
        assert torch.equal(scales, expected.sparse_scale_codes_q32)
        assert weight_codes.data_ptr() == payload.codes[expert].data_ptr()
        assert weight_scales.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
        assert weight_scales.shape == (payload.meta.shape[0], payload.meta.shape[1] // 32)
        assert weight_scales.stride(-1) == 2


def test_prepared_provider_combines_sparse_and_residual_before_bf16(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    _install_cpu_prepared_native_mocks(monkeypatch, dense_result=-0.999)
    base = _shared_sharq_payload()
    payload = GroupedFP4Payload(
        base.codes, base.scales, torch.ones_like(base.global_scales), base.meta,
        base.nvfp4_scale_rule,
    )
    rows = torch.full((1, 128), 2688.0, dtype=torch.bfloat16)

    def prepared_provider(activation_codes, pair_ids, activation_scales, weight_codes,
                          weight_scales):
        return torch.ones(
            (activation_codes.shape[0], payload.meta.shape[0]),
            dtype=torch.float32, device=activation_codes.device,
        )

    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(prepared_nvfp4_v1=prepared_provider),
    )
    result = sharq_fp4._native_forward(rows, payload, (1, 1, 1), "pair48")
    rounded_branches = torch.tensor([1.0, -0.999], dtype=torch.float32).to(torch.bfloat16)
    assert (rounded_branches[0] + rounded_branches[1]).item() == 0.0
    assert torch.count_nonzero(result) == result.numel()
    expected = torch.full_like(result, 0.001)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("invalid_output", ["shape", "device", "dtype"])
def test_prepared_provider_invalid_output_does_not_retry_legacy(monkeypatch, invalid_output):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    _install_cpu_prepared_native_mocks(monkeypatch, dense_result=0.0)
    payload = _shared_sharq_payload()
    rows = torch.ones((1, 128), dtype=torch.bfloat16)
    legacy_calls = []

    def prepared_provider(activation_codes, pair_ids, activation_scales, weight_codes,
                          weight_scales):
        shape = (1, payload.meta.shape[0])
        if invalid_output == "shape":
            return torch.zeros((1, payload.meta.shape[0] + 1), dtype=torch.float32)
        if invalid_output == "device":
            return torch.zeros(shape, dtype=torch.float32, device="meta")
        return torch.zeros(shape, dtype=torch.bfloat16)

    def legacy_provider(*args):
        legacy_calls.append(args)
        return torch.zeros((1, payload.meta.shape[0]), dtype=torch.bfloat16)

    monkeypatch.setattr(sharq_fp4, "_require_sm120_device", lambda *args, **kwargs: None)
    monkeypatch.setitem(
        sys.modules, "mirai_sharq_provider",
        types.SimpleNamespace(
            prepared_nvfp4_v1=prepared_provider,
            grouped_nvfp4_v1=legacy_provider,
        ),
    )
    with pytest.raises(RuntimeError, match="prepared SM120 provider returned an incompatible output"):
        sharq_fp4._native_forward(rows, payload, (1, 1, 1), "pair48")
    assert legacy_calls == []


def test_dense_backend_probe_checks_hardware_and_torch_surface(monkeypatch):
    device = types.SimpleNamespace(type="cuda")
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (12, 0))
    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(torch, "float8_e4m3fn", object(), raising=False)
    assert gemm.probe_backend("sharq_nvfp4_dense_sm120", device=device).available
    monkeypatch.setattr(torch, "_scaled_mm", None)
    assert "PyTorch" in gemm.probe_backend("sharq_nvfp4_dense_sm120", device=device).reason
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (10, 0))
    assert "SM120" in gemm.probe_backend("sharq_nvfp4_dense_sm120", device=device).reason
    assert "CUDA device" in gemm.probe_backend(
        "sharq_nvfp4_dense_sm120", device=types.SimpleNamespace(type="cpu")
    ).reason


def _decode_pair48_preparation(prepared, *, k):
    pair48 = prepared.pair48_sparse
    assert pair48 is not None
    rows, blocks, _ = pair48.packed_codes.shape
    retained_codes = _unpack_nibbles(pair48.packed_codes).reshape(rows, blocks, 8, 2)
    lane_offsets = torch.arange(2, device=pair48.packed_codes.device).reshape(1, 1, 1, 2)
    positions = (pair48.pair_ids.long().unsqueeze(-1) * 2 + lane_offsets).reshape(
        rows, blocks, 16
    )
    logical_codes = torch.zeros(
        (rows, blocks, 32), dtype=torch.uint8, device=pair48.packed_codes.device
    )
    logical_codes.scatter_(2, positions, retained_codes.reshape(rows, blocks, 16))
    sparse_scale = _decode_e4m3(prepared.sparse_scale_codes_q32) * prepared.global_scale
    sparse = (_decode_e2m1(logical_codes) * sparse_scale.unsqueeze(-1)).reshape(rows, -1)[:, :k]

    residual_codes = _unpack_nibbles(prepared.residual_codes_q16)
    residual_scale = _decode_e4m3(prepared.residual_scale_codes_q16) * prepared.global_scale
    residual = (_decode_e2m1(residual_codes) * residual_scale.unsqueeze(-1)).reshape(rows, -1)[:, :k]
    return sparse, residual


def test_pair48_logical_preparation_reconstructs_reference_with_zero_ties():
    rows = torch.zeros((2, 64), dtype=torch.float32)
    rows[0, 0] = 10.0  # Pair 0 wins; tied zero-valued pair 1 must still be retained.
    rows[0, 8:16] = 1.0  # Equal candidate scores select the first two pairs.
    rows[0, 34] = 2.0  # Pair 1 wins by score, but emitted IDs remain ascending.

    prepared = prepare_sharq_activation(rows, selector="pair48")
    pair48 = prepared.pair48_sparse
    assert pair48 is not None
    assert prepared.sparse_codes_q32.shape == (2, 2, 16)
    assert prepared.sparse_scale_codes_q32.shape == (2, 2)
    assert prepared.residual_codes_q16.shape == (2, 4, 8)
    assert prepared.residual_scale_codes_q16.shape == (2, 4)
    assert pair48.packed_codes.shape == (2, 2, 8)
    assert pair48.pair_ids.shape == (2, 2, 8)
    assert pair48.packed_codes.dtype == torch.uint8
    assert pair48.pair_ids.dtype == torch.uint8
    assert prepared.sparse_scale_codes_q32.dtype == torch.uint8
    assert prepared.residual_codes_q16.dtype == torch.uint8
    assert prepared.residual_scale_codes_q16.dtype == torch.uint8
    assert prepared.global_scale.dtype == torch.float32 and prepared.global_scale.ndim == 0

    expected_first_block_ids = torch.tensor([0, 1, 4, 5, 8, 9, 12, 13], dtype=torch.uint8)
    assert torch.equal(pair48.pair_ids[0, 0], expected_first_block_ids)
    assert torch.equal(pair48.pair_ids[1, 0], expected_first_block_ids)
    assert pair48.pair_ids[0, 1, :2].tolist() == [0, 1]
    assert torch.all(pair48.pair_ids[..., 1:] > pair48.pair_ids[..., :-1])
    # Pair 1 is selected despite both lanes quantizing to zero; its ID remains
    # present between pair 0 and the following selector group.
    retained_nibbles = _unpack_nibbles(pair48.packed_codes)
    assert retained_nibbles[0, 0, 2:4].tolist() == [0, 0]
    assert torch.count_nonzero(pair48.pair_ids[1, 0]) > 0  # selected all-zero ties

    sparse, residual = _decode_pair48_preparation(prepared, k=rows.shape[1])
    reference = sharq_decompose(rows, selector="pair48")
    torch.testing.assert_close(sparse, reference.sparse, rtol=0, atol=0)
    torch.testing.assert_close(residual, reference.residual, rtol=0, atol=0)

    dense_only = prepare_sharq_activation(
        rows, selector="pair48", include_pair48_sparse=False
    )
    assert dense_only.pair48_sparse is None
    assert torch.equal(dense_only.sparse_codes_q32, prepared.sparse_codes_q32)
    assert torch.equal(dense_only.sparse_scale_codes_q32, prepared.sparse_scale_codes_q32)
    assert torch.equal(dense_only.residual_codes_q16, prepared.residual_codes_q16)
    assert torch.equal(dense_only.residual_scale_codes_q16, prepared.residual_scale_codes_q16)
    assert torch.equal(dense_only.global_scale, prepared.global_scale)


def test_pair48_logical_preparation_preserves_ragged_row_tail():
    rows = torch.arange(-35, 35, dtype=torch.float32).reshape(2, 35)
    prepared = prepare_sharq_activation(rows, selector="pair48")
    sparse, residual = _decode_pair48_preparation(prepared, k=35)
    reference = sharq_decompose(rows, selector="pair48")
    torch.testing.assert_close(sparse, reference.sparse, rtol=0, atol=0)
    torch.testing.assert_close(residual, reference.residual, rtol=0, atol=0)


@pytest.mark.parametrize("selector", ["element24", "pair48"])
def test_dense_activation_codes_match_reference_and_duplicate_sparse_scales(selector):
    torch.manual_seed(132)
    examples = [torch.randn(3, 96), torch.zeros(2, 96), torch.ones(1, 96)]
    examples[0][0, 0] = 100.0
    examples[0][0, 32] = 2.0 ** -20
    for rows in examples:
        packed = _dense_activation_payload(rows, selector=selector)
        reference = sharq_decompose(rows, selector=selector)
        meta = MicroscalingMeta("nvfp4", 16, tuple(rows.shape), 0)
        sparse = dequantize_microscaling(packed.sparse_codes, packed.sparse_scales,
                                         packed.global_scale, meta, dtype=torch.float32, device=rows.device)
        residual = dequantize_microscaling(packed.residual_codes, packed.residual_scales,
                                           packed.global_scale, meta, dtype=torch.float32, device=rows.device)
        torch.testing.assert_close(sparse, reference.sparse, rtol=0, atol=0)
        torch.testing.assert_close(residual, reference.residual, rtol=0, atol=0)
        scales = packed.sparse_scales.reshape(rows.shape[0], -1)
        assert torch.equal(scales[:, 0::2], scales[:, 1::2])


def test_dense_and_provider_backends_dispatch_separately(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    calls = []

    def provider(rows, payload, ends, selector):
        calls.append(("provider", ends, selector))
        return rows.new_zeros((rows.shape[0], payload.meta.shape[0]))

    def dense(rows, payload, ends, selector):
        calls.append(("dense", ends, selector))
        return rows.new_zeros((rows.shape[0], payload.meta.shape[0]))

    monkeypatch.setattr(sharq_fp4, "_native_forward", provider)
    monkeypatch.setattr(sharq_fp4, "_dense_native_forward", dense)
    payload = _payload()
    rows = torch.randn(3, 32, requires_grad=True)
    ends = torch.tensor([2, 2, 3])
    sharq_grouped_fp4(rows, payload, ends, selector="pair48", native=True)
    sharq_grouped_fp4(rows, payload, ends, selector="element24", backend=SharQBackend.SM120_DENSE)
    assert calls == [("provider", (2, 2, 3), "pair48"), ("dense", (2, 2, 3), "element24")]
    with pytest.raises(ValueError, match="cannot both"):
        sharq_grouped_fp4(rows, payload, ends, native=True, backend=SharQBackend.SM120_DENSE)
    with pytest.raises(ValueError, match="unknown SharQ backend"):
        sharq_grouped_fp4(rows, payload, ends, backend="missing")


def test_dense_executor_uses_two_products_per_nonempty_expert(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import native_fp4, sharq_fp4
    from mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact import quantize_sharq_shared_weight

    torch.manual_seed(133)
    encoded = [quantize_sharq_shared_weight(torch.randn(37, 96) * scale, max_elements=3552)
               for scale in (1, 2, 4)]
    payload = GroupedFP4Payload(torch.stack([x[0] for x in encoded]),
                                torch.stack([x[1] for x in encoded]),
                                torch.stack([x[2] for x in encoded]), encoded[0][3])
    calls = []

    class Packed:
        def __init__(self, codes, rows, columns, padded_rows):
            self.codes, self.rows, self.columns, self.padded_rows = codes, rows, columns, padded_rows

        def t(self):
            return self

    def native_payload(codes, scales, rows, columns, *, block_size, scale_dtype, padded_rows, padded_columns):
        assert block_size == 16 and padded_columns == 128
        return Packed(codes, rows, columns, padded_rows), scales

    def scaled_mm(a, b, sa, sb, *, out_dtype, use_fast_accum):
        assert out_dtype == torch.float32 and not use_fast_accum
        calls.append((a, b, sa, sb))
        def decode(value, scales):
            meta = MicroscalingMeta("nvfp4", 16, (value.rows, value.columns), 0)
            return dequantize_microscaling(value.codes, scales, torch.tensor(1.0), meta,
                                          dtype=torch.float32, device=torch.device("cpu"))
        product = decode(a, sa) @ decode(b, sb).t()
        return F.pad(product, (0, b.padded_rows - b.rows, 0, a.padded_rows - a.rows))

    monkeypatch.setattr(gemm, "probe_backend", lambda *args, **kwargs: types.SimpleNamespace(available=True))
    monkeypatch.setattr(native_fp4, "_native_payload", native_payload)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm, raising=False)
    monkeypatch.setattr(torch, "float8_e4m3fn", object(), raising=False)
    rows = torch.randn(5, 96)
    boundaries = torch.tensor([2, 2, 5])
    actual = sharq_grouped_fp4(rows, payload, boundaries, selector="pair48", backend=SharQBackend.SM120_DENSE)
    reference = sharq_grouped_fp4(rows, payload, boundaries, selector="pair48")
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-5)
    assert len(calls) == 4
    for first, second, expert in ((calls[0], calls[1], 0), (calls[2], calls[3], 2)):
        assert first[1] is second[1]
        assert first[1].codes.data_ptr() == payload.codes[expert].data_ptr()
        scales = first[2].reshape(-1, 6)
        assert torch.equal(scales[:, 0::2], scales[:, 1::2])
    assert sharq_fp4._dense_native_forward(rows[:0], payload, (0, 0, 0), "pair48").shape == (0, 37)
    assert len(calls) == 4


def test_dense_backend_is_selected_by_compressed_expert_route(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    calls = []
    monkeypatch.setattr(gemm, "probe_backend", lambda *args, **kwargs: types.SimpleNamespace(available=True))
    monkeypatch.setattr(sharq_fp4, "_dense_native_forward", lambda rows, payload, ends, selector:
                        calls.append((ends, selector)) or rows.new_zeros((rows.shape[0], payload.meta.shape[0])))
    monkeypatch.setattr(sharq_fp4, "_native_forward", lambda *args: pytest.fail("unexpected provider dispatch"))
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 32, 32))
    policy = MoEOptimizationPolicy(moe_gemm_backend_forward="sharq_nvfp4_dense_sm120",
                                   sharq_activation_decomp=True, sharq_selector="element24")
    with active_moe_optimization_policy(policy):
        result = host.run_direct_routed(torch.randn(3, 32), torch.ones(3, 1), torch.tensor([[0], [2], [2]]))
    assert result.shape == (3, 32)
    assert len(calls) == 3 and all(selector == "element24" for _, selector in calls)


def test_pair48_small_group_decodes_to_zero():
    rows = torch.zeros((1, 128), dtype=torch.bfloat16)
    rows[0, 0], rows[0, 32] = 1.0, 2.0 ** -20
    result = sharq_decompose(rows, selector="pair48")
    assert result.sparse[0, 32].item() == 0.0
    assert result.residual[0, 32].item() == 0.0
    scale = rows.float().abs().amax() / (448.0 * 6.0)
    normalized = (rows.float() / scale).to(torch.bfloat16)
    assert normalized[0, 32].item() / (2.0 ** -9) == 1.3125


def test_element_and_pair_selectors_ties_and_partial_tuple():
    x = torch.tensor([[2., -2., 2., -2., 1., 5., 4., 3., 1.]])
    element = sharq_decompose(x, selector="element24")
    pair = sharq_decompose(x, selector="pair48")
    assert element.mask.tolist() == [[True, True, False, False, False, True, True, False, True]]
    assert pair.mask.tolist() == [[False, False, False, False, True, True, True, True, True]]
    equal_pairs = sharq_decompose(torch.ones(1, 8), selector="pair48").mask
    assert equal_pairs.tolist() == [[True, True, True, True, False, False, False, False]]
    assert torch.all(element.sparse[~element.mask] == 0)
    assert torch.all(pair.sparse[~pair.mask] == 0)


def _stable_sorted_mask(rows, selector):
    group = 4 if selector == "element24" else 8
    padded = F.pad(rows.float(), (0, (-rows.shape[1]) % group))
    if selector == "element24":
        scores = padded.abs().reshape(rows.shape[0], -1, 4)
    else:
        scores = padded.abs().reshape(rows.shape[0], -1, 4, 2).amax(dim=-1)
    selected = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :2]
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
    if selector == "pair48":
        mask = mask.repeat_interleave(2, dim=-1)
    return mask.reshape(rows.shape[0], -1)[:, :rows.shape[1]]


@pytest.mark.parametrize("selector", ["element24", "pair48"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [*range(1, 18), 23, 24, 25, 31, 32, 33])
def test_selector_matches_stable_sort_for_ties_and_ragged_lengths(selector, dtype, k):
    levels = torch.tensor(list(product(range(4), repeat=4)), dtype=dtype)
    signs = torch.tensor([1, -1, 1, -1], dtype=dtype)
    if selector == "element24":
        block = levels * signs
    else:
        block = torch.stack((levels * signs, -levels * signs * 0.5), dim=-1).reshape(-1, 8)
    rows = torch.cat([block.roll(shifts=i, dims=-1) for i in range(9)], dim=-1)[:, :k]
    assert torch.equal(_mask(rows, selector), _stable_sorted_mask(rows, selector))


@pytest.mark.parametrize("selector", ["element24", "pair48"])
def test_selector_matches_stable_sort_when_float_conversion_overflows(selector):
    rows = torch.tensor([[1e300, -1e300, 3.0, -2.0, 0.0, 1e300, -1e300, 0.0, 0.0]], dtype=torch.float64)
    assert torch.equal(_mask(rows, selector), _stable_sorted_mask(rows, selector))


def test_residual_uses_decoded_sparse_and_outlier_fixture():
    x = torch.ones(1, 32)
    x[0, 0] = 100.0
    parts = sharq_decompose(x)
    assert torch.any((x * parts.mask) != parts.sparse)
    from_decoded = x - parts.sparse
    wrong = x - x * parts.mask
    assert not torch.equal(from_decoded, wrong)
    assert torch.any(parts.residual[parts.mask] != 0)
    dense = dequantize_microscaling(*quantize_microscaling("nvfp4", x), dtype=x.dtype, device=x.device)
    assert (x - (parts.sparse + parts.residual)).square().sum() < (x - dense).square().sum()


def test_sparse_scale_group_is_32_logical_channels():
    x = torch.ones(1, 32)
    x[0, 0] = 100.0
    parts = sharq_decompose(x)
    assert torch.count_nonzero(parts.sparse[0, 16:]) == 0
    assert torch.count_nonzero(parts.residual[0, 16:]) > 0


def test_weight_views_preserve_codes_and_per_expert_global_scales():
    payload = _payload()
    scales = payload.scales.reshape(3, 8, 2).clone()
    scales[..., 1] = scales[..., 0]
    compatible = GroupedFP4Payload(payload.codes, scales.reshape(3, -1), payload.global_scales, payload.meta)
    views = sharq_weight_scale_views(compatible)
    assert views.dense.shape == (3, 8, 2)
    assert views.sparse.shape == (3, 8, 1)
    assert views.global_scales.data_ptr() == payload.global_scales.data_ptr()
    assert compatible.codes.data_ptr() == payload.codes.data_ptr()
    assert torch.equal(views.sparse[..., 0], views.dense[..., 0])
    incompatible = scales.clone()
    incompatible[0, 0, 1] = 0 if incompatible[0, 0, 0] != 0 else 1
    with pytest.raises(ValueError, match="equal adjacent"):
        sharq_weight_scale_views(GroupedFP4Payload(payload.codes, incompatible.reshape(3, -1), payload.global_scales, payload.meta))


def test_empty_groups_ste_and_unsupported_geometry():
    payload = _payload(k=33)
    empty = torch.empty(0, 33, requires_grad=True)
    y = sharq_grouped_fp4(empty, payload, torch.tensor([0, 0, 0]))
    y.sum().backward()
    assert y.shape == (0, 8) and empty.grad.shape == empty.shape
    assert sharq_decompose(empty).mask.shape == (0, 33)
    with pytest.raises(ValueError, match="row-aligned"):
        sharq_weight_scale_views(payload)
    with pytest.raises(RuntimeError, match="SM120"):
        sharq_grouped_fp4(torch.randn(1, 33), payload, torch.tensor([1, 1, 1]), selector="pair48", native=True)
    with pytest.raises(ValueError, match="reduction dimension"):
        sharq_grouped_fp4(torch.randn(1, 32), payload, torch.tensor([1, 1, 1]))
    with pytest.raises(ValueError, match="finite"):
        sharq_decompose(torch.tensor([[float("nan")]]))


def test_frozen_dense_weight_is_not_saved_for_backward():
    payload = _payload(k=32)
    x = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
        y = sharq_grouped_fp4(x, payload, torch.tensor([2, 2, 4]))
    assert not any(t.dtype == torch.bfloat16 and tuple(t.shape) == (8, 32) for t in saved)
    y.float().sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("selector", ["element24", "pair48"])
def test_full_routed_mlp_output_loss_and_gradients(selector):
    torch.manual_seed(51)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    weights = {key: torch.randn(3, 32, 32) / 8 for key in ("w1", "w2", "w3")}
    for key, weight in weights.items():
        host.load_dense_weight(key, weight)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_a.normal_(0, 0.1)
        adapter.lora_b.normal_(0, 0.1)
    x = torch.randn(5, 32, requires_grad=True)
    scores = torch.randn(5, 2, requires_grad=True)
    indices = torch.tensor([[0, 2], [2, 0], [0, 2], [2, 0], [2, 0]])
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    ar, br = adapter.lora_a.detach().clone().requires_grad_(), adapter.lora_b.detach().clone().requires_grad_()
    policy = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref",
                                   sharq_activation_decomp=True, sharq_selector=selector)
    with active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(x, scores, indices)

    def project(rows, key, expert):
        parts = sharq_decompose(rows, selector=selector)
        reconstructed = parts.sparse + parts.residual
        ste = rows + (reconstructed - rows).detach()
        encoded = quantize_microscaling("nvfp4", weights[key][expert])
        decoded = dequantize_microscaling(*encoded, dtype=torch.float32, device=rows.device)
        result = ste @ decoded.t()
        if key == "w1":
            result = result + F.linear(F.linear(rows, ar[expert]), br[expert])
        return result

    expected = torch.zeros_like(xr)
    for expert in (0, 2):
        token_ids, slots = torch.where(indices == expert)
        rows = xr.index_select(0, token_ids)
        hidden = F.silu(project(rows, "w1", expert)) * project(rows, "w3", expert)
        projected = project(hidden, "w2", expert)
        expected = expected.index_add(0, token_ids, projected * sr[token_ids, slots].unsqueeze(-1))
    loss, loss_ref = actual.square().mean(), expected.square().mean()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(loss, loss_ref, rtol=2e-5, atol=2e-5)
    grads = torch.autograd.grad(loss, (x, scores, adapter.lora_a, adapter.lora_b))
    refs = torch.autograd.grad(loss_ref, (xr, sr, ar, br))
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref, rtol=3e-5, atol=3e-5)
    assert torch.count_nonzero(grads[2][1]) == 0 and torch.count_nonzero(grads[3][1]) == 0


def test_default_config_and_disabled_route():
    assert TrainingConfig.from_dict({}).memory.sharq_activation_decomp is False
    torch.manual_seed(63)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 32, 32) / 8)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_b.normal_()
    x, scores = torch.randn(3, 32, requires_grad=True), torch.ones(3, 1, requires_grad=True)
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    indices = torch.tensor([[0], [2], [0]])
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref")):
        baseline = host.run_direct_routed(x, scores, indices)
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref", sharq_activation_decomp=False, sharq_selector="pair48")):
        disabled = host.run_direct_routed(xr, sr, indices)
    torch.testing.assert_close(disabled, baseline, rtol=0, atol=0)
    grads = torch.autograd.grad(baseline.square().sum(), (x, scores, adapter.lora_a, adapter.lora_b))
    refs = torch.autograd.grad(disabled.square().sum(), (xr, sr, adapter.lora_a, adapter.lora_b))
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="boolean"):
        TrainingConfig.from_dict({"memory": {"sharq_activation_decomp": "true"}})


def test_config_wires_policy_and_rejects_incompatible_selections():
    memory = {
        "frozen_weight_quantization": "nvfp4",
        "frozen_weight_quantization_strategy": "compressed_weights",
        "expert_weight_access": "active_dequant",
        "moe_gemm_backend_forward": "grouped_fp8_fp4_ref",
        "sharq_activation_decomp": True,
        "sharq_selector": "pair48",
    }
    config = TrainingConfig.from_dict({"memory": memory})
    policy = MoEOptimizationPolicy.from_memory_config(config.memory)
    assert policy.sharq_activation_decomp and policy.sharq_selector == "pair48"
    with pytest.raises(ValueError, match="SharQ requires"):
        TrainingConfig.from_dict({"memory": {**memory, "frozen_weight_quantization": "int8"}})
    with pytest.raises(ValueError, match="pair48"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_sm120", "sharq_selector": "element24"}})
    with pytest.raises(ValueError, match="requires memory.sharq_activation_decomp"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_sm120", "sharq_activation_decomp": False}})
    for selector in ("element24", "pair48"):
        dense = TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_dense_sm120", "sharq_selector": selector}})
        assert MoEOptimizationPolicy.from_memory_config(dense.memory).moe_gemm_backend_forward == "sharq_nvfp4_dense_sm120"
    with pytest.raises(ValueError, match="requires memory.sharq_activation_decomp"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_dense_sm120", "sharq_activation_decomp": False}})

    sparse = TrainingConfig.from_dict({"memory": {
        **memory,
        "moe_gemm_backend_forward": "sharq_nvfp4_sparse_triton_sm120",
    }})
    sparse_policy = MoEOptimizationPolicy.from_memory_config(sparse.memory)
    assert sparse_policy.moe_gemm_backend_forward == "sharq_nvfp4_sparse_triton_sm120"
    with pytest.raises(ValueError, match="pair48"):
        TrainingConfig.from_dict({"memory": {
            **memory,
            "moe_gemm_backend_forward": "sharq_nvfp4_sparse_triton_sm120",
            "sharq_selector": "element24",
        }})
    with pytest.raises(ValueError, match="requires memory.sharq_activation_decomp"):
        TrainingConfig.from_dict({"memory": {
            **memory,
            "moe_gemm_backend_forward": "sharq_nvfp4_sparse_triton_sm120",
            "sharq_activation_decomp": False,
        }})


def test_sparse_triton_backend_probe_fails_closed_without_exact_capability(monkeypatch):
    device = types.SimpleNamespace(type="cuda")
    monkeypatch.setattr(gemm, "_cuda_capability", lambda _device: (12, 0))
    monkeypatch.setattr(gemm.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(torch, "float8_e4m3fn", object(), raising=False)

    probe = gemm.probe_backend("sharq_nvfp4_sparse_triton_sm120", device=device)
    assert not probe.available and "triton" in probe.reason.lower()

    monkeypatch.setattr(gemm.importlib.util, "find_spec", lambda name: object())
    assert gemm.probe_backend("sharq_nvfp4_sparse_triton_sm120", device=device).available
    monkeypatch.setattr(torch, "_scaled_mm", None)
    probe = gemm.probe_backend("sharq_nvfp4_sparse_triton_sm120", device=device)
    assert not probe.available and "dense" in probe.reason.lower()

    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: None)
    monkeypatch.setattr(gemm, "_cuda_capability", lambda _device: (11, 9))
    probe = gemm.probe_backend("sharq_nvfp4_sparse_triton_sm120", device=device)
    assert not probe.available and "SM120" in probe.reason
    monkeypatch.setattr(gemm, "_cuda_capability", lambda _device: (12, 0))
    probe = gemm.probe_backend(
        "sharq_nvfp4_sparse_triton_sm120",
        device=types.SimpleNamespace(type="cpu"),
    )
    assert not probe.available and "CUDA device" in probe.reason


def test_sparse_triton_dispatch_does_not_enter_external_provider(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    calls = []
    payload = _shared_sharq_payload(n=8, k=128)
    rows = torch.randn(3, 128)
    ends = torch.tensor([1, 1, 3])

    def sparse(rows_, payload_, ends_, selector):
        calls.append((ends_, selector))
        return rows_.new_zeros((rows_.shape[0], payload_.meta.shape[0]))

    monkeypatch.setattr(sharq_fp4, "_sparse_triton_forward", sparse)
    monkeypatch.setattr(sharq_fp4, "_native_forward", lambda *args: pytest.fail("external provider path"))
    monkeypatch.setattr(sharq_fp4, "_dense_native_forward", lambda *args: pytest.fail("dense-only route"))
    monkeypatch.setattr(sharq_fp4, "_load_native_provider", lambda: pytest.fail("provider must not load"))
    result = sharq_grouped_fp4(
        rows,
        payload,
        ends,
        selector="pair48",
        backend=SharQBackend.SM120_SPARSE_TRITON,
    )
    assert result.shape == (3, payload.meta.shape[0])
    assert calls == [((1, 1, 3), "pair48")]


def test_sparse_triton_forward_passes_pair48_q32_abi_and_adds_before_bf16(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_fp4

    base = _shared_sharq_payload(n=5, k=128)
    payload = GroupedFP4Payload(
        base.codes,
        base.scales,
        torch.ones_like(base.global_scales),
        base.meta,
        base.nvfp4_scale_rule,
    )
    rows = torch.full((1, 128), 2688.0, dtype=torch.bfloat16)
    calls = []

    def sparse_product(activation_codes, pair_ids, activation_scales, weight_codes, weight_scales):
        calls.append((activation_codes, pair_ids, activation_scales, weight_codes, weight_scales))
        return torch.ones((activation_codes.shape[0], payload.meta.shape[0]), dtype=torch.float32)

    def dense_residual(codes, scales, weight_codes, weight_scales, **kwargs):
        assert kwargs["rows"] == 1 and kwargs["n"] == 5 and kwargs["k"] == 128
        assert kwargs["activation_global_scale"].item() == 1.0
        assert kwargs["weight_global_scale"].item() == 1.0
        return torch.full((1, 5), -0.999, dtype=torch.float32)

    sparse_module = types.ModuleType(
        "mirai.core.models.compressed_weights.quantization.sharq_sparse_triton"
    )
    sparse_module.sharq_triton_sparse_product = sparse_product
    monkeypatch.setitem(sys.modules, sparse_module.__name__, sparse_module)
    monkeypatch.setattr(gemm, "probe_backend", lambda *args, **kwargs: types.SimpleNamespace(available=True, reason="mock"))
    monkeypatch.setattr(sharq_fp4, "_require_sm120_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(sharq_fp4, "_native_nvfp4_product", dense_residual)
    monkeypatch.setattr(sharq_fp4, "_load_native_provider", lambda: pytest.fail("provider must not load"))

    result = sharq_fp4._sparse_triton_forward(rows, payload, (1, 0, 0), "pair48")

    prepared = prepare_sharq_activation(rows, selector="pair48")
    assert len(calls) == 1
    activation_codes, pair_ids, activation_scales, weight_codes, weight_scales = calls[0]
    assert torch.equal(activation_codes, prepared.pair48_sparse.packed_codes)
    assert torch.equal(pair_ids, prepared.pair48_sparse.pair_ids)
    assert torch.equal(activation_scales, prepared.sparse_scale_codes_q32)
    assert weight_codes.data_ptr() == payload.codes[0].data_ptr()
    assert weight_codes.shape == (5 * 8, 8) and weight_codes.is_contiguous()
    expected_scale_view = sharq_weight_scale_views(payload).sparse[0]
    assert weight_scales.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
    assert weight_scales.stride(-1) == 2 and torch.equal(weight_scales, expected_scale_view)

    branchwise_bf16 = torch.tensor([1.0, -0.999], dtype=torch.float32).to(torch.bfloat16).sum()
    assert branchwise_bf16.item() == 0.0
    torch.testing.assert_close(result, torch.full((1, 5), 0.001, dtype=torch.bfloat16), rtol=0, atol=0)


def test_sparse_triton_module_defers_optional_triton_import(monkeypatch):
    module_name = "mirai.core.models.compressed_weights.quantization.sharq_sparse_triton"
    previous = sys.modules.pop(module_name, None)
    imported = []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "triton" or name.startswith("triton."):
            imported.append(name)
            raise AssertionError("Triton must load only at the sparse execution seam")
        return original_import(name, *args, **kwargs)

    try:
        monkeypatch.setattr(builtins, "__import__", guarded_import)
        module = importlib.import_module(module_name)
        assert callable(module.sharq_triton_sparse_product)
    finally:
        sys.modules.pop(module_name, None)
        if previous is not None:
            sys.modules[module_name] = previous
    assert imported == []


def _prepared_pair48_sparse_product_oracle(prepared, weight_codes, weight_scale_codes):
    """Decode the prepared pairs and gather only their matching NVFP4 weight lanes."""
    pair48 = prepared.pair48_sparse
    assert pair48 is not None
    rows, groups, _ = pair48.packed_codes.shape
    columns = int(weight_scale_codes.shape[0])
    activation = _decode_e2m1(_unpack_nibbles(pair48.packed_codes)).reshape(rows, groups, 8, 2)
    weights = _decode_e2m1(_unpack_nibbles(weight_codes)).reshape(columns, groups, 32)
    pair_ids = pair48.pair_ids.long()
    lanes = torch.arange(2, dtype=torch.long)
    activation_scales = _decode_e4m3(prepared.sparse_scale_codes_q32)
    weight_scales = _decode_e4m3(weight_scale_codes)
    result = torch.zeros((rows, columns), dtype=torch.float32)
    for row in range(rows):
        for group in range(groups):
            positions = pair_ids[row, group].unsqueeze(-1) * 2 + lanes
            selected_weights = weights[:, group, :].index_select(
                -1, positions.reshape(-1)
            ).reshape(columns, 8, 2)
            pair_products = (
                activation[row, group].unsqueeze(0) * selected_weights
            ).sum(dim=-1)
            scaled = pair_products * (
                activation_scales[row, group] * weight_scales[:, group]
            ).unsqueeze(-1)
            result[row] += scaled.sum(dim=-1)
    return result


def test_prepared_pair48_sparse_decode_gather_matches_reference_weight_product():
    torch.manual_seed(741)
    rows = torch.randn(3, 128)
    rows[0, :8] = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rows[1, 32:40] = 0.0
    payload = _shared_sharq_payload(n=7, k=128)
    expert = 2
    prepared = prepare_sharq_activation(rows, selector="pair48")
    parts = sharq_decompose(rows, selector="pair48")
    sparse, residual = _decode_pair48_preparation(prepared, k=128)
    torch.testing.assert_close(sparse, parts.sparse, rtol=0, atol=0)
    torch.testing.assert_close(residual, parts.residual, rtol=0, atol=0)

    scale_views = sharq_weight_scale_views(payload)
    local_product = _prepared_pair48_sparse_product_oracle(
        prepared,
        payload.codes[expert].reshape(-1, 8),
        scale_views.sparse[expert],
    )
    actual = local_product * prepared.global_scale * scale_views.global_scales[expert]
    decoded_weight = dequantize_microscaling(
        payload.codes[expert],
        payload.scales[expert],
        payload.global_scales[expert],
        payload.meta,
        dtype=torch.float32,
        device=rows.device,
    )
    expected = parts.sparse @ decoded_weight.t()
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("groups", [3, 1028])
def test_sparse_triton_kernel_rejects_unsupported_q32_geometry_before_cuda(groups):
    from mirai.core.models.compressed_weights.quantization.sharq_sparse_triton import (
        sharq_triton_sparse_product,
    )

    activation_codes = torch.zeros((1, groups, 8), dtype=torch.uint8)
    pair_ids = torch.zeros_like(activation_codes)
    activation_scales = torch.zeros((1, groups), dtype=torch.uint8)
    weight_codes = torch.zeros((2 * groups, 8), dtype=torch.uint8)
    weight_scales = torch.zeros((2, groups), dtype=torch.uint8)
    message = "K divisible by 128" if groups == 3 else "K/32 <= 1024"
    with pytest.raises(RuntimeError, match=message):
        sharq_triton_sparse_product(
            activation_codes, pair_ids, activation_scales, weight_codes, weight_scales
        )


def _cusparselt_test_inputs(m, n, k):
    assert k > 0 and k % 32 == 0
    blocks = k // 32
    pair_template = torch.tensor([0, 1, 4, 5, 8, 9, 12, 13], dtype=torch.uint8)
    activation_codes = (
        torch.arange(m * blocks * 8, dtype=torch.int64).reshape(m, blocks, 8) * 37 + 5
    ).remainder(256).to(torch.uint8)
    pair_ids = pair_template.view(1, 1, 8).expand(m, blocks, 8).contiguous()
    activation_scale_codes = (
        torch.arange(m * blocks, dtype=torch.int64).reshape(m, blocks) * 17 + 3
    ).remainder(127).to(torch.uint8)
    weight_codes = (
        torch.arange(n * (k // 16) * 8, dtype=torch.int64).reshape(n * (k // 16), 8) * 29 + 11
    ).remainder(256).to(torch.uint8)
    weight_scale_codes = (
        torch.arange(n * blocks, dtype=torch.int64).reshape(n, blocks) * 23 + 7
    ).remainder(127).to(torch.uint8)
    return activation_codes, pair_ids, activation_scale_codes, weight_codes, weight_scale_codes


def _explicit_cusparselt_q32_swizzle(scale_matrix):
    """Map scale coordinates to the documented 128x4 blocked layout explicitly."""
    rows, columns = (int(value) for value in scale_matrix.shape)
    assert rows % 128 == 0 and columns % 4 == 0
    column_tiles = columns // 4
    result = torch.empty(scale_matrix.numel(), dtype=scale_matrix.dtype, device=scale_matrix.device)
    for row in range(rows):
        row_tile, row_offset = divmod(row, 128)
        row_group, row_inner = divmod(row_offset, 32)
        for column in range(columns):
            column_group, column_inner = divmod(column, 4)
            offset = (
                (((row_tile * column_tiles + column_group) * 32 + row_inner) * 4 + row_group)
                * 4
                + column_inner
            )
            result[offset] = scale_matrix[row, column]
    return result


def _explicit_cusparselt_q32_unswizzle(scale_codes, rows, columns):
    """Invert the 128x4 coordinate map without calling the production swizzler."""
    column_tiles = columns // 4
    result = torch.empty((rows, columns), dtype=scale_codes.dtype, device=scale_codes.device)
    for row in range(rows):
        row_tile, row_offset = divmod(row, 128)
        row_group, row_inner = divmod(row_offset, 32)
        for column in range(columns):
            column_group, column_inner = divmod(column, 4)
            offset = (
                (((row_tile * column_tiles + column_group) * 32 + row_inner) * 4 + row_group)
                * 4
                + column_inner
            )
            result[row, column] = scale_codes[offset]
    return result


def test_cusparselt_preparation_scatter_padding_and_both_q32_scale_swizzles():
    from mirai.core.models.compressed_weights.quantization.sharq_cusparselt import (
        SharQCusparseLtOperands,
        prepare_sharq_cusparselt_operands,
    )

    logical_m, logical_n, logical_k = 129, 131, 160
    activation_codes, pair_ids, activation_scales, weight_codes, weight_scales = (
        _cusparselt_test_inputs(logical_m, logical_n, logical_k)
    )
    operands = prepare_sharq_cusparselt_operands(
        activation_codes, pair_ids, activation_scales, weight_codes, weight_scales
    )

    assert isinstance(operands, SharQCusparseLtOperands)
    assert (operands.logical_m, operands.logical_n, operands.logical_k) == (
        logical_m, logical_n, logical_k
    )
    assert (operands.padded_m, operands.padded_n, operands.padded_k) == (256, 256, 256)
    assert operands.a_codes.shape == (256, 128)
    assert operands.b_codes.shape == (256, 128)
    assert operands.a_scales.shape == operands.b_scales.shape == (256 * 8,)

    expected_a_q32 = torch.zeros((256, 8, 16), dtype=torch.uint8)
    for row in range(logical_m):
        for block in range(logical_k // 32):
            for slot in range(8):
                pair = int(pair_ids[row, block, slot])
                expected_a_q32[row, block, pair] = activation_codes[row, block, slot]
    expected_a = expected_a_q32.reshape(256, 128)
    assert torch.equal(operands.a_codes, expected_a)

    expected_b = torch.zeros((256, 128), dtype=torch.uint8)
    expected_b[:logical_n, : logical_k // 2] = weight_codes.reshape(
        logical_n, logical_k // 16, 8
    ).reshape(logical_n, logical_k // 2)
    assert torch.equal(operands.b_codes, expected_b)
    assert torch.count_nonzero(operands.a_codes[logical_m:]) == 0
    assert torch.count_nonzero(operands.a_codes[:logical_m, logical_k // 2 :]) == 0
    assert torch.count_nonzero(operands.b_codes[logical_n:]) == 0
    assert torch.count_nonzero(operands.b_codes[:logical_n, logical_k // 2 :]) == 0

    expected_a_scale_matrix = torch.zeros((256, 8), dtype=torch.uint8)
    expected_a_scale_matrix[:logical_m, : logical_k // 32] = activation_scales
    expected_b_scale_matrix = torch.zeros((256, 8), dtype=torch.uint8)
    expected_b_scale_matrix[:logical_n, : logical_k // 32] = weight_scales
    assert torch.equal(
        operands.a_scales, _explicit_cusparselt_q32_swizzle(expected_a_scale_matrix)
    )
    assert torch.equal(
        operands.b_scales, _explicit_cusparselt_q32_swizzle(expected_b_scale_matrix)
    )
    assert torch.count_nonzero(expected_a_scale_matrix[logical_m:]) == 0
    assert torch.count_nonzero(expected_a_scale_matrix[:logical_m, logical_k // 32 :]) == 0
    assert torch.count_nonzero(expected_b_scale_matrix[logical_n:]) == 0
    assert torch.count_nonzero(expected_b_scale_matrix[:logical_n, logical_k // 32 :]) == 0


@pytest.mark.parametrize(
    "invalid_pair, message",
    [
        ("out_of_range", "original q32-local positions"),
        ("duplicate", "unique and ascending"),
        ("wrong_group", "two original pairs from each group"),
    ],
)
def test_cusparselt_preparation_rejects_invalid_and_duplicate_pair_ids(invalid_pair, message):
    from mirai.core.models.compressed_weights.quantization.sharq_cusparselt import (
        prepare_sharq_cusparselt_operands,
    )

    activation_codes, pair_ids, activation_scales, weight_codes, weight_scales = (
        _cusparselt_test_inputs(1, 1, 32)
    )
    if invalid_pair == "out_of_range":
        pair_ids[0, 0, 0] = 16
    elif invalid_pair == "duplicate":
        pair_ids[0, 0, 1] = pair_ids[0, 0, 0]
    else:
        pair_ids[0, 0] = torch.tensor([0, 1, 2, 5, 8, 9, 12, 13], dtype=torch.uint8)
    with pytest.raises(ValueError, match=message):
        prepare_sharq_cusparselt_operands(
            activation_codes, pair_ids, activation_scales, weight_codes, weight_scales
        )


@pytest.mark.parametrize(
    "operand, invalid_code",
    [
        ("activation", 0x7F),
        ("activation", 0x80),
        ("weight", 0x7F),
        ("weight", 0x80),
    ],
)
def test_cusparselt_preparation_rejects_nonfinite_or_signed_scale_codes(operand, invalid_code):
    from mirai.core.models.compressed_weights.quantization.sharq_cusparselt import (
        prepare_sharq_cusparselt_operands,
    )

    activation_codes, pair_ids, activation_scales, weight_codes, weight_scales = (
        _cusparselt_test_inputs(1, 1, 32)
    )
    if operand == "activation":
        activation_scales[0, 0] = invalid_code
    else:
        weight_scales[0, 0] = invalid_code
    with pytest.raises(ValueError, match="unsigned finite UE4M3"):
        prepare_sharq_cusparselt_operands(
            activation_codes, pair_ids, activation_scales, weight_codes, weight_scales
        )


def test_cusparselt_cpu_mock_execute_matches_raw_fp32_pair_product(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sharq_cusparselt_runtime
    from mirai.core.models.compressed_weights.quantization.sharq_cusparselt import (
        SharQCusparseLtOperands,
        prepare_sharq_cusparselt_operands,
    )

    torch.manual_seed(284)
    rows = torch.randn(3, 128)
    prepared = prepare_sharq_activation(rows, selector="pair48")
    pair48 = prepared.pair48_sparse
    assert pair48 is not None
    payload = _shared_sharq_payload(n=5, k=128)
    expert = 1
    views = sharq_weight_scale_views(payload)
    canonical = (
        pair48.packed_codes,
        pair48.pair_ids,
        prepared.sparse_scale_codes_q32,
        payload.codes[expert].reshape(-1, 8),
        views.sparse[expert],
    )
    operands = prepare_sharq_cusparselt_operands(*canonical)
    calls = []

    def mock_execute(value):
        assert isinstance(value, SharQCusparseLtOperands)
        calls.append(value)
        a_scale_codes = _explicit_cusparselt_q32_unswizzle(
            value.a_scales, value.padded_m, value.padded_k // 32
        )
        b_scale_codes = _explicit_cusparselt_q32_unswizzle(
            value.b_scales, value.padded_n, value.padded_k // 32
        )
        a = _decode_e2m1(_unpack_nibbles(value.a_codes))
        b = _decode_e2m1(_unpack_nibbles(value.b_codes))
        a = a * _decode_e4m3(a_scale_codes).repeat_interleave(32, dim=-1)
        b = b * _decode_e4m3(b_scale_codes).repeat_interleave(32, dim=-1)
        return (a[:value.logical_m, :value.logical_k]
                @ b[:value.logical_n, :value.logical_k].t()).contiguous()

    monkeypatch.setattr(sharq_cusparselt_runtime, "execute_sharq_cusparselt", mock_execute)
    actual = sharq_cusparselt_runtime.execute_sharq_cusparselt(operands)

    logical_a_codes = torch.zeros((3, 64), dtype=torch.uint8)
    for row in range(3):
        for block in range(4):
            for slot in range(8):
                logical_a_codes[row, block * 16 + int(canonical[1][row, block, slot])] = (
                    canonical[0][row, block, slot]
                )
    logical_a = _decode_e2m1(_unpack_nibbles(logical_a_codes))
    logical_a = logical_a * _decode_e4m3(canonical[2]).repeat_interleave(32, dim=-1)
    logical_b = _decode_e2m1(_unpack_nibbles(canonical[3])).reshape(5, 128)
    logical_b = logical_b * _decode_e4m3(canonical[4]).repeat_interleave(32, dim=-1)
    expected = logical_a @ logical_b.t()

    assert len(calls) == 1 and calls[0] is operands
    assert actual.shape == (3, 5) and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def test_cusparselt_cpu_backend_is_default_off_and_has_no_cpu_provider(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import (
        sharq_cusparselt_runtime,
        sharq_fp4,
    )

    default = TrainingConfig.from_dict({}).memory
    assert not default.sharq_activation_decomp
    assert default.moe_gemm_backend_forward != "sharq_nvfp4_cusparselt_sm120"

    monkeypatch.setattr(
        sharq_cusparselt_runtime,
        "_load_runtime",
        lambda: pytest.fail("CPU status must not load cuSPARSELt"),
    )
    available, reason = sharq_cusparselt_runtime.sharq_cusparselt_status(torch.device("cpu"))
    assert not available and "CUDA" in reason
    probe = gemm.probe_backend(
        "sharq_nvfp4_cusparselt_sm120", device=torch.device("cpu")
    )
    assert not probe.available and "CUDA device" in probe.reason

    monkeypatch.setattr(
        sharq_fp4,
        "_load_native_provider",
        lambda: pytest.fail("cuSPARSELt must not fall back to a CPU SharQ provider"),
    )
    payload = _shared_sharq_payload(n=8, k=128)
    with pytest.raises(RuntimeError, match="CUDA SM120"):
        sharq_fp4.sharq_grouped_fp4(
            torch.ones((1, 128), dtype=torch.bfloat16),
            payload,
            torch.tensor([1, 1, 1]),
            selector="pair48",
            backend=SharQBackend.SM120_CUSPARSELT,
        )


def test_cusparselt_outer_scale_and_residual_are_added_before_bf16(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import (
        sharq_cusparselt_runtime,
        sharq_fp4,
    )

    base = _shared_sharq_payload(n=5, k=128)
    payload = GroupedFP4Payload(
        base.codes,
        base.scales,
        torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32),
        base.meta,
        base.nvfp4_scale_rule,
    )
    rows = torch.full((1, 128), 2688.0, dtype=torch.bfloat16)
    calls = []

    monkeypatch.setattr(sharq_fp4, "_require_sm120_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gemm,
        "probe_backend",
        lambda *args, **kwargs: types.SimpleNamespace(available=True, reason="mock"),
    )
    monkeypatch.setattr(
        sharq_cusparselt_runtime,
        "sharq_cusparselt_status",
        lambda device: (True, "mock cuSPARSELt"),
    )

    def mock_execute(operands):
        calls.append(operands)
        return torch.full(
            (operands.logical_m, operands.logical_n),
            0.5,
            dtype=torch.float32,
            device=operands.a_codes.device,
        )

    residual_calls = []

    def mock_residual(*args, **kwargs):
        residual_calls.append(kwargs)
        return torch.full(
            (kwargs["rows"], kwargs["n"]),
            -0.999,
            dtype=torch.float32,
            device=kwargs["device"],
        )

    monkeypatch.setattr(sharq_cusparselt_runtime, "execute_sharq_cusparselt", mock_execute)
    monkeypatch.setattr(sharq_fp4, "_native_nvfp4_product", mock_residual)
    result = sharq_fp4._cusparselt_forward(rows, payload, (1, 1, 1), "pair48")

    assert len(calls) == len(residual_calls) == 1
    assert calls[0].logical_m == 1 and calls[0].logical_n == 5
    assert residual_calls[0]["activation_global_scale"].item() == 1.0
    assert residual_calls[0]["weight_global_scale"].item() == 2.0
    branchwise_bf16 = torch.tensor([1.0, -0.999], dtype=torch.float32).to(torch.bfloat16)
    assert branchwise_bf16.sum().item() == 0.0
    torch.testing.assert_close(
        result,
        torch.full((1, 5), 0.001, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
