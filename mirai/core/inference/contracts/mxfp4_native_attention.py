"""CPU contracts for packed MXFP4 attention payloads and backend separation."""

import math
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from mirai.core.models import lowbit_dit_attention as lowbit_module
from mirai.core.models.attention_backends import attention_backend_status, dispatch_attention
from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy,
    LowBitMode,
    lowbit_attention_reference,
    lowbit_varlen_attention,
    mxfp4_native_qk_attention,
    mxfp4_sequence_v_native_attention,
    mxfp4_sequence_v_triton_fused_attention,
    mxfp4_sequence_v_triton_pnq_attention,
    mxfp4_uos_pack,
    mxfp4_uos_quantize,
    mxfp4_uos_quantize_sequence,
    mxfp4_uos_unpack,
    pnq_unnormalized,
)
from mirai.core.models.magi2_preview.flex_attention import Magi2LowBitAttentionBackend, resolve_magi2_flex_attention


def test_mxfp4_uos_payload_roundtrip_and_scale_boundary() -> None:
    values = torch.zeros(2, 40)
    values[0, :8] = torch.tensor([7.25, .25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])
    values[0, 8] = -.75
    values[1, 0] = 7.26

    payload = mxfp4_uos_pack(values)
    assert payload.rows == 2
    assert payload.logical_columns == 40
    assert payload.columns == 64
    assert payload.codes.shape == (4, 16)
    assert payload.scales.shape == (4,)
    assert payload.codes.dtype == torch.uint8
    assert payload.scales.dtype == torch.uint8

    scales = payload.scales.reshape(2, 2)
    assert scales[0, 0].item() == 127
    assert scales[1, 0].item() == 128
    decoded = mxfp4_uos_unpack(payload)[:, :40]
    torch.testing.assert_close(decoded, mxfp4_uos_quantize(values), rtol=0, atol=0)
    torch.testing.assert_close(decoded[0, :8], torch.tensor([6., 0., 1., 1., 2., 2., 4., 4.]))
    assert decoded[0, 8].item() == -1.0
    assert decoded[1, 0].item() == 8.0


def test_mxfp4_uos_pack_rejects_empty_bad_block_and_out_of_range_inputs() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        mxfp4_uos_pack(torch.empty(1, 0))
    with pytest.raises(ValueError, match="32-element blocks"):
        mxfp4_uos_pack(torch.ones(1, 32), block_size=16)
    with pytest.raises(ValueError, match="at least one row"):
        mxfp4_uos_pack(torch.ones(0, 32))
    with pytest.raises(ValueError, match="outside the E8M0 range"):
        mxfp4_uos_pack(torch.full((1, 32), 1e-40))

    single = torch.tensor([[2.75]])
    payload = mxfp4_uos_pack(single)
    assert payload.logical_columns == 1
    assert payload.columns == 32
    torch.testing.assert_close(
        mxfp4_uos_unpack(payload)[0, :1], mxfp4_uos_quantize(single)[0], rtol=0, atol=0,
    )


def test_pnq_payload_matches_reference_when_sink_crosses_block_boundary() -> None:
    torch.manual_seed(733)
    probabilities = torch.rand(1, 1, 2, 32).clamp_min(1e-4)
    probabilities[..., -1] = 1.0
    shifted = probabilities.log()

    payload = mxfp4_uos_pack(probabilities)
    decoded = mxfp4_uos_unpack(payload).reshape(1, 1, 2, payload.columns)[..., :32]
    reference_weights, reference_denominator = pnq_unnormalized(shifted)

    torch.testing.assert_close(decoded, reference_weights, rtol=0, atol=0)
    torch.testing.assert_close(decoded.sum(-1, keepdim=True), reference_denominator, rtol=0, atol=0)


def test_native_pnq_encoding_preserves_codes_weights_and_denominator() -> None:
    # Model 31 keys plus two sinks; the final row is fully masked.
    shifted = torch.full((1, 1, 3, 33), -torch.inf)
    shifted[0, 0, 0, :31] = torch.linspace(-5.0, 0.0, 31)
    shifted[0, 0, 0, 31:] = torch.tensor([-1.0, -0.5])
    shifted[0, 0, 1, :31] = torch.linspace(-9.0, -1.0, 31)
    shifted[0, 0, 1, 3::5] = -torch.inf
    probabilities = torch.exp(shifted.float())
    reference_weights = mxfp4_uos_quantize(probabilities)
    reference_denominator = reference_weights.sum(dim=-1, keepdim=True)
    reference_payload = mxfp4_uos_pack(probabilities)

    qk_payload, qk_weights, qk_denominator = lowbit_module._pnq_payload_and_denominator(
        shifted, native_pv=False,
    )
    pv_payload, pv_weights, pv_denominator = lowbit_module._pnq_payload_and_denominator(
        shifted, native_pv=True,
    )

    assert qk_payload is None
    assert pv_payload is not None
    assert pv_payload.rows == 3
    assert pv_payload.logical_columns == 33
    assert pv_payload.columns == 64
    assert torch.equal(pv_payload.codes, reference_payload.codes)
    assert torch.equal(pv_payload.scales, reference_payload.scales)
    decoded_payload = mxfp4_uos_unpack(pv_payload).reshape(1, 1, 3, 64)[..., :33]
    torch.testing.assert_close(qk_weights, reference_weights, rtol=0, atol=0)
    torch.testing.assert_close(pv_weights, reference_weights, rtol=0, atol=0)
    torch.testing.assert_close(decoded_payload, reference_weights, rtol=0, atol=0)
    torch.testing.assert_close(qk_denominator, reference_denominator, rtol=0, atol=0)
    torch.testing.assert_close(pv_denominator, reference_denominator, rtol=0, atol=0)
    assert torch.equal(qk_denominator[..., 2, :], torch.zeros_like(qk_denominator[..., 2, :]))
    assert torch.equal(pv_denominator[..., 2, :], torch.zeros_like(pv_denominator[..., 2, :]))
    assert not pv_payload.codes.reshape(3, 2, 16)[2].any()
    assert torch.equal(pv_payload.scales.reshape(3, 2)[2], torch.full((2,), 127, dtype=torch.uint8))


def test_sequence_axis_v_reference_is_explicit_and_distinct() -> None:
    value_heads = torch.zeros(1, 1, 33, 2)
    value_heads[0, 0, 0, 0] = 100.0
    value_heads[0, 0, 1, 0] = 1.0
    value = value_heads.transpose(1, 2)

    channel_axis = mxfp4_uos_quantize(value_heads)
    sequence_axis = mxfp4_uos_quantize_sequence(value_heads)
    manual = mxfp4_uos_quantize(value_heads.transpose(-1, -2)).transpose(-1, -2)

    torch.testing.assert_close(sequence_axis, manual, rtol=0, atol=0)
    assert sequence_axis[0, 0, 1, 0].item() != channel_axis[0, 0, 1, 0].item()

    q = torch.ones(1, 2, 1, 8)
    k = torch.ones(1, 33, 1, 8) * .01
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V)
    direct = lowbit_attention_reference(q, k, value, policy=policy)
    dispatched = dispatch_attention(q, k, value, backend="mx_fp4_sequence_v")
    torch.testing.assert_close(dispatched, direct, rtol=0, atol=0)


def test_native_mxfp4_backend_names_are_explicit_on_cpu() -> None:
    assert attention_backend_status("mx_fp4_sequence_v", device=torch.device("cpu")).available
    for backend in ("mx_fp4_native_qk", "mx_fp4_sequence_v_native"):
        status = attention_backend_status(backend, device=torch.device("cpu"))
        assert not status.available
        assert status.reason == "native MXFP4 attention requires a CUDA device"
        q = torch.ones(1, 2, 1, 8)
        with pytest.raises(RuntimeError, match="native MXFP4 attention unavailable"):
            dispatch_attention(q, q, q, backend=backend)
    provider_status = attention_backend_status("mx_fp4_sequence_v_cuda", device=torch.device("cpu"))
    assert not provider_status.available
    assert provider_status.reason == "CUDA device required"
    q = torch.ones(1, 2, 1, 8)
    with pytest.raises(RuntimeError, match="native MXFP4 attention unavailable"):
        mxfp4_sequence_v_triton_pnq_attention(
            q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V),
        )

    qk_adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="mx_fp4_native_qk"))
    pv_adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="mx_fp4_sequence_v_native"))
    assert isinstance(qk_adapter, Magi2LowBitAttentionBackend)
    assert isinstance(pv_adapter, Magi2LowBitAttentionBackend)
    assert qk_adapter.name == "mx_fp4_native_qk"
    assert pv_adapter.name == "mx_fp4_sequence_v_native"


def test_fused_sequence_v_is_opt_in_and_fails_closed_on_cpu(monkeypatch) -> None:
    query = torch.randn(1, 5, 1, 64)
    key = torch.randn(1, 33, 1, 64)
    value = torch.randn(1, 33, 1, 16)
    sdpa_calls = []
    eager_sdpa = torch.nn.functional.scaled_dot_product_attention

    def record_sdpa(*args, **kwargs):
        sdpa_calls.append(tuple(args[0].shape))
        return eager_sdpa(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record_sdpa)
    default_status = attention_backend_status("auto", device=torch.device("cpu"))
    assert default_status.available
    assert default_status.reason == "PyTorch automatic SDPA"
    default_output = dispatch_attention(query, key, value)
    assert default_output.shape == (1, 5, 1, 16)
    assert sdpa_calls == [(1, 1, 5, 64)]

    fused_status = attention_backend_status(
        "mx_fp4_sequence_v_triton_fused", device=torch.device("cpu"),
    )
    assert not fused_status.available
    assert fused_status.reason == "native MXFP4 attention requires a CUDA device"
    with pytest.raises(RuntimeError, match="CUDA|unavailable"):
        dispatch_attention(query, key, value, backend="mx_fp4_sequence_v_triton_fused")
    assert sdpa_calls == [(1, 1, 5, 64)]


def test_fused_sequence_v_budgets_physical_cta_before_packing(monkeypatch) -> None:
    q, k, v = torch.zeros(1, 5, 1, 64), torch.zeros(1, 15, 1, 64), torch.zeros(1, 15, 1, 16)
    monkeypatch.setattr(lowbit_module, "native_mxfp4_attention_status", lambda device: (True, "fake"))
    module = SimpleNamespace(
        MIN_SCORE_DIM=64, MAX_SCORE_DIM=256, MIN_VALUE_CHANNELS=16, MAX_VALUE_CHANNELS=128,
        MAX_TOTAL_KEYS=256, QUERY_TILE_ROWS=16,
        mxfp4_sequence_attention_score_elements_per_cta=lambda total: 16 * max(64, 1 << (total - 1).bit_length()),
    )
    monkeypatch.setattr(lowbit_module, "_load_native_mxfp4_sequence_attention", lambda: module)
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=1023)
    with pytest.raises(ValueError, match="physical CTA"):
        mxfp4_sequence_v_triton_fused_attention(q, k, v, policy=policy)


@pytest.mark.parametrize(
    "function,mode",
    [
        (mxfp4_native_qk_attention, LowBitMode.MX_FP4),
        (mxfp4_sequence_v_native_attention, LowBitMode.MX_FP4_SEQUENCE_V),
        (mxfp4_sequence_v_triton_pnq_attention, LowBitMode.MX_FP4_SEQUENCE_V),
    ],
)
def test_native_mxfp4_rejects_invalid_inputs_before_execution(function, mode) -> None:
    q = torch.ones(1, 2, 1, 8)
    policy = LowBitAttentionPolicy(mode)
    with pytest.raises(ValueError, match="softcap"):
        function(q, q, q, policy=policy, softcap=math.nan)
    with pytest.raises(ValueError, match="sink"):
        function(q, q, q, policy=policy, sink=torch.tensor(0.0))
    with pytest.raises(ValueError, match="inference-only"):
        function(q.clone().requires_grad_(), q, q, policy=policy)
    with pytest.raises(ValueError, match="score budget"):
        function(q, q, q, policy=LowBitAttentionPolicy(mode, max_score_elements=1))
    with pytest.raises(ValueError, match="incompatible Q/K/V"):
        function(torch.empty(0, 2, 1, 8), q, q, policy=policy)


def test_native_mxfp4_mode_pairs_are_not_interchangeable() -> None:
    q = torch.ones(1, 2, 1, 8)
    with pytest.raises(ValueError, match="requires mx_fp4$"):
        mxfp4_native_qk_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V))
    with pytest.raises(ValueError, match="requires mx_fp4_sequence_v$"):
        mxfp4_sequence_v_native_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4))
    with pytest.raises(ValueError, match="requires mx_fp4_sequence_v$"):
        mxfp4_sequence_v_triton_pnq_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4))


def test_staged_sequence_v_pnq_matches_native_with_cpu_mocked_triton_abi(monkeypatch) -> None:
    torch.manual_seed(941)
    q = torch.randn(1, 3, 2, 8)
    k = torch.randn(1, 31, 1, 8)
    v = torch.randn(1, 31, 1, 7)
    sink = torch.tensor([[.2, -.3], [-.1, .4]])
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=128)
    pack_inputs = []

    def fake_pnq_packer(probabilities, scales):
        logical_columns = probabilities.shape[-1]
        columns = logical_columns + ((-logical_columns) % 32)
        rows = probabilities.shape[0]
        groups = columns // 32
        padded = torch.nn.functional.pad(probabilities, (0, columns - logical_columns))
        blocks = padded.reshape(rows, groups, 32)
        expected_scale_codes, expected_raw_scales = lowbit_module._mxfp4_uos_scales(blocks)
        assert probabilities.dtype == torch.float32 and probabilities.is_contiguous()
        assert tuple(scales.shape) == (rows, groups)
        assert scales.dtype == torch.float32 and scales.is_contiguous()
        torch.testing.assert_close(scales, expected_raw_scales.squeeze(-1), rtol=0, atol=0)
        reference_payload, decoded_blocks = lowbit_module._mxfp4_uos_pack_and_decoded(probabilities)
        assert torch.equal(reference_payload.scales, expected_scale_codes.reshape(-1))
        pack_inputs.append((tuple(probabilities.shape), tuple(scales.shape)))
        decoded = decoded_blocks.reshape(rows, columns).contiguous()
        return reference_payload.codes, decoded

    def fake_matmul(a, b):
        return mxfp4_uos_unpack(a) @ mxfp4_uos_unpack(b).T

    monkeypatch.setattr(lowbit_module, "native_mxfp4_attention_status", lambda device: (True, "fake"))
    monkeypatch.setattr(lowbit_module, "_execute_native_mxfp4_matmul", fake_matmul)
    monkeypatch.setattr(lowbit_module, "_load_native_mxfp4_pnq_packer", lambda: fake_pnq_packer)

    expected = mxfp4_sequence_v_native_attention(q, k, v, policy=policy, sink=sink, causal=True)
    actual = mxfp4_sequence_v_triton_pnq_attention(q, k, v, policy=policy, sink=sink, causal=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert pack_inputs == [((2, 33), (2, 2)), ((1, 33), (1, 2)),
                           ((2, 33), (2, 2)), ((1, 33), (1, 2))]

    zero_payload, zero_decoded = lowbit_module._mxfp4_pnq_pack_and_decoded(torch.zeros(1, 33))
    assert torch.equal(zero_payload.scales, torch.full((2,), 127, dtype=torch.uint8))
    assert not zero_payload.codes.any() and not zero_decoded.any()

    varlen = lowbit_varlen_attention(
        q.squeeze(0), k.squeeze(0), v.squeeze(0),
        cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 31], dtype=torch.int32),
        max_seqlen_q=3, max_seqlen_k=31, policy=policy, sink=sink,
        kernel="native_sequence_v_triton_pnq",
    )
    torch.testing.assert_close(varlen, mxfp4_sequence_v_triton_pnq_attention(q, k, v, policy=policy, sink=sink).squeeze(0), rtol=0, atol=0)


@pytest.mark.parametrize(
    "function,mode",
    [(mxfp4_native_qk_attention, LowBitMode.MX_FP4),
     (mxfp4_sequence_v_native_attention, LowBitMode.MX_FP4_SEQUENCE_V)],
)
@pytest.mark.parametrize("mask_kind", ["full_bool", "head_query", "key", "batch_query", "none"])
@pytest.mark.parametrize("tile_rows", [1, 2, 5])
def test_native_query_tiles_preserve_full_row_attention(
    monkeypatch, function, mode, mask_kind, tile_rows,
) -> None:
    torch.manual_seed(931)
    q = torch.randn(2, 5, 4, 8)
    if mask_kind == "batch_query":
        q = q.to(torch.bfloat16)
    k = torch.randn(2, 31, 2, 8)
    v = torch.randn(2, 31, 2, 7)
    sink = torch.tensor([[.35, -.4, -torch.inf, -.2], [-torch.inf, .2, -torch.inf, .4]])
    if mask_kind == "full_bool":
        mask = torch.ones(2, 4, 5, 31, dtype=torch.bool)
        mask[0, 1, :3, ::2] = False
        mask[1, 2, 4] = False
    elif mask_kind == "head_query":
        mask = torch.randn(4, 5, 31) * .1
        mask[2, 4] = -torch.inf
    elif mask_kind == "key":
        mask = torch.linspace(-.2, .2, 31)
        mask[1::7] = -torch.inf
    elif mask_kind == "batch_query":
        mask = torch.randn(2, 1, 5, 1) * .1
        mask[1, 0, 4, 0] = -torch.inf
    else:
        mask = None

    calls = []
    packs = []
    pnq_payload_shapes = []
    pack = lowbit_module.mxfp4_uos_pack
    pack_and_decoded = lowbit_module._mxfp4_uos_pack_and_decoded

    def fake_matmul(a, b):
        calls.append((a.rows, b.rows, b.codes.data_ptr()))
        return mxfp4_uos_unpack(a) @ mxfp4_uos_unpack(b).T

    def record_pack(tensor, **kwargs):
        packs.append(tuple(tensor.shape))
        return pack(tensor, **kwargs)

    def record_pack_and_decoded(tensor, **kwargs):
        if tensor.ndim == 4 and tuple(tensor.shape[:2]) == (1, 1) and tensor.shape[-1] == 33:
            pnq_payload_shapes.append(tuple(tensor.shape))
        return pack_and_decoded(tensor, **kwargs)

    monkeypatch.setattr(lowbit_module, "native_mxfp4_attention_status", lambda device: (True, "fake"))
    monkeypatch.setattr(lowbit_module, "_execute_native_mxfp4_matmul", fake_matmul)
    monkeypatch.setattr(lowbit_module, "mxfp4_uos_pack", record_pack)
    monkeypatch.setattr(lowbit_module, "_mxfp4_uos_pack_and_decoded", record_pack_and_decoded)
    # 31 keys plus two sinks occupy two physical 32-element PNQ blocks.
    policy = LowBitAttentionPolicy(mode, max_score_elements=64 * tile_rows)
    actual = function(q, k, v, policy=policy, attn_mask=mask, sink=sink,
                      softcap=1.7, causal=True, window=(3, 1))
    expected = lowbit_attention_reference(
        q, k, v, policy=LowBitAttentionPolicy(mode), attn_mask=mask, sink=sink,
        softcap=1.7, causal=True, window=(3, 1),
    )

    assert actual.shape == (2, 5, 4, 7)
    assert actual.dtype == q.dtype
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    if mask_kind in {"full_bool", "head_query", "batch_query"}:
        assert torch.equal(actual[1, 4, 2], torch.zeros_like(actual[1, 4, 2]))
    qk = [call for call in calls if call[1] == 31]
    assert len(qk) == 2 * 4 * math.ceil(5 / tile_rows)
    assert {rows for rows, _, _ in qk} == {min(tile_rows, 5 - start) for start in range(0, 5, tile_rows)}
    assert all(rows * 64 <= policy.max_score_elements for rows, _, _ in qk)
    assert len({pointer for _, _, pointer in qk}) == 2 * 2
    assert packs.count((2, 4, 5, 8)) == 1
    assert packs.count((2, 2, 31, 8)) == 1
    assert all(shape[-2] * 64 <= policy.max_score_elements for shape in pnq_payload_shapes)
    if mode == LowBitMode.MX_FP4_SEQUENCE_V:
        pv = [call for call in calls if call[1] == 7]
        assert len(pv) == len(qk)
        assert len({pointer for _, _, pointer in pv}) == 2 * 2
        assert packs.count((2, 2, 7, 33)) == 1
        assert len(pnq_payload_shapes) == len(qk)
    else:
        assert len(calls) == len(qk)
        assert not pnq_payload_shapes


@pytest.mark.parametrize(
    "function,mode",
    [(mxfp4_native_qk_attention, LowBitMode.MX_FP4),
     (mxfp4_sequence_v_native_attention, LowBitMode.MX_FP4_SEQUENCE_V)],
)
def test_native_query_tiles_fail_before_matmul_for_invalid_inputs(monkeypatch, function, mode) -> None:
    q = torch.ones(1, 3, 2, 8)
    k = torch.ones(1, 31, 1, 8)
    v = torch.ones(1, 31, 1, 4)
    sink = torch.zeros(2, 2)
    calls = []
    monkeypatch.setattr(lowbit_module, "native_mxfp4_attention_status", lambda device: (True, "fake"))
    monkeypatch.setattr(lowbit_module, "_execute_native_mxfp4_matmul", lambda *args: calls.append(args))

    # The logical 33 elements fit, but the physical PNQ row requires 64.
    with pytest.raises(ValueError, match="score budget.*one padded row"):
        function(q, k, v, policy=LowBitAttentionPolicy(mode, max_score_elements=63), sink=sink)
    policy = LowBitAttentionPolicy(mode, max_score_elements=64)
    bad_mask = torch.zeros(1, 2, 3, 31)
    bad_mask[0, 1, 2, 30] = torch.nan
    with pytest.raises(ValueError, match="attention mask.*NaN"):
        function(q, k, v, policy=policy, attn_mask=bad_mask, sink=sink)
    bad_mask[0, 1, 2, 30] = torch.inf
    with pytest.raises(ValueError, match="attention mask.*infinity"):
        function(q, k, v, policy=policy, attn_mask=bad_mask, sink=sink)
    with pytest.raises(RuntimeError):
        function(q, k, v, policy=policy, attn_mask=torch.ones(2, 3, 30), sink=sink)
    with pytest.raises(ValueError, match="sink logits"):
        function(q, k, v, policy=policy, sink=torch.full((2, 2), torch.nan))
    with pytest.raises(ValueError, match="window extents"):
        function(q, k, v, policy=policy, sink=sink, window=(-1, 1))
    assert not calls


def test_native_matmul_provider_receives_codes_then_scales(monkeypatch) -> None:
    device = torch.device("cuda")
    a_codes, b_codes = SimpleNamespace(device=device), SimpleNamespace(device=device)
    a_scales, b_scales = object(), object()
    a = SimpleNamespace(columns=32, logical_columns=27, rows=2, codes=a_codes, scales=a_scales)
    b = SimpleNamespace(columns=32, logical_columns=27, rows=3, codes=b_codes, scales=b_scales)
    received = []

    def provider(*args, **kwargs):
        received.append((args, kwargs))
        raise ValueError("provider reached")

    monkeypatch.setattr(lowbit_module, "_load_native_mxfp4_matmul", lambda: provider)
    with pytest.raises(RuntimeError, match="provider reached"):
        lowbit_module._execute_native_mxfp4_matmul(a, b)
    assert received == [((a_codes, b_codes, a_scales, b_scales),
                         {"rows": 2, "features": 3, "columns": 32})]


def test_staged_pnq_loader_uses_sibling_triton_module(monkeypatch) -> None:
    module = ModuleType("mirai.core.models.mxfp4_pnq_triton")
    packer = lambda probabilities, scales: (probabilities, scales)
    module.pack_mxfp4_pnq = packer
    monkeypatch.setitem(sys.modules, "mirai.core.models.mxfp4_pnq_triton", module)
    assert lowbit_module._load_native_mxfp4_pnq_packer() is packer


def test_staged_pnq_fails_closed_when_packer_is_unavailable(monkeypatch) -> None:
    def missing_packer():
        raise ImportError("Triton PNQ packer is missing")

    monkeypatch.setattr(lowbit_module, "_load_native_mxfp4_pnq_packer", missing_packer)
    with pytest.raises(RuntimeError, match="native MXFP4 PNQ packer unavailable"):
        lowbit_module._mxfp4_pnq_pack_and_decoded(torch.ones(1, 33))


@pytest.mark.parametrize(
    "function,mode",
    [(mxfp4_native_qk_attention, LowBitMode.MX_FP4),
     (mxfp4_sequence_v_native_attention, LowBitMode.MX_FP4_SEQUENCE_V)],
)
def test_native_query_tiles_without_sinks(monkeypatch, function, mode) -> None:
    torch.manual_seed(937)
    q = torch.randn(1, 5, 2, 8)
    k = torch.randn(1, 32, 1, 8)
    v = torch.randn(1, 32, 1, 7)
    calls = []

    def fake_matmul(a, b):
        calls.append((a.rows, b.rows))
        return mxfp4_uos_unpack(a) @ mxfp4_uos_unpack(b).T

    monkeypatch.setattr(lowbit_module, "native_mxfp4_attention_status", lambda device: (True, "fake"))
    monkeypatch.setattr(lowbit_module, "_execute_native_mxfp4_matmul", fake_matmul)
    actual = function(q, k, v, policy=LowBitAttentionPolicy(mode, max_score_elements=64), causal=True)
    expected = lowbit_attention_reference(q, k, v, policy=LowBitAttentionPolicy(mode), causal=True)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    assert [rows for rows, features in calls if features == 32] == [2, 2, 1] * 2


@pytest.fixture
def sm12x_fused_attention_device():
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("requires a remote GPU test lease")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires an exclusive SM12x CUDA device")
    device = torch.device("cuda")
    available, reason = lowbit_module.native_mxfp4_attention_status(device)
    assert available, reason
    return device


def test_fused_sequence_v_packed_matches_staged_pnq_on_ragged_gqa(
    sm12x_fused_attention_device,
) -> None:
    device = sm12x_fused_attention_device
    torch.manual_seed(953)
    query = torch.randn(5, 4, 64, device=device)
    key = torch.randn(33, 2, 64, device=device)
    value = torch.randn(33, 2, 64, device=device)
    cu_seqlens_q = torch.tensor([0, 5], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, 33], dtype=torch.int32, device=device)
    sink = torch.tensor([[.2, -.3, .1, -.4]], device=device)
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = lowbit_varlen_attention(
            query, key, value, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=5, max_seqlen_k=33, policy=policy, sink=sink, softcap=1.7,
            kernel="native_sequence_v_triton_fused",
        )
        staged = lowbit_varlen_attention(
            query, key, value, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=5, max_seqlen_k=33, policy=policy, sink=sink, softcap=1.7,
            kernel="native_sequence_v_triton_pnq",
        )

    assert fused.shape == (5, 4, 64)
    assert fused.dtype == query.dtype
    assert torch.isfinite(fused).all()
    assert torch.isfinite(staged).all()
    # Both paths use MXFP4 for Q/K, sequence-axis V, and PNQ weights. The
    # tolerance covers FP32 native reduction rounding at the same quantization.
    torch.testing.assert_close(fused, staged, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
@pytest.mark.parametrize("with_sink", [False, True])
def test_fused_sequence_v_dense_matches_staged_masks_and_empty_rows(
    sm12x_fused_attention_device, mask_kind, with_sink,
) -> None:
    device = sm12x_fused_attention_device
    torch.manual_seed(967)
    query = torch.randn(1, 5, 4, 64, device=device)
    key = torch.randn(1, 33, 2, 64, device=device)
    value = torch.randn(1, 33, 2, 64, device=device)
    if mask_kind == "bool":
        mask = torch.ones(1, 4, 5, 33, dtype=torch.bool, device=device)
        mask[0, 1, 2, ::3] = False
        mask[0, 2, 1, :] = False
    else:
        mask = torch.randn(1, 4, 5, 33, device=device) * .1
        mask[0, 1, 2, ::3] = -torch.inf
        mask[0, 2, 1, :] = -torch.inf
    sink = torch.zeros(1, 4, device=device) if with_sink else None
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = mxfp4_sequence_v_triton_fused_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
            softcap=1.7, causal=True,
        )
        staged = mxfp4_sequence_v_triton_pnq_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
            softcap=1.7, causal=True,
        )

    assert fused.shape == (1, 5, 4, 64)
    assert fused.dtype == query.dtype
    assert torch.isfinite(fused).all()
    assert torch.isfinite(staged).all()
    # The kernels share FP32 accumulation and MXFP4 operand/PNQ quantization;
    # compare after those defined rounding steps, including masked zero rows.
    torch.testing.assert_close(fused, staged, rtol=2e-4, atol=2e-4)
    assert torch.equal(fused[0, 1, 2], torch.zeros_like(fused[0, 1, 2]))


@pytest.mark.parametrize("score_dim,value_channels", [(64, 16), (96, 32)])
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
def test_fused_sequence_v_long_context_matches_staged_strided_masks_and_sinks(
    sm12x_fused_attention_device, score_dim, value_channels, mask_kind,
) -> None:
    from mirai.core.models import mxfp4_sequence_attention_triton as fused_module

    device = sm12x_fused_attention_device
    assert fused_module.mxfp4_sequence_attention_score_elements_per_cta(321) == 16 * 64
    torch.manual_seed(983)
    query = torch.randn(1, 17, 4, score_dim, device=device)
    key = torch.randn(1, 289, 2, score_dim, device=device)
    value = torch.randn(1, 289, 2, value_channels, device=device)
    if mask_kind == "bool":
        mask_storage = torch.empty(1, 4, 17, 578, dtype=torch.bool, device=device)
        mask = mask_storage[..., ::2]
        mask.fill_(True)
        mask[..., 7::11] = False
        mask[0, 2, 16] = False
    else:
        mask_storage = torch.empty(1, 4, 17, 578, dtype=torch.float32, device=device)
        mask = mask_storage[..., ::2]
        mask.copy_(torch.randn(1, 4, 17, 289, device=device) * .1)
        mask[..., 7::11] = -torch.inf
        mask[0, 2, 16] = -torch.inf
    assert mask.stride(-1) == 2
    # K=289 puts 31 sink logits in the 256:320 tile and the last sink in the next tile.
    sink = torch.randn(32, 4, device=device) * .1
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = mxfp4_sequence_v_triton_fused_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
        )
        staged = mxfp4_sequence_v_triton_pnq_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
        )

    assert fused.shape == (1, 17, 4, value_channels)
    assert fused.dtype == query.dtype
    assert torch.isfinite(fused).all()
    assert torch.isfinite(staged).all()
    torch.testing.assert_close(fused, staged, rtol=2e-4, atol=2e-4)
    assert torch.equal(fused[0, 16, 2], torch.zeros_like(fused[0, 16, 2]))


@pytest.mark.parametrize("sink_count", [0, 32])
def test_fused_sequence_v_long_context_empty_rows_return_zero(
    sm12x_fused_attention_device, sink_count,
) -> None:
    device = sm12x_fused_attention_device
    query = torch.zeros(1, 17, 1, 64, device=device)
    key = torch.zeros(1, 289, 1, 64, device=device)
    value = torch.ones(1, 289, 1, 16, device=device)
    mask_storage = torch.full((1, 1, 1, 578), -torch.inf, device=device)
    mask = mask_storage[..., ::2].expand(1, 1, 17, 289)
    sink = torch.zeros(sink_count, 1, device=device) if sink_count else None
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = mxfp4_sequence_v_triton_fused_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
        )
        staged = mxfp4_sequence_v_triton_pnq_attention(
            query, key, value, policy=policy, attn_mask=mask, sink=sink,
        )

    assert torch.equal(fused, torch.zeros_like(fused))
    assert torch.equal(staged, torch.zeros_like(staged))
    torch.testing.assert_close(fused, staged, rtol=0, atol=0)


def test_fused_sequence_v_long_context_preserves_full_row_pnq_quantization(
    sm12x_fused_attention_device,
) -> None:
    device = sm12x_fused_attention_device
    query = torch.zeros(1, 17, 1, 64, device=device)
    key = torch.zeros(1, 289, 1, 64, device=device)
    value = torch.zeros(1, 289, 1, 16, device=device)
    value[:, :32] = 1
    mask_storage = torch.full((1, 1, 1, 578), -torch.inf, device=device)
    mask_base = mask_storage[..., ::2]
    mask_base[..., :32] = math.log(.7)
    mask_base[..., 256:288] = 0
    mask = mask_base.expand(1, 1, 17, 289)
    assert mask.stride(-1) == 2
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = mxfp4_sequence_v_triton_fused_attention(
            query, key, value, policy=policy, attn_mask=mask,
        )
        staged = mxfp4_sequence_v_triton_pnq_attention(
            query, key, value, policy=policy, attn_mask=mask,
        )

    expected = torch.full_like(fused, 3 / 7)
    # Full-row PNQ quantization maps the .7 group to .75 and the unit group to 1.
    torch.testing.assert_close(fused, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(fused, staged, rtol=2e-4, atol=2e-4)


def test_pnq_flushes_sub_e8m0_probability_groups_to_zero() -> None:
    # Scores ~95 below the row max produce exp(-95) ~ 5.5e-42 (< 7.25 * 2^-128).
    # PNQ must flush such tail probability groups to zero without raising,
    # while explicit mxfp4_uos_pack still rejects out-of-range inputs.
    shifted = torch.zeros(1, 1, 2, 64)
    shifted[:, :, 0, :32] = -95.0
    shifted[:, :, 1, :32] = -102.0
    shifted[..., 32:] = 0.0

    ref_weights, ref_denom = pnq_unnormalized(shifted)
    _, qk_weights, qk_denom = lowbit_module._pnq_payload_and_denominator(
        shifted, native_pv=False,
    )
    payload, pv_weights, pv_denom = lowbit_module._pnq_payload_and_denominator(
        shifted, native_pv=True,
    )

    assert payload is not None
    assert torch.equal(ref_weights[..., :32], torch.zeros_like(ref_weights[..., :32]))
    assert torch.equal(ref_weights, qk_weights)
    assert torch.equal(ref_weights, pv_weights)
    assert torch.equal(ref_denom, qk_denom)
    assert torch.equal(ref_denom, pv_denom)
    assert payload.scales.reshape(2, 2)[:, 0].tolist() == [127, 127]
    with pytest.raises(ValueError, match="outside the E8M0 range"):
        mxfp4_uos_pack(torch.tensor([[float("nan")] + [0.0] * 31]))
    with pytest.raises(ValueError, match="outside the E8M0 range"):
        pnq_unnormalized(torch.tensor([[float("nan")] + [0.0] * 31]))


def test_fused_sequence_v_flushes_sub_e8m0_probability_groups_to_zero(
    sm12x_fused_attention_device,
) -> None:
    device = sm12x_fused_attention_device
    query = torch.zeros(1, 16, 1, 64, device=device)
    key = torch.zeros(1, 64, 1, 64, device=device)
    value = torch.zeros(1, 64, 1, 16, device=device)
    value[:, :32] = 1.0
    value[:, 32:] = 2.0
    mask = torch.zeros(1, 1, 16, 64, device=device)
    mask[:, :, :8, :32] = -95.0
    mask[:, :, 8:, :32] = -102.0
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=16 * 64)

    with torch.no_grad():
        fused = mxfp4_sequence_v_triton_fused_attention(
            query, key, value, policy=policy, attn_mask=mask,
        )
        staged = mxfp4_sequence_v_triton_pnq_attention(
            query, key, value, policy=policy, attn_mask=mask,
        )

    expected = torch.full_like(fused, 2.0)
    torch.testing.assert_close(fused, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(fused, staged, rtol=2e-4, atol=2e-4)
