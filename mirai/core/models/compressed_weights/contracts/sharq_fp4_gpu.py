"""SM120 provider acceptance for paired SharQ with compatible scale views."""

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pytest
import torch

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    _encode_e2m1,
    _pack_nibbles,
    dequantize_microscaling,
)
from mirai.core.models.compressed_weights.quantization.sharq_cusparselt import (
    prepare_sharq_cusparselt_operands,
)
from mirai.core.models.compressed_weights.quantization.sharq_cusparselt_runtime import (
    execute_sharq_cusparselt,
    sharq_cusparselt_status,
)
from mirai.core.models.compressed_weights.quantization.sharq_fp4 import (
    SharQBackend, prepare_sharq_activation, sharq_decompose, sharq_grouped_fp4,
    sharq_weight_scale_views,
)
from mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact import (
    quantize_sharq_shared_weight, transform_packed_state_sharq,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights.packed.packed_state import (
    export_compressed_weights_packed_state, load_compressed_weights_packed_state,
)
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.core.moe.runtime import gemm


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="configured remote CUDA validation required",
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_official_prepare_underflow_differs_from_mirai_v1():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("sharq_ops") is None:
        pytest.skip("requires the official sharq_ops extension")
    import sharq_ops

    # https://github.com/actypedef/SharQ/blob/3cc584fe48e32e59c8b4e37323470dcdd606bb11/model/quantize.py
    # https://github.com/actypedef/SharQ/blob/3cc584fe48e32e59c8b4e37323470dcdd606bb11/kernels/src/fused_sparse_prepare.cu
    rows = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
    rows[0, 0], rows[0, 32] = 1.0, 2.0 ** -20
    reference = sharq_decompose(rows, selector="pair48")
    assert reference.sparse[0, 32].item() == 0.0
    assert reference.residual[0, 32].item() == 0.0

    scale = rows.float().abs().amax() / (448.0 * 6.0)
    normalized = (rows.float() / scale).to(torch.bfloat16)
    sparse_codes, _, _, _ = sharq_ops.fused_sparse_residual_quantize_x_debug(normalized, 128)
    assert int(sparse_codes[0, 16].item()) & 0x0F == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_provider_receives_shared_codes_and_logical_scale_views(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    encoded = [quantize_sharq_shared_weight(torch.randn(128, 128), max_elements=16384)
               for _ in range(2)]
    payload = GroupedFP4Payload(
        torch.stack([value[0] for value in encoded]).cuda(),
        torch.stack([value[1] for value in encoded]).cuda(),
        torch.stack([value[2] for value in encoded]).cuda(), encoded[0][3],
    )
    calls = []

    def provider(rows, codes, sparse, dense, globals_, ends):
        calls.append(True)
        assert codes.data_ptr() == payload.codes.data_ptr()
        assert sparse.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
        assert dense.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
        assert sparse.shape == (2, 128, 4) and sparse.stride(-1) == 2
        assert dense.shape == (2, 128, 8) and globals_.data_ptr() == payload.global_scales.data_ptr()
        assert ends == (2, 3)
        return rows.new_zeros((3, 128))

    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", types.SimpleNamespace(grouped_nvfp4_v1=provider))
    rows = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    result = sharq_grouped_fp4(rows, payload, torch.tensor([2, 3], device="cuda"), selector="pair48", native=True)
    assert result.shape == (3, 128) and calls == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_provider_paired_output_loss_and_input_gradient():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("mirai_sharq_provider") is None:
        pytest.skip("requires the optional SharQ SM120 provider")
    torch.manual_seed(842)
    encoded = [quantize_sharq_shared_weight(torch.randn(128, 128) * scale, max_elements=16384)
               for scale in (1, 2, 4)]
    payload = GroupedFP4Payload(torch.stack([x[0] for x in encoded]).cuda(),
                                torch.stack([x[1] for x in encoded]).cuda(),
                                torch.stack([x[2] for x in encoded]).cuda(), encoded[0][3])
    boundaries = torch.tensor([3, 3, 8], device="cuda", dtype=torch.int32)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    native = sharq_grouped_fp4(x, payload, boundaries, selector="pair48", native=True)
    reference = sharq_grouped_fp4(xr, payload, boundaries, selector="pair48")
    loss, reference_loss = native.float().square().mean(), reference.float().square().mean()
    torch.testing.assert_close(native, reference, rtol=0.03, atol=0.08)
    torch.testing.assert_close(loss, reference_loss, rtol=0.03, atol=0.08)
    dx, dx_ref = torch.autograd.grad(loss, x)[0], torch.autograd.grad(reference_loss, xr)[0]
    torch.testing.assert_close(dx, dx_ref, rtol=0.05, atol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
@pytest.mark.parametrize("selector", ["element24", "pair48"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sm120_dense_two_products_output_loss_and_input_gradient(selector, dtype):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    torch.manual_seed(844)
    encoded = [quantize_sharq_shared_weight(torch.randn(37, 96) * scale, max_elements=3552)
               for scale in (1, 2, 4)]
    payload = GroupedFP4Payload(torch.stack([x[0] for x in encoded]).cuda(),
                                torch.stack([x[1] for x in encoded]).cuda(),
                                torch.stack([x[2] for x in encoded]).cuda(), encoded[0][3])
    boundaries = torch.tensor([2, 2, 6], device="cuda", dtype=torch.int32)
    x = torch.randn(6, 96, device="cuda", dtype=dtype)
    x[0, :8] = 1
    x[1, 0], x[1, 32] = 32, 2.0 ** -20
    x.requires_grad_()
    xr = x.detach().clone().requires_grad_()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        actual = sharq_grouped_fp4(x, payload, boundaries, selector=selector, backend=SharQBackend.SM120_DENSE)
        reference = sharq_grouped_fp4(xr, payload, boundaries, selector=selector)
    loss, reference_loss = actual.float().square().mean(), reference.float().square().mean()
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.08)
    torch.testing.assert_close(loss, reference_loss, rtol=0.03, atol=0.08)
    dx, dx_ref = torch.autograd.grad(loss, x)[0], torch.autograd.grad(reference_loss, xr)[0]
    torch.testing.assert_close(dx, dx_ref, rtol=0.05, atol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_provider_routed_mlp_and_adapter_gradients():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("mirai_sharq_provider") is None:
        pytest.skip("requires the optional SharQ SM120 provider")
    _run_sm120_routed_mlp_and_adapter_gradients("sharq_nvfp4_sm120", "pair48")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
@pytest.mark.parametrize("selector", ["element24", "pair48"])
def test_sm120_dense_routed_mlp_and_adapter_gradients(selector):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    _run_sm120_routed_mlp_and_adapter_gradients("sharq_nvfp4_dense_sm120", selector)


def _run_sm120_routed_mlp_and_adapter_gradients(backend, selector):
    torch.manual_seed(843)
    root = torch.nn.Module()
    root.experts = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        root.experts.load_dense_weight(key, torch.randn(3, 128, 128) / 8)
    tensors, manifest = export_compressed_weights_packed_state(root)
    converted, converted_manifest, _ = transform_packed_state_sharq(
        tensors, manifest, source_fingerprint="sha256:" + "a" * 64,
        max_artifact_bytes=1_000_000, max_projection_elements=16384,
    )
    load_compressed_weights_packed_state(root, converted, converted_manifest)
    host = root.experts
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_a.normal_(0, 0.1)
        adapter.lora_b.normal_(0, 0.1)
    host.cuda()
    adapter.to(dtype=torch.bfloat16)
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(5, 1, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    indices = torch.tensor([[0], [2], [0], [2], [2]], device="cuda")
    with active_moe_optimization_policy(MoEOptimizationPolicy(
        moe_gemm_backend_forward=backend, sharq_activation_decomp=True, sharq_selector=selector
    )):
        native = host.run_direct_routed(x, scores, indices)
    with active_moe_optimization_policy(MoEOptimizationPolicy(
        moe_gemm_backend_forward="grouped_fp8_fp4_ref", sharq_activation_decomp=True, sharq_selector=selector
    )):
        reference = host.run_direct_routed(xr, sr, indices)
    loss, reference_loss = native.float().square().mean(), reference.float().square().mean()
    torch.testing.assert_close(native, reference, rtol=0.08, atol=0.12)
    torch.testing.assert_close(loss, reference_loss, rtol=0.08, atol=0.12)
    variables = (x, scores, adapter.lora_a, adapter.lora_b)
    reference_variables = (xr, sr, adapter.lora_a, adapter.lora_b)
    gradients = torch.autograd.grad(loss, variables)
    reference_gradients = torch.autograd.grad(reference_loss, reference_variables)
    for gradient, reference_gradient in zip(gradients, reference_gradients):
        torch.testing.assert_close(gradient, reference_gradient, rtol=0.1, atol=0.03)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_sparse_triton_odd_rows_features_empty_group_and_input_gradient(monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("triton") is None:
        pytest.skip("requires Triton")
    probe = gemm.probe_backend(
        "sharq_nvfp4_sparse_triton_sm120", device=torch.device("cuda")
    )
    if not probe.available:
        pytest.skip(probe.reason)

    # This route is implemented by Mirai's Triton kernel and must not consult
    # the optional external SharQ provider.
    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", None)
    torch.manual_seed(845)
    encoded = [
        quantize_sharq_shared_weight(
            torch.randn(37, 128) * scale,
            max_elements=37 * 128,
        )
        for scale in (1, 2, 4)
    ]
    payload = GroupedFP4Payload(
        torch.stack([value[0] for value in encoded]).cuda(),
        torch.stack([value[1] for value in encoded]).cuda(),
        torch.stack([value[2] for value in encoded]).cuda(),
        encoded[0][3],
    )
    # Five input rows and 37 output features exercise partial row and column tiles;
    # expert 1 receives no rows.
    boundaries = torch.tensor([2, 2, 5], device="cuda", dtype=torch.int32)
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16)
    x[0, :8] = 1
    x.requires_grad_()
    xr = x.detach().clone().requires_grad_()

    actual = sharq_grouped_fp4(
        x,
        payload,
        boundaries,
        selector="pair48",
        backend=SharQBackend.SM120_SPARSE_TRITON,
    )
    reference = sharq_grouped_fp4(xr, payload, boundaries, selector="pair48")
    loss, reference_loss = actual.float().square().mean(), reference.float().square().mean()
    assert actual.shape == reference.shape == (5, 37)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.08)
    torch.testing.assert_close(loss, reference_loss, rtol=0.03, atol=0.08)
    dx, dx_ref = torch.autograd.grad(loss, x)[0], torch.autograd.grad(reference_loss, xr)[0]
    torch.testing.assert_close(dx, dx_ref, rtol=0.05, atol=0.01)


def _require_sm120_cusparselt(*, require_sharq_backend=False):
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("exact CUDA SM120 required")
    available, reason = sharq_cusparselt_status(device)
    if not available:
        pytest.skip(reason)
    if require_sharq_backend:
        probe = gemm.probe_backend("sharq_nvfp4_cusparselt_sm120", device=device)
        if not probe.available:
            pytest.skip(probe.reason)
    return device


def test_sm120_cusparselt_execute_matches_decoded_fp32_for_ragged_mn():
    device = _require_sm120_cusparselt()
    torch.manual_seed(1841)
    m, n, k = 3, 37, 128
    rows = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    rows[0, :8] = torch.tensor(
        [1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.bfloat16,
        device=device,
    )
    weight = torch.randn(n, k)
    codes, scales, global_scale, meta = quantize_sharq_shared_weight(
        weight, max_elements=n * k
    )
    payload = GroupedFP4Payload(
        codes.unsqueeze(0).to(device),
        scales.unsqueeze(0).to(device),
        global_scale.unsqueeze(0).to(device),
        meta,
    )
    prepared = prepare_sharq_activation(rows, selector="pair48")
    pair48 = prepared.pair48_sparse
    assert pair48 is not None
    weight_views = sharq_weight_scale_views(payload)
    operands = prepare_sharq_cusparselt_operands(
        pair48.packed_codes,
        pair48.pair_ids,
        prepared.sparse_scale_codes_q32,
        payload.codes[0].reshape(-1, 8),
        weight_views.sparse[0],
    )
    actual = execute_sharq_cusparselt(operands)

    assert (operands.logical_m, operands.logical_n, operands.logical_k) == (m, n, k)
    assert (operands.padded_m, operands.padded_n, operands.padded_k) == (128, 128, 128)
    assert actual.shape == (m, n) and actual.dtype == torch.float32
    assert actual.is_contiguous()
    decoded_weight = dequantize_microscaling(
        payload.codes[0],
        payload.scales[0],
        payload.global_scales[0],
        payload.meta,
        dtype=torch.float32,
        device=device,
    )
    decoded_sparse = sharq_decompose(rows, selector="pair48").sparse
    expected = decoded_sparse @ decoded_weight.t()
    outer_scale = prepared.global_scale.double() * payload.global_scales[0].double()
    scaled_actual = (actual.double() * outer_scale).float()
    torch.testing.assert_close(scaled_actual, expected, rtol=5e-3, atol=5e-3)


def test_sm120_cusparselt_execute_cancellation_sensitive_pairs():
    device = _require_sm120_cusparselt()
    m, n, k = 1, 1, 128
    pair_template = (0, 1, 4, 5, 8, 9, 12, 13)
    pair_ids = torch.tensor(pair_template, dtype=torch.uint8, device=device)
    pair_ids = pair_ids.view(1, 1, 8).expand(m, k // 32, 8).contiguous()
    activation_codes = torch.full((m, k // 32, 8), 0x22, dtype=torch.uint8, device=device)
    activation_scales = torch.full((m, k // 32), 0x38, dtype=torch.uint8, device=device)
    weight_values = torch.zeros((n, k), dtype=torch.float32, device=device)
    logical_activation = torch.zeros_like(weight_values)
    for block in range(k // 32):
        for slot, pair in enumerate(pair_template):
            sign = 1.0 if slot < 4 else -1.0
            start = block * 32 + pair * 2
            weight_values[0, start : start + 2] = sign
            logical_activation[0, start : start + 2] = 1.0
    weight_codes = _pack_nibbles(
        _encode_e2m1(weight_values).reshape(n, k // 16, 16)
    ).reshape(n * (k // 16), 8)
    weight_scales = torch.full((n, k // 32), 0x38, dtype=torch.uint8, device=device)
    operands = prepare_sharq_cusparselt_operands(
        activation_codes,
        pair_ids,
        activation_scales,
        weight_codes,
        weight_scales,
    )
    expected = logical_activation @ weight_values.t()
    assert torch.equal(expected, torch.zeros_like(expected))
    actual = execute_sharq_cusparselt(operands)
    assert actual.shape == (m, n) and actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)


def test_sm120_cusparselt_full_routed_mlp_and_adapter_gradients():
    _require_sm120_cusparselt(require_sharq_backend=True)
    _run_sm120_routed_mlp_and_adapter_gradients(
        "sharq_nvfp4_cusparselt_sm120", "pair48"
    )
