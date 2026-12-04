"""SM120 provider acceptance for paired SharQ with compatible scale views."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest
import torch

from mirai.core.models.compressed_weights.quantization.sharq_fp4 import (
    SharQBackend, sharq_decompose, sharq_grouped_fp4,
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
