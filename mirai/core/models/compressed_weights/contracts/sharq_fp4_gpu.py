"""SM120 provider acceptance for paired SharQ with compatible scale views."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling
from mirai.core.models.compressed_weights.quantization.sharq_fp4 import sharq_grouped_fp4
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA SM120")
def test_sm120_provider_paired_output_loss_and_input_gradient():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("mirai_sharq_provider") is None:
        pytest.skip("requires the optional SharQ SM120 provider")
    torch.manual_seed(842)
    encoded = [quantize_microscaling("nvfp4", torch.randn(128, 128, device="cuda") * scale)
               for scale in (1, 2, 4)]
    codes = torch.stack([x[0] for x in encoded])
    scales = torch.stack([x[1] for x in encoded]).reshape(3, 128, 8)
    scales[..., 1::2] = scales[..., 0::2]
    payload = GroupedFP4Payload(codes, scales.reshape(3, -1), torch.stack([x[2] for x in encoded]), encoded[0][3])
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
def test_sm120_provider_routed_mlp_and_adapter_gradients():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires CUDA SM120")
    if importlib.util.find_spec("mirai_sharq_provider") is None:
        pytest.skip("requires the optional SharQ SM120 provider")
    torch.manual_seed(843)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 128, 128) / 8)
        scales = getattr(host, f"{key}_mx_scale").reshape(3, 128, 8)
        scales[..., 1::2] = scales[..., 0::2]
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
        moe_gemm_backend_forward="sharq_nvfp4_sm120", sharq_activation_decomp=True, sharq_selector="pair48"
    )):
        native = host.run_direct_routed(x, scores, indices)
    with active_moe_optimization_policy(MoEOptimizationPolicy(
        moe_gemm_backend_forward="grouped_fp8_fp4_ref", sharq_activation_decomp=True, sharq_selector="pair48"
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
