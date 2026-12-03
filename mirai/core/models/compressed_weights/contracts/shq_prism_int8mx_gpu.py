"""Exact SM80/SM86 output and gradient probes for INT8 MXFP4 execution."""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

from mirai.core.models.compressed_weights.contracts.shq_prism_int8mx import (
    _payload, _shq_expert_artifact, _shq_expert_owner, _shq_reconstructed_route,
)
from mirai.core.models.compressed_weights.quantization.microscaling_quant import _pack_nibbles
from mirai.core.models.compressed_weights.quantization.shq_prism_int8mx import grouped_int8_mxfp4
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="configured remote CUDA validation required",
)


@pytest.mark.parametrize("ends", [(3, 3, 7), (0, 0, 0), (1, 4, 9)])
def test_sm80_sm86_provider_exact_output_and_gradients(ends):
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    if importlib.util.find_spec("mirai_int8_mxfp4_provider") is None:
        if os.environ.get("MIRAI_REQUIRE_INT8_MXFP4") == "1":
            pytest.fail("required INT8 MXFP4 provider is not installed")
        pytest.skip("INT8 MXFP4 provider is not installed")
    device = torch.device("cuda")
    payload = _payload(n=16, k=64, groups=3, device=device)
    torch.manual_seed(138)
    inputs = torch.randn(ends[-1], 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    offsets = torch.tensor(ends, dtype=torch.int32, device=device)
    actual = grouped_int8_mxfp4(inputs, payload, offsets, native=True)
    reference = grouped_int8_mxfp4(reference_inputs, payload, offsets)
    assert torch.equal(actual, reference)
    actual.float().sum().backward()
    reference.float().sum().backward()
    assert torch.equal(inputs.grad, reference_inputs.grad)


def test_sm80_sm86_provider_rejects_unsupported_geometry():
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    payload = _payload(n=16, k=33, groups=3, device="cuda")
    with pytest.raises(RuntimeError, match="K divisible by 32"):
        grouped_int8_mxfp4(torch.ones(1, 33, device="cuda", dtype=torch.bfloat16), payload,
                           torch.tensor([1, 1, 1], device="cuda"), native=True)


def test_sm80_sm86_provider_extreme_scale_products():
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    if importlib.util.find_spec("mirai_int8_mxfp4_provider") is None:
        if os.environ.get("MIRAI_REQUIRE_INT8_MXFP4") == "1":
            pytest.fail("required INT8 MXFP4 provider is not installed")
        pytest.skip("INT8 MXFP4 provider is not installed")
    original = _payload(n=16, k=64, groups=1, device="cuda")
    codes = torch.ones((1, 32, 32), dtype=torch.uint8, device="cuda")
    scales = torch.tensor([254, 0] * 16, dtype=torch.uint8, device="cuda").reshape(1, 32)
    payload = GroupedFP4Payload(_pack_nibbles(codes), scales, original.global_scales, original.meta)
    inputs = torch.cat((torch.full((1, 32), 2.0 ** -100, device="cuda"),
                        torch.full((1, 32), 2.0 ** 100, device="cuda")), dim=-1).to(torch.bfloat16)
    offsets = torch.tensor([1], dtype=torch.int32, device="cuda")
    reference = grouped_int8_mxfp4(inputs, payload, offsets)
    actual = grouped_int8_mxfp4(inputs, payload, offsets, native=True)
    assert torch.isfinite(reference).all() and torch.equal(actual, reference)


@pytest.mark.parametrize("n,k,ends", [(7, 32, (0, 0, 0)), (7, 64, (1, 1, 33)),
                                       (17, 96, (2, 19, 53)), (16, 32, (0, 1, 258))])
def test_sm80_sm86_torch_int8_mx_exact_output_and_input_gradients(n, k, ends):
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    device = torch.device("cuda")
    payload = _payload(n=n, k=k, groups=3, device=device)
    torch.manual_seed(195)
    inputs = torch.randn(ends[-1], 2 * k, dtype=torch.bfloat16, device=device)[:, ::2].detach().requires_grad_()
    reference_inputs = inputs.detach().clone().requires_grad_()
    offsets = torch.tensor(ends, dtype=torch.int32, device=device)
    actual = grouped_int8_mxfp4(inputs, payload, offsets, torch_sm80=True)
    reference = grouped_int8_mxfp4(reference_inputs, payload, offsets)
    assert torch.equal(actual, reference)
    actual.float().square().sum().backward()
    reference.float().square().sum().backward()
    assert torch.equal(inputs.grad, reference_inputs.grad)


def test_sm80_sm86_torch_int8_mx_extreme_scale_cancellation():
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    original = _payload(n=7, k=64, groups=1, device="cuda")
    codes = torch.full((1, 14, 32), 7, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, 14), 254, dtype=torch.uint8, device="cuda")
    payload = GroupedFP4Payload(_pack_nibbles(codes), scales, original.global_scales, original.meta)
    inputs = torch.cat((torch.full((1, 32), 2.0 ** 100, device="cuda"),
                        torch.full((1, 32), -(2.0 ** 100), device="cuda")), dim=1).to(torch.bfloat16)
    offsets = torch.tensor([1], dtype=torch.int32, device="cuda")
    actual = grouped_int8_mxfp4(inputs, payload, offsets, torch_sm80=True)
    reference = grouped_int8_mxfp4(inputs, payload, offsets)
    assert torch.equal(actual, reference) and torch.isfinite(actual).all() and torch.count_nonzero(actual) == 0


def test_sm80_sm86_torch_int8_mx_rejects_unsupported_and_propagates_oom(monkeypatch):
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    inputs = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    payload = _payload(n=7, k=32, groups=1, device="cuda")
    offsets = torch.tensor([1], device="cuda")
    partial = _payload(n=7, k=33, groups=1, device="cuda")
    with pytest.raises(RuntimeError, match="K divisible by 32"):
        grouped_int8_mxfp4(torch.ones(1, 33, device="cuda"), partial, offsets, torch_sm80=True)
    monkeypatch.setattr(torch, "_int_mm", None, raising=False)
    with pytest.raises(RuntimeError, match="requires torch._int_mm"):
        grouped_int8_mxfp4(inputs, payload, offsets, torch_sm80=True)

    def oom(*args):
        raise torch.cuda.OutOfMemoryError("intentional OOM")

    monkeypatch.setattr(torch, "_int_mm", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="intentional OOM"):
        grouped_int8_mxfp4(inputs, payload, offsets, torch_sm80=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 9))
    with pytest.raises(RuntimeError, match="SM80 or SM86"):
        grouped_int8_mxfp4(inputs, payload, offsets, torch_sm80=True)


def test_sm80_sm86_torch_int8_mx_direct_routed_mlp_and_adapter_gradients():
    if torch.cuda.get_device_capability() not in {(8, 0), (8, 6)}:
        pytest.skip("exact SM80 or SM86 required")
    from mirai.core.models.compressed_weights import CompressedGroupedExperts
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy

    torch.manual_seed(196)
    device = torch.device("cuda")
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="mxfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 32, 32, device=device) / 8)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2).to(device)
    with torch.no_grad():
        adapter.lora_a.normal_(std=0.1)
        adapter.lora_b.normal_(std=0.1)
    inputs = torch.randn(5, 32, dtype=torch.bfloat16, device=device, requires_grad=True)
    ref_inputs = inputs.detach().clone().requires_grad_()
    scores = torch.randn(5, 2, device=device, requires_grad=True)
    ref_scores = scores.detach().clone().requires_grad_()
    routes = torch.tensor([[0, 2], [2, 0], [0, 2], [2, 0], [2, 0]], device=device)
    policy = dict(moe_gemm_backend_forward="grouped_fp8_fp4_ref")
    with active_moe_optimization_policy(MoEOptimizationPolicy(**policy, quant_grid_rotation_mode="int8_mxfp4_torch_sm80")):
        actual = host.run_direct_routed(inputs, scores, routes)
    with active_moe_optimization_policy(MoEOptimizationPolicy(**policy, quant_grid_rotation_mode="int8_mxfp4_ref")):
        reference = host.run_direct_routed(ref_inputs, ref_scores, routes)
    assert torch.equal(actual, reference)
    loss = actual.float().square().mean()
    reference_loss = reference.float().square().mean()
    assert torch.equal(loss, reference_loss)
    params = tuple(adapter.parameters())
    gradients = torch.autograd.grad(loss, (inputs, scores, *params))
    reference_gradients = torch.autograd.grad(reference_loss, (ref_inputs, ref_scores, *params))
    for actual_grad, expected_grad in zip(gradients, reference_gradients):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("rotated", [False, True])
def test_shq_prism_packed_experts_bfloat16_output_dx_and_adapter_gradients(rotated):
    import weakref

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 or later required")
    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=rotated)
    owner = _shq_expert_owner(packed, manifest).to("cuda")
    provider = owner._physical_weight_provider
    adapter = owner.attach_expert_lora(tensor_name="w1", adapter_name="test", rank=2, alpha=2.0).to("cuda")
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.uniform_(-0.2, 0.2)
    x = torch.randn(5, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.6, 0.4], [0.1, 0.9]], device="cuda")
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1], [0, 1]], device="cuda")
    weights = []
    materialize = provider.materialize_expert

    def tracked(*args, **kwargs):
        result = materialize(*args, **kwargs)
        weights.append(weakref.ref(result))
        return result

    provider.materialize_expert = tracked
    actual = owner.run_direct_routed(x, scores, routes)
    assert weights and all(reference() is None for reference in weights)
    provider.materialize_expert = materialize
    expected = _shq_reconstructed_route(owner, reference_x, scores, routes)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    params = tuple(adapter.parameters())
    actual_grad = torch.autograd.grad(actual.float().square().sum(), (x, *params))
    expected_grad = torch.autograd.grad(expected.float().square().sum(), (reference_x, *params))
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, rtol=5e-2, atol=5e-2)
