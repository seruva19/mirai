"""Exact SM80/SM86 output and gradient probes for the optional provider."""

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
