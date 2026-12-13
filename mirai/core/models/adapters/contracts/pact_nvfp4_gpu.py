"""SM120 numerical and aggregate cache residency probe for PACT."""

import time

import pytest
import torch

from mirai.core.models.adapters.contracts.pact_nvfp4 import _host
from mirai.core.models.compressed_weights.execution.pact_nvfp4_lora import (
    PactForwardCache, PactRecipe, PactWeightLayouts, pact_cache_residency, pact_lora_linear, pact_nonlinear,
    pack_pact_tensor,
)
from mirai.core.moe.runtime.gemm import probe_backend
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120 CUDA")
@pytest.mark.parametrize("weight_rule,input_rule,gradient_rule", [
    ("standard", "standard", "standard"), ("tile16", "standard", "standard"),
    ("standard", "tile16", "standard"), ("standard", "standard", "tile16"),
    ("tile16", "tile16", "tile16"),
])
def test_sm120_native_quantized_reference_and_layer_cache_residency(weight_rule, input_rule, gradient_rule):
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    status = probe_backend("scaled_mm_fp4", device=device)
    if not status.available:
        pytest.skip(status.reason)
    torch.manual_seed(2020)
    layouts = PactWeightLayouts.from_forward(pack_pact_tensor(torch.randn(32, 32, device=device), PactRecipe(weight_rule)))
    base = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    a = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    b = torch.randn(32, 4, device=device, dtype=torch.bfloat16)
    dy = torch.randn(8, 32, device=device, dtype=torch.bfloat16)

    def run(native):
        x, aa, bb = (value.detach().clone().requires_grad_() for value in (base, a, b))
        with PactForwardCache(1 << 20) as cache:
            output = pact_lora_linear(x, aa, bb, layouts, cache, native=native, recipe=PactRecipe(input_rule),
                                      gradient_recipe=PactRecipe(gradient_rule))
            grads = torch.autograd.grad(output, (x, aa, bb), dy)
        return output, grads

    reference, reference_grads = run(False)
    actual, actual_grads = run(True)
    torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.125)
    torch.testing.assert_close(actual.float().square().mean(), reference.float().square().mean(), rtol=0.03, atol=0.125)
    for left, right in zip(actual_grads, reference_grads):
        torch.testing.assert_close(left, right, rtol=0.03, atol=0.125)

    def measure(native):
        run(native)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(5):
            run(native)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - started) * 200.0, torch.cuda.max_memory_allocated(device)

    reference_ms, reference_peak = measure(False)
    native_ms, native_peak = measure(True)
    print(f"PACT reference step ms={reference_ms:.3f}, peak bytes={reference_peak}; "
          f"native step ms={native_ms:.3f}, peak bytes={native_peak}")

    model = torch.nn.ModuleList([_host().to(device), _host().to(device)])
    for owner in model:
        for adapter in owner.expert_lora.values():
            adapter.to(dtype=torch.bfloat16)
    routed_base = torch.randn(8, 16, device=device, dtype=torch.bfloat16)
    torch.cuda.reset_peak_memory_stats(device)
    with active_moe_optimization_policy(MoEOptimizationPolicy(pact_nvfp4_dataflow=True)):
        for owner in model:
            owner.run_direct_routed(routed_base, torch.ones(8, 1, device=device, dtype=torch.bfloat16),
                                    torch.zeros(8, 1, dtype=torch.long, device=device))
    torch.cuda.synchronize(device)
    report = pact_cache_residency(model)
    assert report.owners == 2
    assert 0 < report.resident_bytes <= report.capacity_bytes == 2 * 256 * 1024 * 1024
    print(f"PACT aggregate cached transpose bytes={report.resident_bytes}, "
          f"aggregate capacity bytes={report.capacity_bytes}, "
          f"CUDA peak allocated bytes={torch.cuda.max_memory_allocated(device)}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120 CUDA")
def test_sm120_compiled_nonlinear_gradients_and_routed_step():
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    status = probe_backend("scaled_mm_fp4", device=device)
    if not status.available:
        pytest.skip(status.reason)

    def nonlinear_run(gate_base, up_base, activation, dy, compiled):
        gate = gate_base.detach().clone().requires_grad_()
        up = up_base.detach().clone().requires_grad_()
        gated = activation != "gelu7"
        out = pact_nonlinear(gate, up if gated else None, activation,
                             compiled_backward=compiled)
        return out, torch.autograd.grad(out, (gate, up) if gated else (gate,), dy)

    for dtype in (torch.float32, torch.bfloat16):
        for activation in ("silu", "swiglu7", "gelu7"):
            for rows in (1, 3, 33):
                gate_values = torch.tensor([6.99, 7.0, 7.01, 8.0, -8.0, -0.5, 0.0, 1.0,
                                            3.0, -1.0, 7.0, 8.0, 6.0, -3.0, 2.0, 0.5], device=device)
                up_values = torch.tensor([-7.01, -7.0, -6.99, -8.0, 6.99, 7.0, 7.01, 8.0,
                                          0.0, 2.0, -7.0, 7.0, -8.0, 8.0, -1.0, 3.0], device=device)
                gate_base = gate_values.repeat(rows * 2).reshape(rows, 32).to(dtype)
                up_base = up_values.repeat(rows * 2).reshape(rows, 32).to(dtype)
                dy = torch.linspace(-1, 1, rows * 32, device=device).reshape(rows, 32).to(dtype)

                expected, expected_grads = nonlinear_run(gate_base, up_base, activation, dy, False)
                actual, actual_grads = nonlinear_run(gate_base, up_base, activation, dy, True)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for left, right in zip(actual_grads, expected_grads):
                    assert left.dtype == dtype
                    torch.testing.assert_close(left, right, rtol=0.005, atol=0.005)

    gate = gate_base.detach().clone().requires_grad_()
    up = up_base.detach().clone().requires_grad_()
    dy = dy.detach().clone().requires_grad_()
    output = pact_nonlinear(gate, up, "swiglu7", compiled_backward=True)
    (dg,) = torch.autograd.grad(output, gate, dy, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice"):
        dg.sum().backward()
    with torch.no_grad():
        assert not pact_nonlinear(gate, up, "swiglu7", compiled_backward=True).requires_grad

    torch.manual_seed(2022)
    host = _host().to(device=device)
    for adapter in host.expert_lora.values():
        adapter.to(dtype=torch.bfloat16)
    base = torch.randn(8, 16, device=device, dtype=torch.bfloat16) * 0.1
    score_base = torch.rand(8, 1, device=device, dtype=torch.bfloat16)
    indices = torch.tensor([[0], [1], [1], [0], [1], [0], [0], [1]], device=device)
    parameters = tuple(host.parameters())

    def routed_run(compiled):
        x = base.detach().clone().requires_grad_()
        scores = score_base.detach().clone().requires_grad_()
        policy = MoEOptimizationPolicy(pact_nvfp4_dataflow=True, pact_nvfp4_compiled_backward=compiled)
        with active_moe_optimization_policy(policy):
            output = host.run_direct_routed(x, scores, indices)
            loss = output.float().square().mean()
            gradients = torch.autograd.grad(loss, (x, scores, *parameters))
        return output, loss, gradients

    expected, expected_loss, expected_grads = routed_run(False)
    actual, actual_loss, actual_grads = routed_run(True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, rtol=0.03, atol=0.02)

    def measure(compiled):
        for _ in range(3):
            routed_run(compiled)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(10):
            routed_run(compiled)
        torch.cuda.synchronize(device)
        return (time.perf_counter() - started) * 100.0, torch.cuda.max_memory_allocated(device)

    eager_ms, eager_peak = measure(False)
    compiled_ms, compiled_peak = measure(True)
    print(f"PACT routed eager step ms={eager_ms:.3f}, peak allocated bytes={eager_peak}; "
          f"compiled backward step ms={compiled_ms:.3f}, peak allocated bytes={compiled_peak}")
