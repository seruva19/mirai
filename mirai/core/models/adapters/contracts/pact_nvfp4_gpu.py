"""SM120 numerical and aggregate cache residency probe for PACT."""

import time

import pytest
import torch

from mirai.core.models.adapters.contracts.pact_nvfp4 import _host
from mirai.core.models.compressed_weights.execution.pact_nvfp4_lora import (
    PactForwardCache, PactWeightLayouts, pact_cache_residency, pact_lora_linear, pack_pact_tensor,
)
from mirai.core.moe.runtime.gemm import probe_backend
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM120 CUDA")
def test_sm120_native_quantized_reference_and_layer_cache_residency():
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) != (12, 0):
        pytest.skip("requires SM120")
    status = probe_backend("scaled_mm_fp4", device=device)
    if not status.available:
        pytest.skip(status.reason)
    torch.manual_seed(2020)
    layouts = PactWeightLayouts.from_forward(pack_pact_tensor(torch.randn(32, 32, device=device)))
    base = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
    a = torch.randn(4, 32, device=device, dtype=torch.bfloat16)
    b = torch.randn(32, 4, device=device, dtype=torch.bfloat16)
    dy = torch.randn(8, 32, device=device, dtype=torch.bfloat16)

    def run(native):
        x, aa, bb = (value.detach().clone().requires_grad_() for value in (base, a, b))
        with PactForwardCache(1 << 20) as cache:
            output = pact_lora_linear(x, aa, bb, layouts, cache, native=native)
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
    torch.cuda.reset_peak_memory_stats(device)
    with active_moe_optimization_policy(MoEOptimizationPolicy(pact_nvfp4_dataflow=True)):
        for owner in model:
            owner.run_direct_routed(base, torch.ones(8, 1, device=device),
                                    torch.zeros(8, 1, dtype=torch.long, device=device))
    torch.cuda.synchronize(device)
    report = pact_cache_residency(model)
    assert report.owners == 2
    assert 0 < report.resident_bytes <= report.capacity_bytes == 2 * 256 * 1024 * 1024
    print(f"PACT aggregate cached transpose bytes={report.resident_bytes}, "
          f"aggregate capacity bytes={report.capacity_bytes}, "
          f"CUDA peak allocated bytes={torch.cuda.max_memory_allocated(device)}")
