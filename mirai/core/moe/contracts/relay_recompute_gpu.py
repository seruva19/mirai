"""Opt-in paired peak-allocation probe for relay versus standard expert autograd.

Run on the configured exclusive remote GPU:
MIRAI_REMOTE_GPU_TESTS=1 python -m pytest mirai/core/moe/contracts/relay_recompute_gpu.py -q -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch

from mirai.core.moe.contracts.relay_recompute import _compressed
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_relay_peak_allocated_and_training_parity():
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("relay probe requires SM80+")
    torch.manual_seed(745)
    experts, tokens, width, intermediate, top_k = 8, 4096, 256, 2048, 8
    module = _compressed(device, width=width, intermediate=intermediate, experts=experts, access="chunked_dequant")
    params = tuple(module.parameters())
    source = torch.randn(tokens, width, device=device, dtype=torch.bfloat16)
    score_source = torch.randn(tokens, top_k, device=device, dtype=torch.float32)
    indices = (torch.arange(tokens, device=device)[:, None] + torch.arange(top_k, device=device)[None, :]) % experts

    def run(mode):
        x = source.detach().clone().requires_grad_()
        scores = score_source.detach().clone().requires_grad_()
        torch.cuda.synchronize(device)
        start_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with active_moe_optimization_policy(MoEOptimizationPolicy(moe_expert_autograd=mode)):
            output = module.run_direct_routed(x, scores, indices)
            loss = output.float().square().mean()
            gradients = torch.autograd.grad(loss, (x, scores, *params))
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) - start_bytes
        values = tuple(t.detach().to(device="cpu", dtype=torch.float32) for t in (output, loss, *gradients))
        return peak, elapsed, values

    run("standard")
    run("relay_per_expert")
    standard_peak, standard_seconds, reference = run("standard")
    relay_peak, relay_seconds, candidate = run("relay_per_expert")
    print({"standard_peak_delta_bytes": standard_peak, "relay_peak_delta_bytes": relay_peak,
           "standard_seconds": standard_seconds, "relay_seconds": relay_seconds,
           "tokens": tokens, "experts": experts, "top_k": top_k, "width": width,
           "intermediate": intermediate, "dtype": "bfloat16", "seed": 745, "warmup": 1})
    output_atol = max(5e-3, float(reference[0].abs().max()) * 1e-2)
    torch.testing.assert_close(candidate[0], reference[0], rtol=5e-2, atol=output_atol)
    assert float((candidate[0] - reference[0]).abs().mean()) < 5e-3
    for expected, actual in zip(reference[1:], candidate[1:]):
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-3)
    assert relay_peak < standard_peak
