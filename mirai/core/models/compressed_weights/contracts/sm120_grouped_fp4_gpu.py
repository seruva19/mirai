"""Remote SM120 probes for the actual mixed-operand grouped operator."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
    GroupedFP4Payload, grouped_fp8_fp4_native, grouped_fp8_fp4_reference,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="configured remote CUDA validation required",
)


@pytest.mark.parametrize("fmt,rule", [("mxfp4", "standard"), ("nvfp4", "standard"), ("nvfp4", "4over6_mse"), ("nvfp4", "4over6_mae")])
@pytest.mark.parametrize("ends", [(3, 3, 11), (64, 64, 128), (128, 128, 256)])
def test_sm120_mixed_candidate_output_loss_and_gradients(fmt, rule, ends):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    device = torch.device("cuda")
    torch.manual_seed(733)
    weights = torch.randn(3, 128, 128, device=device)
    weights[1] *= 2
    weights[2] *= 0.25
    items = [quantize_microscaling(fmt, weight, nvfp4_scale_rule=rule) for weight in weights]
    payload = GroupedFP4Payload(
        torch.stack([p[0] for p in items]), torch.stack([p[1] for p in items]),
        torch.stack([p[2] for p in items]), items[0][3], rule,
    )
    x = torch.randn(ends[-1], 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    a = torch.randn(128, 4, device=device, requires_grad=True) / 128
    b = torch.randn(4, 128, device=device, requires_grad=True) / 16
    ar = a.detach().clone().requires_grad_()
    br = b.detach().clone().requires_grad_()
    offsets = torch.tensor(ends, device=device, dtype=torch.int32)
    try:
        candidate = grouped_fp8_fp4_native(x, payload, offsets).float() + x.float() @ a @ b
    except RuntimeError as exc:
        if "requires CUTLASS Operator API" in str(exc) or "no SM120 CUTLASS grouped operator" in str(exc) or "does not support this mixed" in str(exc) or "requires PyTorch FP8" in str(exc):
            if os.environ.get("MIRAI_REQUIRE_SM120_GROUPED_FP8_FP4") == "1":
                pytest.fail(f"required exact native candidate unavailable: {exc}")
            pytest.skip(f"no exact native candidate: {exc}")
        raise
    reference = grouped_fp8_fp4_reference(xr, payload, offsets).float() + xr.float() @ ar @ br
    cosine = F.cosine_similarity(candidate.flatten(), reference.flatten(), dim=0)
    assert cosine.item() >= 0.9999
    torch.testing.assert_close(candidate, reference, rtol=0.04, atol=0.4)
    loss = candidate.square().mean()
    reference_loss = reference.square().mean()
    torch.testing.assert_close(loss, reference_loss, rtol=0.02, atol=0.02)
    actual_grad = torch.autograd.grad(loss, (x, a, b))
    reference_grad = torch.autograd.grad(reference_loss, (xr, ar, br))
    for actual, expected in zip(actual_grad, reference_grad):
        torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.01)


def test_sm120_rejects_unaligned_packed_k_before_launch():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    device = torch.device("cuda")
    parts = [quantize_microscaling("mxfp4", torch.randn(7, 33, device=device)) for _ in range(3)]
    payload = GroupedFP4Payload(
        torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]),
        torch.stack([p[2] for p in parts]), parts[0][3],
    )
    with pytest.raises(RuntimeError, match="row-aligned K"):
        grouped_fp8_fp4_native(torch.randn(3, 33, device=device, dtype=torch.bfloat16), payload, torch.tensor([1, 1, 3], device=device))


@pytest.mark.skipif(os.environ.get("MIRAI_BENCH_SM120_GROUPED_FP8_FP4") != "1", reason="benchmark is opt-in")
def test_sm120_grouped_fp8_fp4_benchmark(record_property):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    device = torch.device("cuda")
    torch.manual_seed(741)
    parts = [quantize_microscaling("mxfp4", torch.randn(128, 128, device=device)) for _ in range(3)]
    payload = GroupedFP4Payload(
        torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]),
        torch.stack([p[2] for p in parts]), parts[0][3],
    )
    inputs = torch.randn(256, 128, device=device, dtype=torch.bfloat16)
    offsets = torch.tensor([128, 128, 256], device=device, dtype=torch.int32)
    for label, fn in (("native", grouped_fp8_fp4_native), ("reference", grouped_fp8_fp4_reference)):
        fn(inputs, payload, offsets)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(inputs, payload, offsets)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        record_property(f"{label}_median_ms", sorted(times)[len(times) // 2])
        record_property(f"{label}_peak_allocated_bytes", torch.cuda.max_memory_allocated(device))
