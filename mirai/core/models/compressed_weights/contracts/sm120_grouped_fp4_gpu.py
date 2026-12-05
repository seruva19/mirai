"""Remote SM120 probes for the actual mixed-operand grouped operator."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
    GroupedFP4Payload, grouped_fp8_fp4_native, grouped_fp8_fp4_reference,
    grouped_mxfp8_mxfp4_flashinfer_sm120, grouped_nvfp4_flashinfer_sm120, grouped_nvfp4_reference,
)
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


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
        if (
            "requires CUTLASS Operator API" in str(exc)
            or "no SM120 CUTLASS grouped operator" in str(exc)
            or "does not support this mixed" in str(exc)
            or "requires PyTorch FP8" in str(exc)
            or "requires Triton Gluon" in str(exc)
        ):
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


@pytest.mark.skipif(
    os.environ.get("MIRAI_REQUIRE_SM120_MIXED_Q16") != "1",
    reason="set MIRAI_REQUIRE_SM120_MIXED_Q16=1 for the required native Q16 ISA contract",
)
def test_sm120_mixed_q16_candidate_required_output_loss_dx_and_lora_gradients():
    root = Path(__file__).resolve().parents[5]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0.0):
        _sm120_mixed_q16_required_contract()


def _sm120_mixed_q16_required_contract():
    if not torch.cuda.is_available():
        pytest.fail("MIRAI_REQUIRE_SM120_MIXED_Q16=1 requires an available CUDA device")
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.fail("MIRAI_REQUIRE_SM120_MIXED_Q16=1 requires exact CUDA SM120")
    torch.manual_seed(1733)
    device = torch.device("cuda")
    experts, n, k, rank = 3, 13, 128, 4
    base = torch.randn(n, k, device=device)
    base[:, 16:32] *= 4
    base[:, 48:64] *= 0.25
    base[:, 80:96] *= 2
    weights = torch.stack((base * 0.25, base, base * 3))
    parts = [quantize_microscaling("nvfp4", weight) for weight in weights]
    payload = GroupedFP4Payload(
        torch.stack([part[0] for part in parts]),
        torch.stack([part[1] for part in parts]),
        torch.stack([part[2] for part in parts]),
        parts[0][3],
    )
    local_scales = payload.scales.reshape(experts, n, k // 16)
    assert payload.global_scales[0] != payload.global_scales[2]
    assert torch.any(local_scales[0, :, 0] != local_scales[0, :, 1])

    ends = (3, 3, 11)  # Expert 1 is empty; both active expert groups are ragged.
    offsets = torch.tensor(ends, device=device, dtype=torch.int32)
    x = torch.randn(ends[-1], k, device=device, dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    lora_a = (torch.randn(experts, k, rank, device=device) / 128).requires_grad_()
    lora_b = (torch.randn(experts, rank, n, device=device) / 16).requires_grad_()
    lora_ar = lora_a.detach().clone().requires_grad_()
    lora_br = lora_b.detach().clone().requires_grad_()
    starts = (0, *ends[:-1])

    actual_base = grouped_fp8_fp4_native(x, payload, offsets)
    reference_base = grouped_fp8_fp4_reference(xr, payload, offsets)
    actual_lora = torch.cat([
        x[start:stop].float() @ lora_a[expert] @ lora_b[expert]
        for expert, (start, stop) in enumerate(zip(starts, ends, strict=True))
        if stop > start
    ])
    reference_lora = torch.cat([
        xr[start:stop].float() @ lora_ar[expert] @ lora_br[expert]
        for expert, (start, stop) in enumerate(zip(starts, ends, strict=True))
        if stop > start
    ])
    actual = actual_base.float() + actual_lora
    reference = reference_base.float() + reference_lora
    torch.testing.assert_close(actual, reference, rtol=0.04, atol=0.4)

    loss, reference_loss = actual.square().mean(), reference.square().mean()
    torch.testing.assert_close(loss, reference_loss, rtol=0.02, atol=0.02)
    actual_gradients = torch.autograd.grad(loss, (x, lora_a, lora_b))
    reference_gradients = torch.autograd.grad(reference_loss, (xr, lora_ar, lora_br))
    for actual_gradient, reference_gradient in zip(actual_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, reference_gradient, rtol=0.06, atol=0.01)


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


@pytest.mark.parametrize("ends,n,k", [((3, 3, 131, 134), 7, 128), ((4, 12, 16, 148), 129, 256)])
def test_sm120_flashinfer_mxfp8_mxfp4_output_loss_and_gradients(ends, n, k):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    try:
        import flashinfer
        from flashinfer.gemm import group_gemm_mxfp8_mxfp4_nt_groupwise  # noqa: F401
        fi_base = str(flashinfer.__version__).split("+", 1)[0]
        compatible = fi_base == "0.7.6" or fi_base.startswith("0.7.6.post")
    except (ImportError, OSError):
        compatible = False
    if not compatible:
        if os.environ.get("MIRAI_REQUIRE_SM120_FLASHINFER_MXFP8_MXFP4") == "1":
            pytest.fail("FlashInfer 0.7.6 grouped MXFP8/MXFP4 is required")
        pytest.skip("FlashInfer 0.7.6 grouped MXFP8/MXFP4 unavailable")
    device = torch.device("cuda")
    torch.manual_seed(762)
    parts = [quantize_microscaling("mxfp4", torch.randn(n, k, device=device) * factor)
             for factor in (0.25, 1.0, 3.0, 8.0)]
    payload = GroupedFP4Payload(
        torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]),
        torch.stack([p[2] for p in parts]), parts[0][3],
    )
    x = torch.randn(ends[-1], k, device=device, dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    a = (torch.randn(k, 4, device=device) / k).requires_grad_()
    b = (torch.randn(4, n, device=device) / 16).requires_grad_()
    ar, br = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    boundaries = torch.tensor(ends, device=device, dtype=torch.int32)
    candidate = grouped_mxfp8_mxfp4_flashinfer_sm120(x, payload, boundaries).float() + x.float() @ a @ b
    reference = grouped_fp8_fp4_reference(xr, payload, boundaries).float() + xr.float() @ ar @ br
    assert F.cosine_similarity(candidate.flatten(), reference.flatten(), dim=0).item() >= 0.9999
    torch.testing.assert_close(candidate, reference, rtol=0.04, atol=0.4)
    loss, reference_loss = candidate.square().mean(), reference.square().mean()
    torch.testing.assert_close(loss, reference_loss, rtol=0.02, atol=0.02)
    gradients = torch.autograd.grad(loss, (x, a, b))
    reference_gradients = torch.autograd.grad(reference_loss, (xr, ar, br))
    for actual, expected in zip(gradients, reference_gradients):
        torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.01)

    empty = torch.empty(0, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    empty_output = grouped_mxfp8_mxfp4_flashinfer_sm120(
        empty, payload, torch.zeros(4, device=device, dtype=torch.int32),
    )
    assert empty_output.shape == (0, n)
    empty_output.sum().backward()
    assert empty.grad.shape == empty.shape


def test_sm120_flashinfer_rejects_nvfp4_and_unaligned_k():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    device = torch.device("cuda")
    for fmt, k, message in (("nvfp4", 128, "requires MXFP4"), ("mxfp4", 32, "K divisible by 128")):
        part = quantize_microscaling(fmt, torch.randn(7, k, device=device))
        payload = GroupedFP4Payload(part[0].unsqueeze(0), part[1].unsqueeze(0), part[2].unsqueeze(0), part[3])
        with pytest.raises(RuntimeError, match=message):
            grouped_mxfp8_mxfp4_flashinfer_sm120(
                torch.randn(1, k, device=device, dtype=torch.bfloat16), payload,
                torch.tensor([1], device=device, dtype=torch.int32),
            )


@pytest.mark.parametrize("quant_format", ["mxfp4", pytest.param("nvfp4", id="flashinfer_nvfp4")])
def test_sm120_flashinfer_direct_routed_mlp_and_adapter_gradients(quant_format, monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    nvfp4 = quant_format == "nvfp4"
    backend = "sm120_flashinfer_nvfp4" if nvfp4 else "sm120_flashinfer_mxfp8_mxfp4"
    symbol = "group_gemm_nvfp4_nt_groupwise" if nvfp4 else "group_gemm_mxfp8_mxfp4_nt_groupwise"
    require_flag = "MIRAI_REQUIRE_SM120_FLASHINFER_NVFP4" if nvfp4 else "MIRAI_REQUIRE_SM120_FLASHINFER_MXFP8_MXFP4"
    try:
        import flashinfer
        from flashinfer import gemm
        fi_base = str(flashinfer.__version__).split("+", 1)[0]
        compatible = (
            (fi_base == "0.7.6" or fi_base.startswith("0.7.6.post"))
            and callable(getattr(gemm, symbol, None))
        )
    except (ImportError, OSError):
        compatible = False
    if not compatible:
        if os.environ.get(require_flag) == "1":
            pytest.fail(f"FlashInfer 0.7.6 {symbol} is required")
        pytest.skip(f"FlashInfer 0.7.6 {symbol} unavailable")
    from mirai.core.models.compressed_weights import CompressedGroupedExperts
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy

    torch.manual_seed(763)
    device = torch.device("cuda")
    host = CompressedGroupedExperts.from_empty(
        num_experts=4, quant_format=quant_format, expert_weight_access="active_dequant",
    )
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(4, 128, 128, device=device) / 32)
    if nvfp4:
        host.to(device)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2).to(device)
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.01)
    x = torch.randn(5, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(5, 1, device=device, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    routes = torch.tensor([[0], [2], [0], [3], [3]], device=device)
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward=backend)):
        actual = host.run_direct_routed(x, scores, routes)
    if nvfp4:
        from mirai.core.models.compressed_weights.quantization import sm120_grouped_fp4

        monkeypatch.setattr(sm120_grouped_fp4, "grouped_nvfp4_flashinfer_sm120", grouped_nvfp4_reference)
    reference_backend = backend if nvfp4 else "grouped_fp8_fp4_ref"
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward=reference_backend)):
        reference = host.run_direct_routed(xr, sr, routes)
    torch.testing.assert_close(actual, reference, rtol=0.08, atol=0.03)
    loss, reference_loss = actual.float().square().mean(), reference.float().square().mean()
    torch.testing.assert_close(loss, reference_loss, rtol=0.05, atol=0.001)
    params = tuple(adapter.parameters())
    gradients = torch.autograd.grad(loss, (x, scores, *params))
    reference_gradients = torch.autograd.grad(reference_loss, (xr, sr, *params))
    for actual_grad, expected_grad in zip(gradients, reference_gradients):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.1, atol=0.01)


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


@pytest.mark.parametrize("ends", [(3, 3, 137), (127, 132, 140)])
def test_sm120_flashinfer_nvfp4_output_loss_and_gradients(ends):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("exact SM120 required")
    torch.manual_seed(515)
    device = torch.device("cuda")
    weights = torch.randn(3, 33, 128, device=device) * torch.tensor([1, 3, 0.25], device=device)[:, None, None]
    items = [quantize_microscaling("nvfp4", w) for w in weights]
    payload = GroupedFP4Payload(*(torch.stack([item[i] for item in items]) for i in range(3)), items[0][3])
    x = torch.randn(ends[-1], 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    a = (torch.randn(128, 4, device=device) / 128).requires_grad_()
    b = (torch.randn(4, 33, device=device) / 16).requires_grad_()
    xr, ar, br = (t.detach().clone().requires_grad_() for t in (x, a, b))
    offsets = torch.tensor(ends, device=device, dtype=torch.int32)
    try:
        actual = grouped_nvfp4_flashinfer_sm120(x, payload, offsets).float() + x.float() @ a @ b
    except RuntimeError as exc:
        if "FlashInfer 0.7.6 grouped NVFP4 is required" not in str(exc):
            raise
        if os.environ.get("MIRAI_REQUIRE_SM120_FLASHINFER_NVFP4") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))
    expected = grouped_nvfp4_reference(xr, payload, offsets).float() + xr.float() @ ar @ br
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.4)
    loss, reference_loss = actual.square().mean(), expected.square().mean()
    torch.testing.assert_close(loss, reference_loss, rtol=0.02, atol=0.02)
    for actual_grad, expected_grad in zip(torch.autograd.grad(loss, (x, a, b)),
                                          torch.autograd.grad(reference_loss, (xr, ar, br)), strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.06, atol=0.01)
