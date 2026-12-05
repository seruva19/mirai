"""Explicitly enabled single-GPU probes; run on a dedicated CUDA GPU."""

from __future__ import annotations

import copy
import os

import pytest

torch = pytest.importorskip("torch")

from mirai.core.training.optim.flash_adamw import (  # noqa: E402
    FlashAdamWReference,
    build_fused_flash_adamw,
)
from mirai.core.training.optim.philox_adamw import PhiloxAdamW  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_RUN_OPTIMIZER_GPU") != "1",
    reason="requires an explicitly enabled CUDA GPU run",
)


def test_grouped_cuda_matches_individual_launches_with_skip_and_scale() -> None:
    assert torch.cuda.is_available()
    sizes = [1, 17, 1031, 7]
    names = [f"model.weight_{index}" for index in range(len(sizes))]
    grouped = [
        torch.nn.Parameter(torch.ones(n, device="cuda", dtype=torch.bfloat16)) for n in sizes
    ]
    singles = [torch.nn.Parameter(p.detach().clone()) for p in grouped]
    batched = PhiloxAdamW(grouped, named_params=list(zip(names, grouped)), lr=1e-3)
    separate = [
        PhiloxAdamW([p], named_params=[(name, p)], lr=1e-3) for name, p in zip(names, singles)
    ]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for iteration in range(5):
            for p, q in zip(grouped, singles):
                p.grad = torch.full_like(p, 0.125)
                q.grad = torch.full_like(q, 0.125)
            scale = torch.tensor(0.5, device="cuda")
            skip = torch.tensor(iteration == 2, device="cuda")
            batched.defer_grad_scale(scale)
            batched.skip_next_step_if(skip)
            before_versions = [p._version for p in grouped]
            batched.step()
            if iteration == 2:
                assert all(p._version > version for p, version in zip(grouped, before_versions))
            for optimizer in separate:
                optimizer.defer_grad_scale(scale)
                optimizer.skip_next_step_if(skip)
                optimizer.step()
            batched.zero_grad()
            for optimizer in separate:
                optimizer.zero_grad()
    stream.synchronize()
    for p, q, optimizer in zip(grouped, singles, separate):
        assert torch.equal(p, q)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(batched.state[p][key], optimizer.state[q][key])
        assert batched.state[p]["step"].item() == 4


def test_grouped_cuda_reference_checkpoint_and_100_steps() -> None:
    assert torch.cuda.is_available()
    count = 4096
    gpu = torch.nn.Parameter(torch.ones(count, device="cuda", dtype=torch.bfloat16))
    cpu = torch.nn.Parameter(torch.ones(count, dtype=torch.bfloat16))
    fp32 = torch.nn.Parameter(torch.ones(count, device="cuda"))
    fused = PhiloxAdamW([gpu], named_params=[("model.weight", gpu)], lr=1e-3)
    eager = PhiloxAdamW([cpu], named_params=[("model.weight", cpu)], lr=1e-3)
    reference = torch.optim.AdamW([fp32], lr=1e-3, weight_decay=0.0)
    for step in range(100):
        gpu.grad = torch.full_like(gpu, 0.125)
        cpu.grad = torch.full_like(cpu, 0.125)
        fp32.grad = torch.full_like(fp32, 0.125)
        fused.step()
        eager.step()
        reference.step()
        if step == 49:
            payload = copy.deepcopy(fused.state_dict())
            saved_weights = gpu.detach().clone()
    restored_weight = torch.nn.Parameter(saved_weights)
    restored = PhiloxAdamW(
        [restored_weight], named_params=[("model.weight", restored_weight)], lr=1e-3
    )
    restored.load_state_dict(payload)
    for _ in range(50):
        restored_weight.grad = torch.full_like(restored_weight, 0.125)
        restored.step()
    assert torch.equal(gpu, restored_weight)
    torch.testing.assert_close(gpu.float().mean().cpu(), cpu.float().mean(), atol=0.003, rtol=0)
    assert abs(float(gpu.float().mean() - fp32.detach().mean())) < 0.01
    variance = fused.state[gpu]["exp_avg_sq"].float().mean()
    expected = reference.state[fp32]["exp_avg_sq"].mean()
    assert abs(float(variance / expected) - 1.0) < 0.03


def test_grouped_cuda_crosses_256_tensor_boundary() -> None:
    assert torch.cuda.is_available()
    params = [
        torch.nn.Parameter(torch.ones(17, device="cuda", dtype=torch.bfloat16)) for _ in range(257)
    ]
    named = [(f"model.weight_{index}", param) for index, param in enumerate(params)]
    optimizer = PhiloxAdamW(params, named_params=named, lr=1e-3)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    for index in (0, 255, 256):
        reference_param = torch.nn.Parameter(torch.ones(17, device="cuda", dtype=torch.bfloat16))
        reference_param.grad = torch.ones_like(reference_param)
        reference = PhiloxAdamW(
            [reference_param], named_params=[(named[index][0], reference_param)], lr=1e-3
        )
        reference.step()
        assert torch.equal(params[index], reference_param)
        assert optimizer.state[params[index]]["step"].item() == 1


def test_flashoptim_compressed_checkpoint_interchange_and_step() -> None:
    assert torch.cuda.is_available()
    first = torch.nn.Parameter(torch.ones(4096, device="cuda", dtype=torch.bfloat16))
    fused = build_fused_flash_adamw([first], lr=1e-3, weight_decay=0.01)
    first.grad = torch.full_like(first, 0.125)
    version = first._version
    fused.step()
    assert first._version > version
    saved = copy.deepcopy(fused.state_dict())
    cpu_param = torch.nn.Parameter(first.detach().cpu().clone())
    eager = FlashAdamWReference([cpu_param], lr=1e-3, weight_decay=0.01)
    eager.load_state_dict(saved)
    resumed_gpu = torch.nn.Parameter(first.detach().clone())
    restored = build_fused_flash_adamw([resumed_gpu], lr=1e-3, weight_decay=0.01)
    restored.load_state_dict(copy.deepcopy(eager.state_dict()))
    for key in saved["state"][0]:
        assert torch.equal(saved["state"][0][key].cpu(), eager.state_dict()["state"][0][key].cpu())
    first.grad = torch.full_like(first, 0.125)
    resumed_gpu.grad = torch.full_like(resumed_gpu, 0.125)
    cpu_param.grad = torch.full_like(cpu_param, 0.125)
    fused.step()
    restored.step()
    eager.step()
    assert torch.equal(first, resumed_gpu)
    torch.testing.assert_close(
        first.detach().cpu().float(), cpu_param.detach().float(), atol=0.008, rtol=0.01
    )
