"""Synthetic streaming MoE and DiT step for the training stack tuner."""

from functools import lru_cache
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from mirai.core.models.block_sparse_video_attention import (
    SparseVideoAttentionTrainPolicy, sparse_video_attention_train,
)
from mirai.core.models.compressed_weights.quantization.sm120_fp8_dx import (
    probe_sm120_scaled_mm_backward_support, sm120_fp8_dx_from_dense_weight,
)
from mirai.core.models.fused_dit_triton import fused_swiglu
from mirai.core.training.optim.zenflow_offload import ZenFlowOffload
from mirai.core.training.runtime.expert_major_accum import WINDOW_LIMIT


def supports_native_backward(device, precision):
    return device.type == "cuda" and probe_sm120_scaled_mm_backward_support(precision).available


def measure(device, shape, options):
    width, experts, rank, tokens, count = shape
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    rng = torch.Generator().manual_seed(971)

    def host(*dims):
        return (torch.randn(dims, generator=rng) / width**0.5).to(dtype).contiguous()

    weights = host(experts, width, width)
    basis = host(rank, width)
    shared = "adapter.moe_adapter_basis_mode" in options
    left = basis if shared else basis.repeat(experts, 1, 1)
    right = host(experts, width, rank)
    x = host(count, tokens, width).to(device)
    active = max(1, experts // 2)
    routes = torch.arange(tokens) % active
    step_width = min(count, WINDOW_LIMIT) if options.get("training.expert_major_grad_accum") else 1
    packed = options.get("memory.moe_tile_skip_null_experts")
    elide = options.get("memory.moe_permutation_elision")
    precision = options.get("memory.frozen_weight_backward_precision")
    native = bool(precision and supports_native_backward(device, precision))
    policy = SparseVideoAttentionTrainPolicy(
        mode=options.get("training.sparse_video_attention_train_mode", "none"), block_size=64
    )
    transferred = 0

    def stage(t):
        nonlocal transferred
        transferred += t.nbytes
        return t.to(device, copy=True, non_blocking=cuda)

    class Streamed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z, index):
            ctx.index = index
            return z @ stage(weights[index]).T

        @staticmethod
        def backward(ctx, dy):
            w = stage(weights[ctx.index])
            if precision:
                return sm120_fp8_dx_from_dense_weight(dy, w, native=native).to(dtype), None
            return dy @ w, None

    a, b = stage(left).requires_grad_(), stage(right).requires_grad_()
    delayed = options.get("optimizer.zenflow_async_offload")
    if delayed:
        opt = ZenFlowOffload([a, b], named_params=[("experts.lora_a", a), ("experts.lora_b", b)],
                             fraction=0.2, interval=2, lr=1e-4, weight_decay=0)
    else:
        opt = torch.optim.AdamW([a, b], lr=1e-4, weight_decay=0)

    def step():
        nonlocal transferred
        transferred = 0
        inputs = x.detach().requires_grad_()
        # Replay the same host adapter snapshot for every timed gradient.
        # Keep moments, priority history and delayed updates across replays.
        with torch.no_grad():
            a.copy_(left, non_blocking=cuda)
            b.copy_(right, non_blocking=cuda)
            transferred += left.nbytes + right.nbytes
        opt.zero_grad(set_to_none=True)
        for chunk in inputs.split(step_width):
            q = chunk.reshape(*chunk.shape[:2], -1, 32)
            y = sparse_video_attention_train(q, q, q, policy=policy, grid_thw=(1, 1, tokens), use_triton=cuda).reshape(-1, width)
            y = y + chunk.flatten(0, 1)
            z = fused_swiglu(y, y, use_triton=cuda) if options.get("training.fused_dit_block") else F.silu(y) * y
            h = z @ a.T if shared else None
            ids = routes.repeat(len(chunk))
            order = None if elide else stage(ids.argsort(stable=True))
            if order is not None:
                z = z[order]
                if shared:
                    h = h[order]
            outputs = []
            offset = 0
            for index in range(active if packed else experts):
                if index >= active:
                    stage(weights[index])
                    continue
                rows = (ids == index).nonzero().flatten()
                sel = stage(rows) if elide else slice(offset, offset + len(rows))
                offset += len(rows)
                group = z[sel]
                hidden = h[sel] if shared else group @ a[index].T
                outputs.append(Streamed.apply(group, index) + hidden @ b[index].T)
            out = torch.cat(outputs)
            if order is not None:
                out = out[stage(ids.argsort(stable=True).argsort())]
            out.float().square().sum().div_(inputs.numel()).backward()
        grad = torch.cat([inputs.grad.flatten(), (a.grad if shared else a.grad.sum(0)).flatten(), b.grad.flatten()])
        opt.step()
        if delayed:
            opt.flush()
            transferred += opt.published_bytes
            opt.published_bytes = 0
        return grad

    try:
        # Compare gradients at identical initial conditions, then time full
        # update intervals with persistent optimizer state and a warm worker.
        reference = step().float().cpu()
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        samples, traffic = [], []
        for _ in range(6):
            start = perf_counter()
            step()
            if cuda:
                torch.cuda.synchronize(device)
            samples.append((perf_counter() - start) * 1000)
            traffic.append(transferred)
        peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        return median(samples), peak / 2**20, sum(traffic) / len(traffic) / 2**20, reference
    finally:
        if delayed:
            opt.close()


# Reuse identical CPU calibration samples within a single tuning process.
@lru_cache(maxsize=24)
def cpu_sample(shape, options):
    return measure(torch.device("cpu"), shape, dict(options))
