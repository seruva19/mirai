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
    probe_sm120_scaled_mm_backward_support, sm120_fp8_dx_from_dense_weight, sm120_nvfp4_dx_scaled_mm,
)
from mirai.core.models.fused_dit_triton import fused_swiglu
from mirai.core.training.optim.zenflow_offload import ZenFlowOffload
from mirai.core.training.runtime.expert_major_accum import WINDOW_LIMIT


def supports_native_backward(device, precision):
    return device.type == "cuda" and probe_sm120_scaled_mm_backward_support(precision, device=device).available


class _Streamed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, index, stage_weight, kernel, prefetched):
        ctx.index = index
        ctx.stage_weight = stage_weight
        ctx.kernel = kernel
        w = prefetched.pop(index, None)
        if w is None:
            w = stage_weight(index)
        return (z.to(w.dtype) @ w.T).to(z.dtype)

    @staticmethod
    def backward(ctx, dy):
        w = ctx.stage_weight(ctx.index, backward=True)
        if ctx.kernel:
            dx = ctx.kernel(dy, w, native=dy.is_cuda)
        else:
            dx = dy.to(w.dtype) @ w
        return dx.to(dy.dtype), None, None, None, None


def adapter_slots(width, experts, rank):
    """Reuse adapter pairs across logical experts to bound optimizer scratch."""
    return min(experts, max(1, (1 << 22) // (width * rank)))


def weight_bank_bytes(shape, device):
    width, experts, *_ = shape
    slabs = min(experts, max(1, (64 << 20) // (4 * width * width)))
    size = 2 if device.type == "cuda" or experts * width * width > 2**24 else 4
    return slabs * width * width * size


def measure(device, shape, options):
    width, experts, rank, tokens, count = shape
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda or experts * width * width > 2**24 else torch.float32
    rng = torch.Generator().manual_seed(971)

    def host(*dims):
        return torch.randn(dims, generator=rng, dtype=dtype).div_(width**0.5)

    # Reuse seeded slabs while staging every logical expert at full transfer size.
    bank = weight_bank_bytes(shape, device)
    slabs = bank // (dtype.itemsize * width**2)
    slots = adapter_slots(width, experts, rank)
    adapter = slots * width * rank
    inputs = tokens * count * width
    # CPU source tensors, routing indices and the captured FP32 gradient.
    host_bytes = bank + (bank if options.get("memory.dual_orientation_packed_backward") else 0)
    host_bytes += (2 * adapter + width * rank + inputs) * dtype.itemsize
    host_bytes += 4 * (inputs + adapter + width * rank) + 128 * tokens * count
    if options.get("optimizer.zenflow_async_offload"):
        host_bytes += 96 * adapter
    step_width = min(count, WINDOW_LIMIT) if options.get("training.expert_major_grad_accum") else 1
    if not cuda:
        host_bytes += 4 * width**2 + 96 * adapter + 64 * inputs + 32 * experts**2
        host_bytes += 16 * tokens**2 * (width // 32) * step_width
    if width**2 * dtype.itemsize > 64 << 20 or host_bytes >= 768 << 20:
        raise ValueError("Synthetic workload exceeds the host memory budget")
    weights = host(slabs, width, width)
    dual = None
    if options.get("memory.dual_orientation_packed_backward"):
        from mirai.core.models.compressed_weights.execution.dual_orientation import DualOrientationCache

        dual = DualOrientationCache(enabled=True, available_ram_bytes=64 << 20,
                                    dual_orientation_host_budget_gib=options.get("memory.dual_orientation_host_budget_gib", 0))
        budget = options.get("memory.dual_orientation_host_budget_gib")
        if budget and budget * 2**30 < weights.nbytes:
            raise ValueError("Host budget cannot fit a transposed slab")
    basis = host(rank, width)
    shared = "adapter.moe_adapter_basis_mode" in options
    left = basis if shared else basis.repeat(slots, 1, 1)
    right = host(slots, width, rank)
    x = host(count, tokens, width).to(device)
    active = max(1, experts // 2)
    routes = torch.arange(tokens) % active
    packed = options.get("memory.moe_tile_skip_null_experts")
    elide = options.get("memory.moe_permutation_elision")
    precision = options.get("memory.frozen_weight_backward_precision")
    kernel = {
        "fp8_scaled_mm": sm120_fp8_dx_from_dense_weight,
        "nvfp4_scaled_mm": sm120_nvfp4_dx_scaled_mm,
    }[precision] if precision else None
    if cuda and precision and not supports_native_backward(device, precision):
        raise RuntimeError(f"{precision} is unavailable on {device}")
    policy = SparseVideoAttentionTrainPolicy(
        mode=options.get("training.sparse_video_attention_train_mode", "none"), block_size=64
    )
    transferred = 0

    def stage(t):
        nonlocal transferred
        transferred += t.nbytes
        return t.to(device, copy=True, non_blocking=cuda)

    # CPU copies share a scratch buffer. Neither projection retains the slab.
    scratch = None if cuda else torch.empty_like(weights[0], dtype=torch.float32)

    def stage_weight(index, *, backward=False):
        nonlocal transferred
        slab = weights[index % slabs]
        if backward and dual is not None:
            view = dual.backward_view(slab, slot=index % slabs, epoch=0)
            if cuda:
                return stage(view).mT
            transferred += view.nbytes
            return scratch.copy_(view).mT
        if cuda:
            return stage(slab)
        transferred += slab.nbytes
        return scratch.copy_(slab)

    a, b = stage(left).requires_grad_(), stage(right).requires_grad_()
    delayed = options.get("optimizer.zenflow_async_offload")
    kind = options.get("optimizer.type")
    if kind in ("muon_8bit", "muon_q4"):
        from mirai.core.training.optim.muon_lowbit import Muon8Bit, MuonQ4

        opt = (Muon8Bit if kind == "muon_8bit" else MuonQ4)([a, b], lr=1e-4)
    elif delayed:
        opt = ZenFlowOffload([a, b], named_params=[("experts.lora_a", a), ("experts.lora_b", b)],
                             fraction=0.2, interval=2, lr=1e-4, weight_decay=0)
    else:
        opt = torch.optim.AdamW([a, b], lr=1e-4, weight_decay=0)

    ratio = options.get("training.spatiotemporal_token_merge_ratio", 0.)
    if ratio:
        from mirai.core.models.spatiotemporal_token_merge import (
            TokenMergeFamilySpec, merge_spatiotemporal_tokens, unmerge_spatiotemporal_tokens,
        )

        positions = torch.arange(tokens)
        zeros = torch.zeros_like(positions)
        spec = TokenMergeFamilySpec(torch.ones(tokens, dtype=torch.bool), zeros,
                                    torch.stack((zeros, zeros, positions), dim=1))
    predictor = None
    if options.get("memory.expert_prefetch_predictor_mode") == "grouter":
        from mirai.core.moe.routing.grouter_prefetch import GRouterPrefetchPredictor

        predictor = GRouterPrefetchPredictor(num_heads=1, num_experts=experts, top_k=1)
    tape = None
    if options.get("memory.tape_sac_layer_profile_path"):
        from dataclasses import replace
        from mirai.core.training.residency.tape_sac import TapeSACController

        tape = TapeSACController(int(options["memory.tape_sac_budget_gib"] * 2**30),
                                 reload_cost_ms_per_gb=options["memory.tape_sac_reload_cost_ms_per_gb"],
                                 layer_profile_path=options["memory.tape_sac_layer_profile_path"],
                                 architecture=options["model.type"])
        # The synthetic feed-forward gate represents one layer of the supplied trace.
        class Gate(torch.nn.Module):
            def forward(self, value):
                if options.get("training.fused_dit_block"):
                    return fused_swiglu(value, value, use_triton=cuda)
                return F.silu(value) * value

        gate = torch.nn.Sequential(Gate())
        tape.layers = (replace(tape.layers[0], module_prefix="0"),)

    def step(*, capture=False):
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
            chunk_routes = routes
            if ratio:
                merged, context = merge_spatiotemporal_tokens(
                    y[:tokens], spec, mode="static_patches", ratio=ratio
                )
                y = torch.cat([merged, *(context.merge(row) for row in y.split(tokens)[1:])])
                chunk_routes = routes[context.kept.cpu()]
            if tape is not None:
                with tape.context(y, gate) as record:
                    z = gate(y)
                    record.set_output(z)
            else:
                z = fused_swiglu(y, y, use_triton=cuda) if options.get("training.fused_dit_block") else F.silu(y) * y
            h = z @ a.T if shared else None
            ids = chunk_routes.repeat(len(chunk))
            prefetched = {}
            if predictor is not None:
                truth = ids.to(device).view(-1, 1, 1)
                scores = F.one_hot((truth.squeeze(-1) + 1) % experts, experts).float()
                forecast = predictor.predict(0, scores)
                first = int(forecast[0, 0, 0])
                # Keep one predicted slab live. CPU staging reuses a single scratch buffer.
                prefetched[first] = stage(weights[first % slabs]).to(a.dtype if cuda else torch.float32)
                predictor.observe(1, truth, held_out=capture)
            order = None if elide else stage(ids.argsort(stable=True))
            if order is not None:
                z = z[order]
                if shared:
                    h = h[order]
            # Unbind once so backward assembles one gradient per adapter bank.
            left_rows = None if shared else a.unbind()
            right_rows = b.unbind()
            outputs = []
            grouped_rows = []
            offset = 0
            for index in range(active if packed else experts):
                if index >= active:
                    stage_weight(index)
                    continue
                rows = (ids == index).nonzero().flatten()
                if not len(rows):
                    continue
                if elide and ratio:
                    grouped_rows.append(rows)
                sel = stage(rows) if elide else slice(offset, offset + len(rows))
                offset += len(rows)
                group = z[sel]
                hidden = h[sel] if shared else group @ left_rows[index % slots].T
                outputs.append(_Streamed.apply(group, index, stage_weight, kernel, prefetched) + hidden @ right_rows[index % slots].T)
            out = torch.cat(outputs)
            if order is not None:
                out = out[stage(ids.argsort(stable=True).argsort())]
            if ratio:
                if elide:
                    out = out[stage(torch.cat(grouped_rows).argsort())]
                out = torch.cat([unmerge_spatiotemporal_tokens(row, context, out=row.new_empty(tokens, width))
                                 for row in out.split(len(chunk_routes))])
            out.float().square().sum().div_(inputs.numel()).backward()
        grad = None
        if capture:
            grad = torch.cat([inputs.grad.flatten(), (a.grad if shared else a.grad.sum(0)).flatten(),
                              b.grad.flatten()])
        opt.step()
        if delayed:
            opt.flush()
            transferred += opt.published_bytes
            opt.published_bytes = 0
        return grad

    try:
        # Compare gradients at identical initial conditions, then time full
        # update intervals with persistent optimizer state and a warm worker.
        reference = step(capture=True).float().cpu()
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
def cpu_sample(shape, options):
    width, experts, rank, tokens, count = shape
    if ("memory.tape_sac_layer_profile_path" in dict(options)
            or width * (experts * rank + tokens * count + rank) > 2**18):
        return measure(torch.device("cpu"), shape, dict(options))
    return _small_cpu_sample(shape, options)


@lru_cache(maxsize=24)
def _small_cpu_sample(shape, options):
    return measure(torch.device("cpu"), shape, dict(options))
