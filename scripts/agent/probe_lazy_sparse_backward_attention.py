"""Lease-protected synthetic dense/selected-query backward comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.lazy_sparse_backward_attention import LazySparseBackwardPolicy, select_backward_blocks
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--key-length", type=int)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--autocast", choices=("off", "float16", "bfloat16"), default="off")
    parser.add_argument("--backend", choices=("auto", "flex"), default="auto")
    parser.add_argument("--mask", choices=("none", "padding"), default="none")
    parser.add_argument("--energy", type=float, default=.9)
    parser.add_argument("--tail", type=float, default=.25)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        run_probe(args)


def run_probe(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires a CUDA device.")
    key_length = args.key_length if args.key_length is not None else args.length
    kv_heads = args.kv_heads if args.kv_heads is not None else args.heads
    if min(args.batch, args.length, key_length, args.heads, kv_heads,
           args.head_dim, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("Shape and iteration counts must be positive; warmup must be nonnegative.")
    if args.heads % kv_heads or (args.backend == "auto" and args.heads != kv_heads):
        raise ValueError("Query heads must divide into K/V heads; GQA requires flex.")
    if args.mask != "none" and args.backend != "auto":
        raise ValueError("Masks require the auto backend.")
    policy = LazySparseBackwardPolicy(energy_fraction=args.energy, tail_probability=args.tail,
                                      block_size=args.block_size, seed=args.seed).validate()
    if policy.energy_fraction == 1:
        raise ValueError("Use a sub-full energy fraction to profile selected-query replay.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = getattr(torch, args.dtype)
    values = tuple(torch.randn(args.batch, length, heads, args.head_dim, device=device, dtype=dtype)
                   for length, heads in ((args.length, args.heads), (key_length, kv_heads),
                                         (key_length, kv_heads)))
    upstream_dtype = dtype if args.autocast == "off" else getattr(torch, args.autocast)
    upstream = torch.randn(args.batch, args.length, args.heads, args.head_dim,
                           device=device, dtype=upstream_dtype)
    mask = None if args.mask == "none" else (torch.arange(key_length, device=device) % 3 != 0)
    selection = select_backward_blocks(upstream, policy)
    row_weights = selection.weights.repeat_interleave(policy.block_size, dim=-1)[..., :args.length]
    fraction = float((row_weights != 0).float().mean().item())

    def run_once(selected: bool, *, measure: bool):
        inputs = tuple(t.detach().requires_grad_() for t in values)
        if measure:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            begin, forward_done, backward_done = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            begin.record()
            wall_start = time.perf_counter()
        with torch.autocast("cuda", enabled=args.autocast != "off",
                            dtype=None if args.autocast == "off" else getattr(torch, args.autocast)):
            output = dispatch_attention(*inputs, attn_mask=mask, backend=args.backend, training=True,
                lazy_sparse_backward=policy if selected else None)
        if measure:
            forward_done.record()
            forward_done.synchronize()
            forward_wall_ms = (time.perf_counter() - wall_start) * 1000
            wall_start = time.perf_counter()
        gradients = torch.autograd.grad(output, inputs, upstream)
        if not measure:
            return output, gradients
        backward_done.record()
        backward_done.synchronize()
        result = {
            "forward_wall_ms": forward_wall_ms,
            "backward_wall_ms": (time.perf_counter() - wall_start) * 1000,
            "forward_cuda_ms": begin.elapsed_time(forward_done),
            "backward_cuda_ms": forward_done.elapsed_time(backward_done),
            "allocated_before_bytes": allocated_before,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated() - allocated_before,
        }
        return result

    def measure(selected: bool):
        for _ in range(args.warmup):
            run_once(selected, measure=False)
        with track_resource_peaks(sample_interval_seconds=.02) as tracker:
            samples = [run_once(selected, measure=True) for _ in range(args.iterations)]
        keys = ("forward_wall_ms", "backward_wall_ms", "forward_cuda_ms", "backward_cuda_ms",
                "peak_allocated_bytes", "incremental_peak_allocated_bytes")
        return {"medians": {key: statistics.median(sample[key] for sample in samples) for key in keys},
                "samples": samples, "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"]}

    dense = measure(False)
    selected = measure(True)
    dense_output, dense_gradients = run_once(False, measure=False)
    selected_output, selected_gradients = run_once(True, measure=False)
    errors = []
    for candidate, reference in zip(selected_gradients, dense_gradients):
        a, b = candidate.float().reshape(-1), reference.float().reshape(-1)
        errors.append({
            "relative_l2": float(((a - b).norm() / b.norm().clamp_min(1e-12)).item()),
            "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0).item()),
        })
    result = {
        "device": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "torch": torch.__version__,
        "shape": vars(args),
        "effective_key_length": key_length,
        "effective_kv_heads": kv_heads,
        "selected_query_fraction": fraction,
        "forward_bitwise_equal": bool(torch.equal(dense_output, selected_output)),
        "gradient_error_dq_dk_dv": errors,
        "dense": dense,
        "selected_query": selected,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
