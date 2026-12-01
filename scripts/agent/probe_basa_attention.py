"""Synthetic GPU A/B latency and residency probe for shifted-window attention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.basa_attention import BasaLayout, BasaPolicy, BasaSample, basa_attention
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=int, nargs=3, default=(2, 32, 32))
    parser.add_argument("--window", type=int, nargs=3, default=(0, 8, 8))
    parser.add_argument("--text", type=int, default=128)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        run_probe(args)


def run_probe(args) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires a CUDA device.")
    if min(*args.shape, args.text, args.heads, args.head_dim, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("Shape, text, heads, head dimension and iterations must be positive.")
    torch.manual_seed(19)
    device = torch.device("cuda")
    video_count = args.shape[0] * args.shape[1] * args.shape[2]
    count = video_count + args.text
    q, k, v = [torch.randn(count, args.heads, args.head_dim, device=device, dtype=torch.bfloat16)
               for _ in range(3)]
    video = torch.arange(video_count, device=device)
    text = torch.arange(video_count, count, device=device)
    policy = BasaPolicy(mode="basa", window=tuple(args.window))

    def sparse():
        layout = BasaLayout((BasaSample(video, text, text, tuple(args.shape)),), count)
        return basa_attention(q, k, v, layout=layout, policy=policy, layer=1, backend=args.backend)

    def dense():
        return dispatch_attention(q[None], k[None], v[None], backend=args.backend)

    def measure(operation):
        for _ in range(args.warmup):
            operation()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        elapsed = []
        with track_resource_peaks(sample_interval_seconds=0.02) as tracker:
            for _ in range(args.iterations):
                start = time.perf_counter()
                operation()
                torch.cuda.synchronize()
                elapsed.append((time.perf_counter() - start) * 1000)
        return {"median_ms": statistics.median(elapsed), "samples_ms": elapsed,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "incremental_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() - baseline,
                "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"]}

    with torch.inference_mode():
        result = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__,
                  "shape": args.shape, "text": args.text, "window": args.window,
                  "heads": args.heads, "head_dim": args.head_dim, "backend": args.backend,
                  "warmup": args.warmup, "iterations": args.iterations,
                  "dense": measure(dense), "basa": measure(sparse)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
