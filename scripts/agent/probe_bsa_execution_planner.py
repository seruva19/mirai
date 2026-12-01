"""Synthetic, lease-gated latency probe for the eager block-sparse scheduler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import ABPicker, BlockSparseRequest, block_sparse_attention
from mirai.core.models.bsa_execution_planner import BSAExecutionPlanner, execution_architecture
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", choices=("off", "wavealign"), required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--cold", action="store_true", help="Clear the scheduler cache before each call.")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("Warmup must be nonnegative and iterations positive.")
    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        run_probe(args)


def run_probe(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires a CUDA device.")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(101)
    q, k, v = (torch.randn(144, 4, 32, device=device, generator=generator) for _ in range(3))
    video, text = torch.arange(128, device=device), torch.arange(128, 144, device=device)
    layout = BasaLayout((BasaSample(video, text, text, (2, 8, 8)),), 144)
    request = BlockSparseRequest(q, k, layout, density=.5)
    plan = ABPicker(query_block=16, key_block=8, offset=.31)(request)
    planner = (BSAExecutionPlanner("wavealign", execution_architecture(device), wave_size=8)
               if args.planner == "wavealign" else None)

    def operation():
        if planner is not None and args.cold:
            planner.clear()
        return block_sparse_attention(request, v, lambda _: plan, scheduler=planner)

    with torch.inference_mode():
        for _ in range(args.warmup):
            operation()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        samples = []
        with track_resource_peaks(sample_interval_seconds=.02) as tracker:
            for _ in range(args.iterations):
                started = time.perf_counter()
                operation()
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - started) * 1000)
        result = {
            "architecture": execution_architecture(device), "executor": "eager_rows", "planner": args.planner,
            "cold": args.cold, "rows": len(plan.rows),
            "queries": sum(row.queries.numel() for row in plan.rows),
            "keys": sum(row.keys.numel() for row in plan.rows),
            "warmup": args.warmup, "iterations": args.iterations,
            "median_ms": statistics.median(samples), "samples_ms": samples,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "incremental_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() - baseline,
            "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
