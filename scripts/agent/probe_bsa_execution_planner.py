"""Synthetic, lease-gated latency and profile probe for block-sparse execution."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import (
    ABPicker, BlockSparseRequest, SPADEPicker, block_sparse_attention,
)
from mirai.core.models.bsa_execution_planner import (
    BSAExecutionPlanner, CalibrationProfile, PhysicalSpec, capture_tiled_profile,
    execution_architecture, tiled_workload_signature,
)
from mirai.core.models.bsa_selectors import SelectorRun
from mirai.core.training.residency.memory import track_resource_peaks
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def _tile_arg(value: str) -> PhysicalSpec:
    try:
        query, key, per_task, order = value.split(",")
        return PhysicalSpec(int(query), int(key), int(per_task), order)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Tile must be QUERY,KEY,PER_TASK,original|wavealign.") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", choices=("off", "wavealign", "tessera", "flex"), required=True)
    parser.add_argument("--selector", choices=("ab_sparse", "spade", "psa"), default="ab_sparse")
    parser.add_argument("--profile", help="Load a calibration profile for tessera.")
    parser.add_argument("--capture-profile", help="Write a new torch_tiles calibration profile.")
    parser.add_argument("--tile", action="append", type=_tile_arg, default=[],
                        help="Measured candidate QUERY,KEY,PER_TASK,original|wavealign; repeat as needed.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--cold", action="store_true", help="Clear the scheduler cache before each call.")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("Warmup must be nonnegative and iterations positive.")
    if ((args.profile or args.capture_profile) and args.planner != "tessera"
            or args.profile and args.capture_profile
            or bool(args.tile) != bool(args.capture_profile)
            or len(args.tile) > 32 or len(set(args.tile)) != len(args.tile)
            or any(spec.query_tile > 128 for spec in args.tile)):
        parser.error("Capture requires tessera and 1-32 unique tiles with QUERY <= 128; profile and capture are exclusive.")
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
    request = BlockSparseRequest(q, k, layout, density=.5, clip="probe")
    architecture = execution_architecture(device)

    with torch.inference_mode():
        if args.selector == "ab_sparse":
            plan = ABPicker(query_block=16, key_block=8, offset=.31)(request)
        elif args.selector == "spade":
            plan = SPADEPicker()(request)
        else:
            selector = SelectorRun("psa", request.clip)
            selector.configure_schedule((1.,))
            plan, _ = selector._plan(request, v, None)
        shape = (len(plan.rows), sum(row.queries.numel() for row in plan.rows),
                 sum(row.keys.numel() for row in plan.rows))
        signature = tiled_workload_signature(request, v, plan)

        def measure(operation):
            for _ in range(args.warmup):
                operation()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated = torch.cuda.memory_allocated()
            samples = []
            with track_resource_peaks(sample_interval_seconds=.02) as tracker:
                for _ in range(args.iterations):
                    started = time.perf_counter()
                    operation()
                    torch.cuda.synchronize()
                    samples.append((time.perf_counter() - started) * 1000)
            return {
                "median_ms": statistics.median(samples), "samples_ms": samples,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "incremental_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() - allocated,
                "sampled_peak_process_rss_mb": tracker.snapshot()["tracked_process_peak_rss_mb"],
            }

        metadata = {"architecture": architecture, "selector": args.selector, "planner": args.planner,
                    "cold": args.cold, "rows": shape[0], "queries": shape[1], "keys": shape[2],
                    "signature": signature, "warmup": args.warmup, "iterations": args.iterations}
        if args.capture_profile:
            reports = []
            baseline_output = None

            def evaluate(operation):
                nonlocal baseline_output
                actual = operation()
                if baseline_output is None:
                    baseline_output = actual
                else:
                    torch.testing.assert_close(actual, baseline_output, rtol=1e-5, atol=1e-5)
                report = measure(operation)
                reports.append(report)
                return report["median_ms"]

            profile = capture_tiled_profile(request, v, plan, args.tile, evaluate, cold=args.cold)
            profile.save(args.capture_profile)
            candidates = [{"spec": asdict(spec), **report} for spec, report in zip(args.tile, reports[1:])]
            result = {**metadata, "baseline": reports[0], "candidates": candidates, "profile": args.capture_profile}
        else:
            profile = CalibrationProfile.load(args.profile) if args.profile else None
            planner = (BSAExecutionPlanner(args.planner, architecture, profile=profile)
                       if args.planner != "off" else None)
            selected = (planner.select_tiles(request, v, plan, attn_mask=None, is_causal=False,
                                             sink_logits=None, softcap=0.0, query_chunk=128)
                        if planner is not None else None)

            def operation():
                if planner is not None and args.cold:
                    planner.clear()
                return block_sparse_attention(request, v, lambda _: plan, scheduler=planner)

            executor = "flex" if args.planner == "flex" else "torch_tiles" if selected else "eager_rows"
            result = {**metadata, "executor": executor,
                      "selected_spec": asdict(selected.spec) if selected else None, **measure(operation)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
