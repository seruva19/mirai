"""Measure one native routed-expert forward/backward configuration on CUDA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import psutil
import torch

from mirai.core.training.objectives.backward_compaction import (
    BackwardCompaction,
    NativeExpertBank,
    active_backward_compaction,
    bind_native_expert_compaction,
)
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoRuntimeOptions,
    LingBotVideoSparseMoeBlock,
    set_lingbot_video_runtime_options,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("off", "full", "loop", "grouped"))
    parser.add_argument("--counts", type=int, nargs="+", default=[256, 256, 128, 128, 64, 64, 0, 0])
    parser.add_argument("--selected", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--fraction", type=float, default=.5)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0)):
        raise RuntimeError("probe requires an SM80+ CUDA device")
    if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("probe requires CUDA bfloat16 support")
    if (not args.counts or any(value < 0 or value > 131_072 for value in args.counts)
            or not 0 < sum(args.counts) <= 1_048_576
            or not args.selected or tuple(args.selected) != tuple(sorted(set(args.selected)))
            or args.selected[0] < 0 or args.selected[-1] >= len(args.counts)
            or not 0 <= args.fraction < 1 or args.hidden <= 0 or args.intermediate <= 0
            or args.warmup < 0 or args.iterations < 1):
        parser.error("invalid counts, selected expert IDs, dimensions, fraction, or iteration count")
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    block = LingBotVideoSparseMoeBlock(
        hidden_size=args.hidden, intermediate_size=args.intermediate,
        num_experts=len(args.counts), top_k=1, moe_intermediate_size=args.intermediate,
        score_func="softmax", norm_topk_prob=True, n_group=None, topk_group=None,
        routed_scaling_factor=1., n_shared_experts=0,
    ).to(device="cuda", dtype=dtype).train()
    set_lingbot_video_runtime_options(block, LingBotVideoRuntimeOptions(moe_expert_backend="loop"))
    weights = tuple(getattr(block.experts, name) for name in ("w1", "w2", "w3"))
    with torch.no_grad():
        for weight in weights:
            weight.normal_(std=1 / math.sqrt(weight.shape[-1]))
    selected = tuple(args.selected)
    optimizer = SelectedExpertAdamW(weights, expert_ids=selected, lr=.01)
    executor = bind_native_expert_compaction(optimizer, {
        "experts": NativeExpertBank(weights, selected),
    })["experts"]
    if args.mode != "off":
        if args.mode == "loop":
            executor._grouped_cuda = lambda _: False
        block.experts.set_linear_extension(executor)
    counts = torch.tensor(args.counts, device="cuda", dtype=torch.int64)
    routes = torch.repeat_interleave(torch.arange(len(args.counts), device="cuda"), counts)
    routes = routes[torch.randperm(routes.numel(), device="cuda")].reshape(-1, 1)
    source = torch.randn((routes.numel(), args.hidden), device="cuda", dtype=dtype)
    upstream = torch.randn_like(source)
    scores = torch.ones((routes.numel(), 1), device="cuda", dtype=dtype)
    fraction = 1. if args.mode in {"off", "full"} else args.fraction

    def step():
        block.zero_grad(set_to_none=True)
        values = source.detach().requires_grad_()
        gate = scores.detach().requires_grad_()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with active_backward_compaction(BackwardCompaction("lrmoe", fraction)):
            output = block._run_selected_experts(values, gate, routes, drop_slots=False)
            loss = (output.float() * upstream.float()).mean()
            torch.cuda.synchronize()
            middle = time.perf_counter()
            loss.backward()
        torch.cuda.synchronize()
        end = time.perf_counter()
        return (middle - start) * 1000, (end - middle) * 1000

    for _ in range(args.warmup):
        step()
    block.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()

    def sample_rss():
        while not stop.wait(.01):
            rss.append(process.memory_info().rss)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    try:
        times = [step() for _ in range(args.iterations)]
    finally:
        stop.set()
        sampler.join()
    rss.append(process.memory_info().rss)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    if args.trace is not None:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True, profile_memory=True,
        ) as trace:
            step()
        trace.export_chrome_trace(str(args.trace))
    print(json.dumps({
        "mode": args.mode, "fraction": fraction, "seed": args.seed,
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "dtype": args.dtype, "counts": args.counts,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "selected": args.selected, "hidden": args.hidden, "intermediate": args.intermediate,
        "warmup": args.warmup, "iterations": args.iterations,
        "forward_ms_median": statistics.median(value[0] for value in times),
        "backward_ms_median": statistics.median(value[1] for value in times),
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
        "sampled_peak_process_rss_bytes": max(rss), "rss_sample_interval_ms": 10,
    }, indent=2))


if __name__ == "__main__":
    main()
