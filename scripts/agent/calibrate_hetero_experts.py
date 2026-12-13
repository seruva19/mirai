"""Measure a bounded FP8 MAGI-2 profile on an explicitly leased GPU."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from mirai.core.models.compressed_weights.execution.fp8_cpu import NativeCpuFp8
from mirai.core.models.magi2_preview.grouped_moe import (
    _SegmentedQuantizedExpertMlp, _hybrid_expert_features, _swiglu7_forward,
)
from mirai.core.models.magi2_preview.packed_experts import (
    load_magi2_fp8_checkpoint_group as _load_checkpoint_expert,
    validate_magi2_fp8_calibration_shape as _validate_shape,
)
from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore
from mirai.core.moe.runtime.hetero_cpu_gpu_balance import (
    HeteroExpertProfile, TrainingExpertProfile, _interpolate, canonical_slot_reduce,
)
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def _points(text: str) -> tuple[int, ...]:
    try:
        points = tuple(int(value) for value in text.split(","))
    except ValueError as exc:
        raise ValueError("Row counts must be comma-separated integers.") from exc
    if not 1 <= len(points) <= 8 or any(not 1 <= value <= 512 for value in points):
        raise ValueError("Provide 1 to 8 row counts in [1, 512].")
    if tuple(sorted(set(points))) != points:
        raise ValueError("Row counts must be strictly increasing.")
    return points


def _median_seconds(operation: Callable[[], object], *, warmup: int, samples: int, gpu: bool) -> float:
    for _ in range(warmup):
        operation()
    if gpu:
        torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        if gpu:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            operation()
            end.record()
            end.synchronize()
            seconds = start.elapsed_time(end) / 1000.0
        else:
            start = time.perf_counter()
            operation()
            seconds = time.perf_counter() - start
        values.append(seconds)
    result = float(statistics.median(values))
    if result <= 0:
        raise RuntimeError("The timer did not resolve a positive sample duration.")
    return result


def _monotone_curve(points: tuple[int, ...], values: list[float]) -> tuple[tuple[int, float], ...]:
    result = [(0, 0.0)]
    for rows, value in zip(points, values, strict=True):
        result.append((rows, max(result[-1][1], value)))
    return tuple(result)


@torch.inference_mode(False)
def _training_pair(store, device, rows, width, rank, generator):
    """Keep weights on the host for both placements and reuse identical inputs."""
    def tensor(*shape):
        return torch.randn(shape, generator=generator).mul_(0.1).to(device=device, dtype=torch.bfloat16)

    x = tensor(rows, width).requires_grad_()
    scores = tensor(rows, 1).requires_grad_()
    offsets = torch.tensor([rows], dtype=torch.int32, device=device)
    trainable = (x, scores)
    if rank:
        a = tensor(width, rank).requires_grad_()
        b = tensor(rank, width).requires_grad_()
        trainable += (a, b)

    @torch.inference_mode(False)
    def step(cpu):
        features = _hybrid_expert_features(
            x + (x @ a) @ b if rank else x, offsets, store, cpu_max_tokens=rows if cpu else 0,
            forward_backend="bmm", dx_backend="bmm", activation_backend="torch",
        )
        merged = canonical_slot_reduce(features.unsqueeze(1), scores)
        loss = merged.float().square().mean()
        gradients = torch.autograd.grad(loss, trainable)
        if x.is_cuda:
            torch.cuda.current_stream(device).synchronize()
        return merged.detach(), loss.detach(), *gradients

    return step


def _training_comparisons(store, device, points, width, rank, generator, warmup, samples):
    result = []
    for rows in sorted(points):
        step = _training_pair(store, device, rows, width, rank, generator)
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        # Alternate order to avoid assigning every first run to the same lane.
        times = {True: [], False: []}
        for i in range(warmup + samples):
            for cpu in (bool(i % 2), not bool(i % 2)):
                started = time.perf_counter()
                step(cpu)
                if i >= warmup:
                    times[cpu].append(time.perf_counter() - started)
        result.append((rows, statistics.median(times[True]), statistics.median(times[False])))
    return tuple(result)


def calibrate(args: argparse.Namespace) -> HeteroExpertProfile:
    rank = getattr(args, "training_lora_rank", None)
    if rank is not None and (type(rank) is not int or not 0 <= rank <= 256 or args.cpu_fp8_library):
        raise ValueError("Training requires rank 0 to 256 and the torch_bf16 CPU backend.")
    points = _points(args.rows)
    holdout = _points(args.holdout_rows)
    if args.packed_state is None:
        if args.layer is not None or args.group is not None:
            raise ValueError("Layer and group selectors require --packed-state.")
        width, hidden = args.input_width, args.hidden_width
        _validate_shape(width, hidden, max(points + holdout))
    else:
        if args.input_width is not None or args.hidden_width is not None:
            raise ValueError("Checkpoint dimensions come from the artifact; omit synthetic dimensions.")
        if args.layer is None or args.group is None:
            raise ValueError("A packed state requires both --layer and --group.")
    if not 0 <= args.warmup <= 5 or not 1 <= args.samples <= 20 or not 0 <= args.cpu_threads <= 256:
        raise ValueError("Warmup, samples, or CPU thread count exceed calibration bounds.")
    if (len(points) < 2 or any(value in points or not points[0] < value < points[-1] for value in holdout)
            or not math.isfinite(args.max_fit_relative_error) or not 0 <= args.max_fit_relative_error <= 10):
        raise ValueError("Held-out row counts must be distinct interior points; fit error must be in [0, 10].")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Calibration requires an available CUDA device and an exclusive lease.")
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("BF16 expert calibration requires an SM80 or newer GPU.")
    if args.output.exists():
        raise FileExistsError("Profile output already exists; choose a new path.")
    if args.packed_state is not None:
        cpu, source = _load_checkpoint_expert(args.packed_state, args.layer, args.group,
                                              max_rows=max(points + holdout))
        _, width, hidden = cpu.expert_weight_shape("W_gate")
    else:
        cpu = None
        source = {"kind": "synthetic", "seed": 813}
    native = NativeCpuFp8(str(args.cpu_fp8_library)) if args.cpu_fp8_library else None
    if native is not None and not native.available:
        raise ValueError("The selected CPU library requires AVX-512F and FMA.")

    prior_threads = torch.get_num_threads()
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    try:
        threads = torch.get_num_threads()
        if not 1 <= threads <= 256:
            raise ValueError("CPU thread count exceeds the supported profile bound.")
        with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
            with torch.cuda.device(device), torch.inference_mode():
                generator = torch.Generator(device="cpu").manual_seed(813)
                shapes = ((width, hidden), (width, hidden), (hidden, width))
                if cpu is None:
                    cpu = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
                    for key, shape in zip(("W_gate", "W_up", "W_down"), shapes, strict=True):
                        weight = torch.randn((1, *shape), generator=generator).mul_(0.02)
                        cpu.quantize_dense(key, weight)
                expert_bytes = sum(value.numel() * value.element_size() for value in cpu.buffers())
                gpu = copy.deepcopy(cpu).to(device)
                host_transfer = torch.ones(expert_bytes, dtype=torch.uint8, pin_memory=True)
                device_transfer = torch.empty_like(host_transfer, device=device)
                transfer_seconds = _median_seconds(
                    lambda: device_transfer.copy_(host_transfer, non_blocking=True),
                    warmup=args.warmup, samples=args.samples, gpu=True,
                )
                copy_bytes = max(8 * 1024**2, min(64 * 1024**2, expert_bytes * 4))
                host_source = torch.ones(copy_bytes, dtype=torch.uint8)
                host_target = torch.empty_like(host_source)
                copy_seconds = _median_seconds(lambda: host_target.copy_(host_source),
                                               warmup=args.warmup, samples=args.samples, gpu=False)
                cpu_times, gpu_times = {}, {}
                for rows in points + holdout:
                    host_rows = torch.randn((rows, width), generator=generator, dtype=torch.bfloat16)
                    device_rows = host_rows.to(device)
                    host_offsets = torch.tensor([rows], dtype=torch.int32)
                    device_offsets = host_offsets.to(device)

                    def cpu_op(host_rows=host_rows, host_offsets=host_offsets):
                        if native is None:
                            return _SegmentedQuantizedExpertMlp.apply(
                                host_rows, host_offsets, cpu, "bmm", "bmm", "torch",
                            )

                        def project(key, value):
                            codes, scales = cpu._packed_segment(key, 0, 1, device=torch.device("cpu"))
                            return native.matmul(value, codes[0], scales[0])

                        gate, up = project("W_gate", host_rows), project("W_up", host_rows)
                        hidden_rows = _swiglu7_forward(gate, up, output_dtype=host_rows.dtype, backend="torch")
                        return project("W_down", hidden_rows)

                    def gpu_op(device_rows=device_rows, device_offsets=device_offsets):
                        return _SegmentedQuantizedExpertMlp.apply(
                            device_rows, device_offsets, gpu, "bmm", "bmm", "torch",
                        )

                    cpu_times[rows] = _median_seconds(cpu_op, warmup=args.warmup, samples=args.samples, gpu=False)
                    gpu_times[rows] = _median_seconds(gpu_op, warmup=args.warmup, samples=args.samples, gpu=True)
                cpu_curve = _monotone_curve(points, [cpu_times[value] for value in points])
                gpu_curve = _monotone_curve(points, [gpu_times[value] for value in points])
                fit = {
                    str(rows): {
                        "cpu_measured": cpu_times[rows], "gpu_measured": gpu_times[rows],
                        "cpu_predicted": _interpolate(cpu_curve, rows), "gpu_predicted": _interpolate(gpu_curve, rows),
                    } for rows in holdout
                }
                fit_error = max(
                    abs(values[f"{device_name}_predicted"] - values[f"{device_name}_measured"])
                    / values[f"{device_name}_measured"]
                    for values in fit.values() for device_name in ("cpu", "gpu")
                )
                if fit_error > args.max_fit_relative_error:
                    raise ValueError(f"Held-out profile fit error {fit_error:.3f} exceeds "
                                     f"the requested bound {args.max_fit_relative_error:.3f}.")
                protocol = json.dumps({
                    "seed": 813, "warmup": args.warmup, "samples": args.samples, "rows": points,
                    "dtype": "bfloat16", "gpu_backend": "bmm", "torch": str(torch.__version__),
                    "cuda": torch.version.cuda, "capability": torch.cuda.get_device_capability(device),
                    "source": source,
                    "h2d": "pinned copy; CUDA event median", "host_bandwidth": "single tensor copy; wall median",
                    "h2d_bytes": expert_bytes, "h2d_seconds": transfer_seconds,
                    "host_copy_bytes": copy_bytes, "host_copy_seconds": copy_seconds,
                    "cpu_curve": "single-expert FP8 MLP wall median including dequantization",
                    "gpu_curve": "single-expert resident FP8 MLP CUDA event median",
                    "cpu_raw_seconds": [cpu_times[value] for value in points],
                    "gpu_raw_seconds": [gpu_times[value] for value in points],
                    "heldout": fit, "max_fit_relative_error": fit_error,
                    "fit_error_limit": args.max_fit_relative_error,
                    "overheads_and_transfer_cpu_fraction": "zero; not independently measured",
                    "cpu_threads": threads,
                }, sort_keys=True, separators=(",", ":"))
                training = {}
                if rank is not None:
                    training = dict(training_lora_rank=rank, training_seconds=_training_comparisons(
                        cpu, device, points + holdout, width, rank, generator, args.warmup, args.samples,
                    ))
                profile_type = TrainingExpertProfile if training else HeteroExpertProfile
                return profile_type(
                    gpu_name=torch.cuda.get_device_name(device), cpu_name=platform.processor() or platform.machine(),
                    expert_format="fp8", cpu_backend="avx512_fp8" if native is not None else "torch_bf16",
                    cpu_threads=threads, projection_shapes=shapes, expert_bytes=expert_bytes,
                    h2d_bytes_per_second=expert_bytes / transfer_seconds,
                    cpu_read_bytes_per_second=copy_bytes / copy_seconds,
                    cpu_curve=cpu_curve, gpu_curve=gpu_curve,
                    cpu_overhead_seconds=0, gpu_overhead_seconds=0, transfer_cpu_fraction=0, protocol=protocol,
                    **training,
                )
    finally:
        if torch.get_num_threads() != prior_threads:
            torch.set_num_threads(prior_threads)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-width", type=int, help="synthetic expert input width")
    parser.add_argument("--hidden-width", type=int, help="synthetic expert hidden width")
    parser.add_argument("--packed-state", type=Path, help="uniform FP8 MAGI-2 packed expert directory")
    parser.add_argument("--layer", help="packed manifest layer name")
    parser.add_argument("--group", type=int, help="physical expert group index within the layer")
    parser.add_argument("--rows", default="1,4,16,64")
    parser.add_argument("--holdout-rows", default="2,8,32")
    parser.add_argument("--max-fit-relative-error", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=0, help="0 preserves the current PyTorch setting")
    parser.add_argument("--cpu-fp8-library", type=Path)
    parser.add_argument("--training-lora-rank", type=int,
                        help="also measure full backward with an upstream LoRA of rank 1 to 256, or 0 without LoRA")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = calibrate(args)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(asdict(profile), output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps({"path": str(args.output), "schema": profile.schema}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
