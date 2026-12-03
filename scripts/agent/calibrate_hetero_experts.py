"""Measure a bounded FP8 MAGI-2 profile on an explicitly leased GPU."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from mirai.core.models.compressed_weights.execution.fp8_cpu import NativeCpuFp8
from mirai.core.models.magi2_preview.grouped_moe import _SegmentedQuantizedExpertMlp, _swiglu7_forward
from mirai.core.models.magi2_preview.packed_experts import MAGI2_PACKED_EXPERT_SCHEMA
from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore
from mirai.core.moe.runtime.hetero_cpu_gpu_balance import HeteroExpertProfile, _interpolate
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


def _validate_shape(width: int, hidden: int, max_rows: int) -> None:
    if (type(width) is not int or type(hidden) is not int
            or not 1 <= width <= 4096 or not 1 <= hidden <= 16384
            or 3 * width * hidden > 8_388_608
            or max_rows * max(width, hidden) > 4_194_304):
        raise ValueError("Expert shape or row allocation exceeds the bounded calibration limit.")


def _load_checkpoint_expert(
    path: Path, layer: str, group: int, *, max_rows: int,
) -> tuple[Magi2PackedExpertStore, dict[str, object]]:
    """Restore one physical FP8 group without loading the complete layer shard."""
    from safetensors import safe_open

    if not isinstance(layer, str) or not layer or len(layer) > 512 or type(group) is not int or group < 0:
        raise ValueError("A bounded layer name and nonnegative physical group are required.")
    manifest_path = path.expanduser() / "manifest.json"
    if manifest_path.stat().st_size > 4 * 1024**2:
        raise ValueError("Packed expert manifest exceeds the calibration limit.")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("schema") != MAGI2_PACKED_EXPERT_SCHEMA
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 4
            or manifest.get("quant_format") != "fp8"
            or not isinstance(manifest.get("metadata"), dict)):
        raise ValueError("Calibration requires a uniform, unfused FP8 MAGI-2 packed artifact.")
    layers = manifest.get("layers")
    spec = layers.get(layer) if isinstance(layers, dict) else None
    if not isinstance(spec, dict) or spec.get("fused_gate_up", False) is not False:
        raise ValueError("The selected packed layer is missing or has a fused layout.")
    groups = spec.get("num_groups")
    shapes = spec.get("expert_shapes")
    keys = ("W_gate", "W_up", "W_down")
    if (type(groups) is not int or not 1 <= groups <= 65536 or group >= groups
            or not isinstance(shapes, dict) or set(shapes) != set(keys)
            or any(not isinstance(shapes[key], list) or len(shapes[key]) != 3
                   or any(type(value) is not int or value <= 0 for value in shapes[key])
                   for key in keys)):
        raise ValueError("The selected packed layer has invalid groups or projection shapes.")
    _, width, hidden = shapes["W_gate"]
    if (shapes["W_gate"] != [groups, width, hidden]
            or shapes["W_up"] != [groups, width, hidden]
            or shapes["W_down"] != [groups, hidden, width]):
        raise ValueError("The selected packed layer has incompatible projection shapes.")
    _validate_shape(width, hidden, max_rows)
    store = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
    expected_buffers = store.expected_buffers()
    inventory = spec.get("buffers")
    shard = spec.get("shard")
    if (not isinstance(inventory, list) or len(inventory) != len(expected_buffers)
            or any(not isinstance(name, str) for name in inventory)
            or set(inventory) != expected_buffers or not isinstance(shard, str) or not shard
            or any(char in shard for char in "/\\:") or shard in {".", ".."}):
        raise ValueError("The selected packed layer has an invalid shard or buffer inventory.")
    buffers = {}
    with safe_open(str(manifest_path.parent / shard), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != expected_buffers:
            raise ValueError("The selected packed shard has an invalid buffer inventory.")
        for key in keys:
            _, rows, columns = shapes[key]
            for suffix, shape in (("codes", (groups, rows, columns)),
                                  ("scales", (groups, (rows + 127) // 128, (columns + 127) // 128))):
                name = f"{key}_{suffix}"
                view = handle.get_slice(name)
                if tuple(view.get_shape()) != shape:
                    raise ValueError(f"Packed buffer '{name}' does not match the declared shape.")
                buffers[name] = view[group:group + 1].clone().contiguous()
    descriptor = {
        "num_groups": 1,
        "expert_shapes": {key: [1, *shapes[key][1:]] for key in keys},
        "expert_dtypes": spec.get("expert_dtypes"),
    }
    store.restore_packed_state(descriptor=descriptor, buffers=buffers)
    digest = hashlib.sha256()
    for name in sorted(buffers):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(memoryview(buffers[name].view(torch.uint8).numpy()).cast("B"))
    return store, {
        "kind": "packed_checkpoint_group", "layer": layer, "physical_group": group,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "group_payload_sha256": digest.hexdigest(),
    }


def calibrate(args: argparse.Namespace) -> HeteroExpertProfile:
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
                return HeteroExpertProfile(
                    gpu_name=torch.cuda.get_device_name(device), cpu_name=platform.processor() or platform.machine(),
                    expert_format="fp8", cpu_backend="avx512_fp8" if native is not None else "torch_bf16",
                    cpu_threads=threads, projection_shapes=shapes, expert_bytes=expert_bytes,
                    h2d_bytes_per_second=expert_bytes / transfer_seconds,
                    cpu_read_bytes_per_second=copy_bytes / copy_seconds,
                    cpu_curve=cpu_curve, gpu_curve=gpu_curve,
                    cpu_overhead_seconds=0, gpu_overhead_seconds=0, transfer_cpu_fraction=0, protocol=protocol,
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
