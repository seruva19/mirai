"""Bounded GPU behavioral probe for optional MoE memory and execution extensions."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn

from mirai.core.models.compressed_weights.execution.mixed_precision import (
    MixedPrecisionGroupedExperts,
)
from mirai.core.models.compressed_weights.quantization.structured_sparsity import (
    prune_to_2_4,
    sparse_2_4_linear,
)
from mirai.core.training.residency.activation_compression import (
    LowRankActivationCompression,
)
from mirai.core.training.residency.memory import (
    current_resource_telemetry,
    track_resource_peaks,
)
from mirai.core.training.runtime.gpu_lease import (
    acquire_gpu_lease,
    resolve_lease_lock_path,
)


class _DenseExperts(nn.Module):
    def __init__(self, *, experts: int, width: int, device: torch.device) -> None:
        super().__init__()
        self.num_experts = int(experts)
        shape = (experts, width, width)
        self.w1 = nn.Parameter(torch.randn(shape, device=device), requires_grad=False)
        self.w2 = nn.Parameter(torch.randn(shape, device=device), requires_grad=False)
        self.w3 = nn.Parameter(torch.randn(shape, device=device), requires_grad=False)


def warmup_routed_gemm(device: torch.device, cache_path: Path) -> dict[str, object]:
    from mirai.core.moe.runtime.routed_gemm_autotune import (
        RoutedGemmAutotuner,
        RoutedGemmBenchmarkResult,
        build_routed_gemm_environment_fingerprint,
        build_routed_gemm_shape_key,
    )
    from mirai.core.moe.runtime.routed_gemm_triton import _launch_routed_grouped_mm

    rows, groups, k_size, n_size = 64, 8, 128, 128
    activation = torch.randn(rows, k_size, device=device, dtype=torch.bfloat16)
    weight = torch.randn(groups, k_size, n_size, device=device, dtype=torch.bfloat16)
    counts = torch.full((groups,), rows // groups, device=device, dtype=torch.int32)
    boundaries = counts.cumsum(0)
    environment = build_routed_gemm_environment_fingerprint(
        activation, kernel_abi_fingerprint="routed-grouped-mm-v2"
    )
    key = build_routed_gemm_shape_key(
        activation, weight, counts, implementation="indexed_sm80", role="forward",
        fusion="grouped", top_k=1,
    )
    tuner = RoutedGemmAutotuner(
        mode="warmup_only", environment_fingerprint=environment, cache_path=cache_path
    )

    def benchmark(config):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        empty = torch.empty(0, device=device, dtype=torch.int64)
        output = _launch_routed_grouped_mm(
            activation, weight, boundaries, empty, empty, rows, config,
            gather=False, scatter=False,
        )
        end.record(); end.synchronize()
        del output
        return RoutedGemmBenchmarkResult(config, start.elapsed_time(end) * 1000.0, 1)

    def verify(winner):
        empty = torch.empty(0, device=device, dtype=torch.int64)
        output = _launch_routed_grouped_mm(
            activation, weight, boundaries, empty, empty, rows, winner.config,
            gather=False, scatter=False,
        )
        reference = torch.cat([
            activation[index * (rows // groups):(index + 1) * (rows // groups)] @ weight[index]
            for index in range(groups)
        ])
        torch.testing.assert_close(output, reference, rtol=0.02, atol=0.02)

    config = tuner.resolve_config(
        key, benchmark=benchmark, verify=verify, warmup_write=True,
        samples_parity_tolerance=0.02,
    )
    return {"routed_gemm_cache": str(cache_path), "routed_gemm_config": config.to_dict()}


def _path_size_bytes(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(
        int(item.stat().st_size)
        for item in path.rglob("*")
        if item.is_file()
    )


def _latency_samples_ms(
    operation: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iterations: int,
) -> list[float]:
    for _ in range(warmup):
        output = operation()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = operation()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
        del output
    return samples


def _summarize_latency(samples: list[float]) -> dict[str, float | int]:
    ordered = sorted(samples)
    p95_index = math.ceil(0.95 * len(ordered)) - 1
    return {
        "samples": len(samples),
        "mean_ms": float(statistics.fmean(samples)),
        "median_ms": float(statistics.median(samples)),
        "p95_ms": float(ordered[p95_index]),
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
    }


def _packed_critical_path(streamed, limited, ram, resident):
    """Signed median differences between matched paths, not additive hardware timers."""
    counters = ram["reader_delta"]
    if counters["read_bytes"] or counters["storage_read_bytes"] or not counters["cache_hit_bytes"]:
        raise RuntimeError("The RAM control must serve packed demands entirely from host cache.")
    base, small, full, local = (
        float(case["latency"]["median_ms"]) for case in (streamed, limited, ram, resident)
    )
    components = {"storage_path": base - full, "host_staging": full - local, "resident_execution": local}
    # A range test, not a confidence interval. Keep the signed estimates even
    # when sample ranges overlap or caching was slower than streaming.
    disk, host, device = (case["latency"] for case in (streamed, ram, resident))
    ranges = {
        "storage_path": (disk["min_ms"] - host["max_ms"], disk["max_ms"] - host["min_ms"]),
        "host_staging": (host["min_ms"] - device["max_ms"], host["max_ms"] - device["min_ms"]),
        "resident_execution": (device["min_ms"], device["max_ms"]),
    }
    largest = max(components, key=components.get)
    stable = (
        base >= full >= local and min(case["samples"] for case in (disk, host, device)) >= 3
        and all(ranges[largest][0] > upper for name, (_, upper) in ranges.items() if name != largest)
    )
    return {
        "largest_component": largest if stable else "inconclusive",
        "component_ranges_ms": ranges,
        "component_ms": components,
        "limited_cache_saving_ms": base - small,
        "remaining_cache_saving_ms": small - full,
        "non_monotonic": base < full or full < local,
    }


@contextmanager
def _gpu_energy_counter(device):
    """Expose the optional device-wide cumulative energy counter in millijoules."""
    if device.type != "cuda":
        yield None
        return
    try:
        import pynvml as nv
    except ImportError:
        yield None
        return
    try:
        nv.nvmlInit()
    except nv.NVMLError:
        yield None
        return
    try:
        uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
        counter = None
        if uuid is not None:
            try:
                handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + str(uuid).removeprefix("GPU-"))

                def counter():
                    try:
                        return nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                    except (AttributeError, nv.NVMLError):
                        return None
            except (AttributeError, nv.NVMLError):
                pass
        yield counter
    finally:
        nv.nvmlShutdown()


def _dispatch_worker(stop, ready, timestamps, failures):
    """Run a private message pump. No interaction with the user's windows or input."""
    import sys

    interval_ms = 16
    try:
        if sys.platform != "win32":
            timestamps.append(time.perf_counter())
            ready.set()
            while not stop.wait(interval_ms / 1000):
                timestamps.append(time.perf_counter())
            return
        import ctypes
        from ctypes import wintypes

        user = ctypes.WinDLL("user32", use_last_error=True)
        user.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p]
        user.SetTimer.restype = ctypes.c_size_t
        user.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
        user.MsgWaitForMultipleObjectsEx.restype = wintypes.DWORD
        message = wintypes.MSG()
        timer = user.SetTimer(None, 0, interval_ms, None)
        if not timer:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            timestamps.append(time.perf_counter())
            ready.set()
            while not stop.is_set():
                # QS_TIMER, MWMO_INPUTAVAILABLE, followed by WM_TIMER / PM_REMOVE.
                status = user.MsgWaitForMultipleObjectsEx(0, None, 50, 0x10, 4)
                if status == 0xFFFFFFFF:
                    raise ctypes.WinError(ctypes.get_last_error())
                if user.PeekMessageW(ctypes.byref(message), None, 0x113, 0x113, 1):
                    timestamps.append(time.perf_counter())
        finally:
            user.KillTimer(None, timer)
    except Exception as exc:
        failures.append(exc)
    finally:
        ready.set()


@contextmanager
def _workstation_probe(device, entry):
    import sys
    import threading

    ready, stop = threading.Event(), threading.Event()
    timestamps, failures = [], []
    worker = threading.Thread(target=_dispatch_worker, args=(stop, ready, timestamps, failures),
                              name="packed-dispatch-probe", daemon=True)
    with _gpu_energy_counter(device) as counter:
        worker.start()
        try:
            if not ready.wait(5) or failures:
                raise RuntimeError("Cannot initialize the workstation dispatch probe.") from next(iter(failures), None)
            energy = counter() if counter else None
            cpu_start = time.process_time()
            start = time.perf_counter()
            yield
            finish = time.perf_counter()
            cpu = time.process_time() - cpu_start
            end_energy = counter() if counter else None
        finally:
            stop.set()
            worker.join(timeout=2)
        if worker.is_alive() or failures:
            raise RuntimeError("Workstation dispatch probe failed.") from next(iter(failures), None)
    ticks = [start, *(t for t in timestamps if start < t < finish), finish]
    gaps = [(b - a) * 1000 for a, b in zip(ticks, ticks[1:])]
    entry["workstation"] = {
        "source": "win32_timer" if sys.platform == "win32" else "thread_timer",
        "interval_ms": 16, "ticks": len(ticks) - 2,
        "max_gap_ms": max(gaps),
        "dispatch_gap": _summarize_latency(gaps[1:-1]) if len(gaps) > 2 else None,
        "process_cpu_seconds": cpu, "wall_seconds": finish - start,
        "gpu_joules": (end_energy - energy) / 1000 if (
            energy is not None and end_energy is not None and end_energy >= energy
        ) else None,
    }


def _workstation_rejection(limits, metrics, peak_queue):
    if peak_queue > limits["max_prefetch_queued"]:
        return "prefetch_queue"
    if metrics["max_gap_ms"] > limits["max_gap_ms"]:
        return "dispatch_gap"
    if metrics["ticks"] < 21:
        return "insufficient_dispatch_samples"
    return None


def _window_candidates(config, groups):
    from itertools import product

    axes = ("windows", "segment_groups", "prefetch_depths")
    scalars = ("gradient_accumulation", "host_limit_mib", "device_limit_mib", "host_bytes_per_micro",
               "device_bytes_per_micro", "reuse_mib")
    if not isinstance(config, dict) or set(config) - {"workstation"} != set((*axes, *scalars)):
        raise ValueError(f"Expected calibration fields {axes + scalars}.")
    if "workstation" in config:
        limits = config["workstation"]
        if (not isinstance(limits, dict) or set(limits) != {"max_gap_ms", "max_prefetch_queued"}
                or type(limits["max_gap_ms"]) is not int or limits["max_gap_ms"] < 16
                or type(limits["max_prefetch_queued"]) is not int or limits["max_prefetch_queued"] < 0):
            raise ValueError("Invalid workstation dispatch or prefetch queue limits.")
    for key in scalars:
        minimum = 1 if key in ("gradient_accumulation", "host_limit_mib", "device_limit_mib") else 0
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid calibration {key}.")
    for key, low, high in zip(axes, (1, 1, 0), (config["gradient_accumulation"], groups, 16), strict=True):
        values = config[key]
        if (not isinstance(values, list) or not values
                or any(type(v) is not int or not low <= v <= high for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Expected distinct {key} in [{low}, {high}].")
    return product(*(config[key] for key in axes))


def _calibrate_packed_windows(config, *, source, shard, backend, rows, boundaries, warmup, iterations):
    """Time one synthetic layer's no-grad forward and rematerialized dX over a fixed accumulation."""
    from contextlib import nullcontext

    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping, reuse_packed_rows
    from mirai.core.models.magi2_preview.grouped_moe import _SegmentedQuantizedExpertMlp

    device = rows.device
    cuda = device.type == "cuda"
    stream = torch.cuda.current_stream(device) if cuda else None
    accumulation = config["gradient_accumulation"]
    reuse = config["reuse_mib"] << 20
    grad = torch.full_like(rows, 1 / accumulation)
    samples = (rows, -rows) if accumulation > 1 else (rows,)
    train = tuple(sample.detach().requires_grad_(True) for sample in samples)
    baseline = {}
    results = []

    def run_micro(index, backward):
        x = train[index] if backward else samples[index]
        with torch.set_grad_enabled(backward):
            output = _SegmentedQuantizedExpertMlp.apply(x, boundaries, source, "bmm", "bmm", "torch")
            return torch.autograd.grad(output, x, grad)[0] if backward else output

    def step(window, *, verify=False):
        hits = 0
        for start in range(0, accumulation, window):
            count = min(window, accumulation - start)
            for backward in (False, True):
                scope = reuse_packed_rows(reuse) if reuse else nullcontext()
                with scope as cache:
                    for micro in range(start, start + count):
                        index = micro % len(samples)
                        output = run_micro(index, backward)
                        if verify:
                            torch.testing.assert_close(output.cpu(), baseline[index, backward], rtol=0, atol=0)
                        del output
                    if cache is not None:
                        hits += cache.hits
        return hits

    def over_budget(window, rss, allocated):
        if not rss:
            raise RuntimeError("Cannot verify process memory for calibration.")
        if rss + window * config["host_bytes_per_micro"] > config["host_limit_mib"] << 20:
            return "host_limit"
        if allocated + window * config["device_bytes_per_micro"] > config["device_limit_mib"] << 20:
            return "device_limit"
        return None

    for window, span, depth in _window_candidates(config, source.num_groups):
        entry = dict(window=window, segment_groups=span, prefetch_depth=depth)
        results.append(entry)
        rss = current_resource_telemetry()["process_rss_mb"] * 2**20
        # Reject impossible candidates before opening a reader. The measured gate
        # below also accounts for actual allocation peaks and sampled process RSS.
        packed = min(reuse, shard.stat().st_size)
        allocated = torch.cuda.memory_allocated(device) if cuda else 0
        reason = over_budget(window, rss + (0 if cuda else packed), allocated + (packed if cuda else 0))
        if reason:
            entry["rejected"] = reason
            continue
        if not baseline:
            # The original synthetic store is still resident, with a single
            # expert per segment and no row reuse or asynchronous reads.
            for index in range(len(samples)):
                for backward in (False, True):
                    baseline[index, backward] = run_micro(index, backward).cpu()
        source.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=span)
        if cuda:
            stream.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            with track_resource_peaks(sample_interval_seconds=0.02) as tracker, StreamingPackedTensorMapping(
                shard, backend=backend, prefetch_depth=depth,
            ) as reader:
                source.bind_packed_range_reader(reader)
                if cuda and source.cuda_arena_group_span(rows.dtype) != span:
                    entry["rejected"] = "arena_span"
                    continue
                step(window, verify=True)
                for _ in range(warmup):
                    step(window)
                if stream is not None:
                    stream.synchronize()
                before = reader.snapshot()
                elapsed = []
                hits = 0
                with _workstation_probe(device, entry) if "workstation" in config else nullcontext():
                    for _ in range(iterations):
                        start = time.perf_counter()
                        hits += step(window)
                        if stream is not None:
                            stream.synchronize()
                        elapsed.append((time.perf_counter() - start) * 1000)
                after = reader.snapshot()
        except torch.cuda.OutOfMemoryError:
            entry["rejected"] = "cuda_oom"
            continue
        peak = int(tracker.process_peak_rss_mb * 2**20)
        device_peak = torch.cuda.max_memory_allocated(device) if cuda else 0
        entry.update(latency=_summarize_latency(elapsed), process_peak_bytes=peak,
                     allocated_peak_bytes=device_peak, reuse_hits=hits,
                     read_bytes=after["read_bytes"] - before["read_bytes"],
                     h2d_bytes=after["h2d_bytes"] - before["h2d_bytes"])
        reason = over_budget(window, peak, device_peak)
        if "workstation" in config:
            queued = after.get("prefetch_peak_queued", 0)
            entry["workstation"]["prefetch_peak_queued"] = queued
            reason = reason or _workstation_rejection(config["workstation"], entry["workstation"], queued)
        if reason:
            entry["rejected"] = reason
    best = min((entry for entry in results if "rejected" not in entry),
               key=lambda e: (e["latency"]["median_ms"], e["latency"]["p95_ms"], e["allocated_peak_bytes"],
                              e["window"], e["prefetch_depth"], e["segment_groups"]), default=None)
    return {
        "config": config, "candidates": results,
        "recommendation": None if best is None else {
            "training.layerwise_microbatch_window": best["window"],
            "training.layerwise_packed_reuse_mib": config["reuse_mib"],
            "memory.expert_weight_access": "chunked_dequant",
            "memory.expert_dequant_chunk_size": best["segment_groups"],
            "memory.packed_stream_prefetch_depth": best["prefetch_depth"],
        },
    }


def benchmark_gate_up(device, *, directory, groups, inputs, hidden, tokens, warmup, iterations):
    """Export one NF4 payload twice and isolate storage pairing from epilogue fusion."""
    import os
    from mirai.core.models.magi2_preview.grouped_moe import _SegmentedQuantizedExpertMlp
    from mirai.core.models.magi2_preview.packed_experts import (
        load_magi2_nf4_packed_state, save_magi2_nf4_packed_state,
    )
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    if min(groups, inputs, hidden, iterations) < 1 or tokens < groups or warmup < 0:
        raise ValueError("Invalid gate/up probe dimensions or iterations.")
    config = CoreMultiHeadMoEConfig(
        hidden_size=inputs, num_heads=1, num_experts=groups, top_k=1,
        expert_intermediate_size=hidden, num_layers=1, params_dtype=torch.bfloat16,
        score_func="sigmoid", route_norm=True, route_scale=4.9,
    )

    def model():
        result = nn.Module()
        result.mlp = nn.Module()
        result.mlp.moe_mlp = CoreMultiHeadMoE(config).requires_grad_(False)
        return result

    directory.mkdir()
    with torch.cuda.device(device), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        generator = torch.Generator(device=device).manual_seed(19)
        source = model().to(device)
        layer = source.mlp.moe_mlp
        for weight in (layer.W_gate, layer.W_up, layer.W_down):
            weight.normal_(std=0.02, generator=generator)
        quantize_magi2_experts_in_place(source)
        paths = {key: save_magi2_nf4_packed_state(directory / key, source, fuse_gate_up=paired)
                 for key, paired in (("separate", False), ("paired", True))}
        del source, layer
        rows = torch.randn(tokens, inputs, device=device, dtype=torch.bfloat16,
                           generator=generator, requires_grad=True)
        grad = torch.randn(tokens, inputs, device=device, dtype=rows.dtype, generator=generator)
        ends = (torch.arange(1, groups + 1, device=device) * tokens // groups).int()
        flag = "MIRAI_MAGI_FUSED_SWIGLU7"
        previous = os.environ.get(flag)
        reference = None
        report = {}
        try:
            for name in ("separate", "paired", "kernel"):
                path = paths["separate" if name == "separate" else "paired"]
                os.environ[flag] = "1" if name == "kernel" else "0"
                store = load_magi2_nf4_packed_state(
                    path, model(), blocksize=64, range_read_backend="staged",
                )["mlp.moe_mlp"]
                with store._packed_range_reader.reader:
                    store.set_expert_weight_access_policy(
                        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=min(groups, 4),
                    )

                    def step(store=store):
                        output = _SegmentedQuantizedExpertMlp.apply(rows, ends, store, "bmm", "bmm", "triton")
                        return output.detach(), torch.autograd.grad(output, rows, grad)[0]

                    actual = step()
                    if reference is None:
                        reference = actual
                    errors = {}
                    for key, result, baseline in zip(("output", "dx"), actual, reference, strict=True):
                        torch.testing.assert_close(result, baseline, atol=0.02, rtol=0.02)
                        errors[key] = (result.float() - baseline.float()).abs().max().item()
                    del actual
                    report[name] = {
                        "max_absolute_error": errors,
                        "shard_bytes": sum(p.stat().st_size for p in path.glob("*.safetensors")),
                        "forward_backward": _measure_operation(step, warmup=warmup, iterations=iterations, device=device),
                    }
        finally:
            if previous is None:
                os.environ.pop(flag, None)
            else:
                os.environ[flag] = previous
        return report


def benchmark_packed_expert_stream(
    device: torch.device,
    *,
    directory: Path,
    storage_label: str,
    backend: str,
    groups: int,
    inputs: int,
    hidden: int,
    tokens: int,
    warmup: int,
    iterations: int,
    prefetch_depth: int,
    compare_cache_bytes: int = 0,
    disks: tuple[str, ...] = (),
    calibration: dict | None = None,
) -> dict[str, object]:
    """Time synthetic MAGI-2 expert execution on the caller's storage volume."""
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
        GDS_STORAGE_ALIGNMENT_BYTES,
        save_safetensors_with_storage_alignment,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_trace import disk_read_delta, sample_disk_reads
    from mirai.core.models.magi2_preview.grouped_moe import _SegmentedQuantizedExpertMlp
    from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore

    if min(groups, inputs, hidden, iterations) < 1 or tokens < groups or warmup < 0:
        raise ValueError("Packed benchmark requires positive dimensions, tokens >= groups, and positive iterations.")
    if not 0 <= prefetch_depth <= 16:
        raise ValueError("Packed benchmark prefetch depth must be in [0, 16].")
    if backend == "gds" and device.type != "cuda":
        raise ValueError("The GDS packed-stream probe requires a CUDA device.")
    if calibration is not None:
        _window_candidates(calibration, groups)
        if compare_cache_bytes or disks:
            raise ValueError("Run window calibration separately from cache comparisons and disk counters.")
    if type(compare_cache_bytes) is not int or compare_cache_bytes < 0:
        raise ValueError("Packed comparison cache size must be a nonnegative byte count.")
    shard = directory / "synthetic-experts.safetensors"
    source = Magi2PackedExpertStore(num_groups=groups, blocksize=64, quant_format="fp8")
    generator = torch.Generator().manual_seed(19)
    for key, shape in (("W_gate", (inputs, hidden)), ("W_up", (inputs, hidden)), ("W_down", (hidden, inputs))):
        weights = torch.randn((groups, *shape), generator=generator).mul_(0.02)
        source.quantize_dense(key, weights)
    del weights
    payload = source.payload_bytes()
    if compare_cache_bytes >= payload:
        raise ValueError(f"Limited cache must be smaller than the full packed payload ({payload} bytes).")
    directory.mkdir()
    save_safetensors_with_storage_alignment(
        save_file, dict(source.named_buffers()), shard, metadata=None,
        alignment_bytes=GDS_STORAGE_ALIGNMENT_BYTES if backend != "staged" else 0,
    )
    source.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=1)

    cuda = device.type == "cuda"
    stream = torch.cuda.current_stream(device) if cuda else None

    def mark():
        if stream is None:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def seconds(start, end):
        return end - start if stream is None else start.elapsed_time(end) / 1000

    class TimedReader(StreamingPackedTensorMapping):
        @contextmanager
        def borrow_packed_fields(self, keys, indices, **kwargs):
            started = mark() if recording else None
            with super().borrow_packed_fields(keys, indices, **kwargs) as fields:
                if started is not None:
                    demand_intervals.append((started, mark()))
                yield fields

    demand_intervals = []
    recording = False
    reference = {}

    def measure(reader):
        nonlocal recording
        training_rows = rows.detach().requires_grad_(True)
        grad = torch.ones_like(rows)

        def execute(active_rows):
            return _SegmentedQuantizedExpertMlp.apply(active_rows, boundaries, source, "bmm", "bmm", "torch")

        def inference():
            with torch.no_grad():
                return execute(rows)

        def forward_backward():
            return torch.autograd.grad(execute(training_rows), training_rows, grad)[0]

        phases = {}
        for name, operation in (("inference", inference), ("forward_backward", forward_backward)):
            recording = False
            if compare_cache_bytes:
                # The reader is shared across phases, so only inference starts with an empty cache.
                if stream is not None:
                    stream.synchronize()
                initial = mark()
                result = operation()
                done = mark()
                if stream is not None:
                    done.synchronize()
                first_ms = seconds(initial, done) * 1000
                if reader is None:
                    reference[name] = result.detach().cpu()
                else:
                    torch.testing.assert_close(result.cpu(), reference[name], rtol=0, atol=0)
                del result
            for _ in range(warmup):
                operation()
            if stream is not None:
                stream.synchronize()
            before = reader.snapshot() if reader is not None else {}
            disk_before = sample_disk_reads(disks) if disks else None
            elapsed = []
            demand = 0.0
            recording = True
            for step in range(iterations):
                demand_intervals.clear()
                started = mark()
                result = operation()
                finished = mark()
                if stream is not None:
                    finished.synchronize()
                elapsed.append(seconds(started, finished))
                demand += sum(seconds(start, end) for start, end in demand_intervals)
                if not compare_cache_bytes or step + 1 < iterations:
                    del result
            after = reader.snapshot() if reader is not None else {}
            disk_after = sample_disk_reads(disks) if disks else None
            compute = max(0.0, sum(elapsed) - demand)
            counters = (
                "cache_hits", "cache_misses", "cache_hit_bytes", "cache_evicted_bytes", "storage_read_bytes",
                "read_seconds", "read_ops", "read_bytes", "direct_io_read_bytes",
                "direct_io_overread_bytes", "h2d_bytes", "prefetch_wait_seconds",
                "prefetch_submitted", "prefetch_consumed", "prefetch_misses", "prefetch_rejected",
                "gds_read_ops", "gds_async_read_ops", "gds_read_bytes", "gds_overread_bytes",
            )
            phases[name] = {
                "latency": _summarize_latency([value * 1000 for value in elapsed]),
                "packed_demand_seconds": demand,
                "estimated_block_compute_seconds": compute,
                "stall_ratio": demand / compute if compute > 0 else None,
                "reader_delta": {key: after[key] - before[key] for key in counters if key in after},
            }
            if disks:
                phases[name]["system_disk_read_bytes"] = disk_read_delta(disk_before, disk_after)
            if compare_cache_bytes:
                phases[name]["first_ms"] = first_ms
                torch.testing.assert_close(result.cpu(), reference[name], rtol=0, atol=0)
                del result
        recording = False
        return phases

    dtype = torch.bfloat16 if cuda else torch.float32
    rows = torch.randn(tokens, inputs, generator=generator).to(device=device, dtype=dtype)
    boundaries = ((torch.arange(1, groups + 1) * tokens) // groups).to(device=device, dtype=torch.int32)
    if calibration is not None:
        return {
            "backend": backend, "storage_label": storage_label, "device": str(device),
            "shape": {"groups": groups, "inputs": inputs, "hidden": hidden, "tokens": tokens},
            "calibration": _calibrate_packed_windows(
                calibration, source=source, shard=shard, backend=backend, rows=rows,
                boundaries=boundaries, warmup=warmup, iterations=iterations,
            ),
        }
    if compare_cache_bytes:
        source.to(device)
        resident = measure(None)
    reader = TimedReader(shard, backend=backend, prefetch_depth=prefetch_depth)
    try:
        source.bind_packed_range_reader(reader)
        phases = measure(reader)
        storage_fields = (
            "io_uring_mode", "io_uring_fixed_buffer_bytes",
            "gds_provider", "gds_libcufile_version", "gds_compatibility_mode",
            "gds_direct_shards", "gds_alignment_bytes",
        )
        storage_snapshot = reader.snapshot()
        report = {
            "storage_label": storage_label,
            "backend": backend,
            "device": torch.cuda.get_device_name(device) if cuda else str(device),
            "torch_version": str(torch.__version__),
            "shard_bytes": shard.stat().st_size,
            "shape": {"groups": groups, "inputs": inputs, "hidden": hidden, "tokens": tokens},
            "clock": "cuda_consumer_stream" if cuda else "host_wall",
            "prefetch_depth": prefetch_depth,
            "reader_configuration": {
                key: storage_snapshot[key] for key in storage_fields if key in storage_snapshot
            },
            "phases": phases,
        }
    finally:
        reader.close()
    if compare_cache_bytes:
        controls = {"resident": resident}
        host_backend = "staged" if backend == "gds" else backend
        cases = [("limited", compare_cache_bytes), ("ram", payload)]
        if backend == "gds":
            cases.insert(0, ("staged", 0))
        for label, budget in cases:
            reader = TimedReader(
                shard, backend=host_backend, prefetch_depth=prefetch_depth,
                cache_capacity_bytes=budget, cache_expert_slices=bool(budget),
            )
            try:
                source.bind_packed_range_reader(reader)
                controls[label] = measure(reader)
            finally:
                reader.close()
        report["comparison"] = {
            "host_backend": host_backend, "limited_cache_bytes": compare_cache_bytes,
            "full_cache_bytes": payload, "controls": controls,
            "critical_path": {
                name: _packed_critical_path(phase, controls["limited"][name], controls["ram"][name], resident[name])
                for name, phase in controls.get("staged", phases).items()
            },
        }
        if backend == "gds":
            report["comparison"]["gds_saving_ms"] = {
                name: controls["staged"][name]["latency"]["median_ms"] - phase["latency"]["median_ms"]
                for name, phase in phases.items()
            }
    return report


def _measure_operation(
    operation: Callable[[], torch.Tensor],
    *,
    warmup: int,
    iterations: int,
    device: torch.device,
) -> dict[str, object]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    host_before = current_resource_telemetry()
    with track_resource_peaks(sample_interval_seconds=0.02) as host_tracker:
        samples = _latency_samples_ms(
            operation, warmup=warmup, iterations=iterations
        )
    torch.cuda.synchronize(device)
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    host_after = current_resource_telemetry()
    host_peaks = host_tracker.snapshot()
    return {
        "latency": _summarize_latency(samples),
        "peak_cuda_allocated_bytes": peak_allocated,
        "incremental_peak_cuda_allocated_bytes": max(
            0, peak_allocated - allocated_before
        ),
        "process_rss_before_bytes": round(
            float(host_before["process_rss_mb"]) * 1024 * 1024
        ),
        "process_rss_after_bytes": round(
            float(host_after["process_rss_mb"]) * 1024 * 1024
        ),
        "process_peak_rss_bytes": round(
            float(host_peaks["tracked_process_peak_rss_mb"]) * 1024 * 1024
        ),
    }


def _projection_resources(compiled, device):
    """Report emitted load instructions and driver occupancy, outside timed calls."""
    import ctypes as ct
    import re
    import sys

    if compiled is None:
        return None
    metadata = compiled.metadata
    threads = 32 * metadata.num_warps
    shared = metadata.shared
    ptx = compiled.asm.get("ptx")
    active = None
    function = getattr(compiled, "function", None)
    if isinstance(function, int) and function:
        driver = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
        blocks = ct.c_int()
        with torch.cuda.device(device):
            status = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ct.byref(blocks), ct.c_void_p(function), threads, ct.c_size_t(shared),
            )
        if status:
            raise RuntimeError(f"CUDA occupancy query failed with driver status {status}.")
        active = blocks.value
    limit = torch.cuda.get_device_properties(device).max_threads_per_multi_processor
    return {
        "name": compiled.name, "threads": threads, "shared_bytes": shared,
        "registers_per_thread": compiled.n_regs, "spills": compiled.n_spills,
        "max_blocks_per_sm": active,
        "theoretical_occupancy": None if active is None else active * threads / limit,
        "cp_async_loads": len(re.findall(r"\bcp\.async\.(?:ca|cg)\.", ptx)) if ptx else None,
        "tma_loads": len(re.findall(r"\bcp\.async\.bulk\.tensor\.\w+\.shared\w*[^;\n]*\.global", ptx)) if ptx else None,
    }


def benchmark_routed_layouts(
    device, *, tokens, top_k, groups, k_size, n_size, warmup, iterations,
    distribution="quadratic_descending", counts=None,
):
    """Compare address modes including sorting and restoration at a fixed route histogram."""
    from mirai.core.moe.runtime.routed_gemm_autotune import (
        build_routed_gemm_environment_fingerprint,
        routing_distribution_statistics,
    )
    from mirai.core.moe.runtime.routed_gemm_triton import _regular_tma_support, triton_routed_grouped_mm
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy

    if min(tokens, top_k, groups, k_size, n_size, iterations) <= 0 or warmup < 0:
        raise ValueError("Invalid routed layout benchmark dimensions or iteration counts.")
    rows = tokens * top_k
    rng = torch.Generator().manual_seed(31)
    if counts is not None:
        if len(counts) != groups or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != rows:
            raise ValueError("Group counts must be nonnegative integers summing to tokens times top-k.")
        distribution = "provided"
        assignments = torch.repeat_interleave(torch.arange(groups), torch.tensor(counts))
        assignments = assignments[torch.randperm(rows, generator=rng)]
    elif distribution == "balanced":
        assignments = torch.arange(rows) % groups
    elif distribution == "quadratic_descending":
        assignments = torch.multinomial(torch.arange(groups, 0, -1, dtype=torch.float64).square(),
                                        rows, replacement=True, generator=rng)
    else:
        raise ValueError("Unknown routed layout distribution.")
    counts = torch.bincount(assignments, minlength=groups).tolist()
    ids = assignments.to(device)
    generator = torch.Generator(device=device).manual_seed(31)
    args = dict(device=device, dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(groups, k_size, n_size, **args)
    measures = dict(warmup=warmup, iterations=iterations, device=device)

    def layout():
        order = ids.argsort(stable=True)
        histogram = torch.zeros(groups, dtype=torch.int32, device=device)
        histogram.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        return order, histogram.cumsum(0, dtype=torch.int32)

    def restore(grouped, order):
        return torch.empty_like(grouped).index_copy_(0, order, grouped)

    # Reference grouping is independent of the device sort and prefix kernel.
    permutation = assignments.argsort(stable=True).to(device)

    def profile_phase(phase):
        w = weight if phase == "forward" else weight.transpose(1, 2)
        source = torch.randn(tokens if phase == "forward" else rows, w.shape[1], **args)
        positions = permutation // top_k if phase == "forward" else permutation
        sorted_source = source.index_select(0, positions)
        parts = sorted_source.split(counts)
        grouped = torch.cat([part @ w[i] for i, part in enumerate(parts) if part.numel()])
        expected = grouped.index_select(0, permutation.argsort())

        def project(mode, inspect_launch=None):
            order, ends = layout()
            take = order // top_k if phase == "forward" else order
            indirect = mode == "gather"
            inputs = source if indirect else source.index_select(0, take)
            result = triton_routed_grouped_mm(
                inputs, w, ends, output_rows=rows, role=phase, top_k=top_k,
                gather_rows=take if indirect else None,
                scatter_rows=order if mode == "scatter" else None,
                inspect_launch=inspect_launch,
            )
            return result if mode == "scatter" else restore(result, order)

        comparisons = []
        architectures = ["indexed", "distribution", "persistent"]
        supported, reason = _regular_tma_support(sorted_source, w, gather=False, scatter=False, role=phase)
        if supported:
            architectures.append("tma_regular")
        for architecture in architectures:
            policy = MoEOptimizationPolicy(moe_routed_gemm="triton", moe_routed_gemm_architecture=architecture)
            with active_moe_optimization_policy(policy):
                modes = ("materialized",) if architecture == "tma_regular" else ("materialized", "gather", "scatter")
                for mode in modes:
                    def run(mode=mode):
                        return project(mode)

                    launches = []
                    actual = project(mode, launches.append)
                    resources = _projection_resources(launches.pop(), device)
                    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
                    max_error = (actual.float() - expected.float()).abs().max().item()
                    del actual
                    report = _measure_operation(run, **measures)
                    comparisons.append({
                        "architecture": architecture, "addressing": mode,
                        "kernel": resources,
                        "max_absolute_error": max_error,
                        "explicit_gather_bytes": 0 if mode == "gather" else sorted_source.nbytes,
                        "explicit_restore_bytes": 0 if mode == "scatter" else grouped.nbytes,
                        "measurement": report,
                    })
        def movement(operation, size):
            report = _measure_operation(operation, **measures)
            ms = report["latency"]["median_ms"]
            return {**report, "logical_read_write_bytes": 2 * size,
                    "logical_gb_per_second": 2 * size / (ms * 1e6) if ms else None}

        return {
            "weight_stride": list(w.stride()), "input_stride": list(source.stride()),
            "tma_support": reason,
            "input_width": w.shape[1], "output_width": w.shape[2],
            "gather": movement(lambda: source.index_select(0, positions), sorted_source.nbytes),
            "restore": movement(lambda: restore(grouped, permutation), grouped.nbytes),
            "comparisons": comparisons,
        }

    phases = {phase: profile_phase(phase) for phase in ("forward", "dx")}
    fingerprint = build_routed_gemm_environment_fingerprint(weight, kernel_abi_fingerprint="routed-layouts-v1")
    return {
        "schema": "mirai.routed_layouts.v1", "environment": fingerprint.to_dict(),
        "tokens": tokens, "top_k": top_k, "seed": 31, "distribution": distribution,
        "counts": counts, "empty": counts.count(0), "narrow": sum(0 < n <= 16 for n in counts),
        "medium": sum(16 < n <= 64 for n in counts), "large": sum(n > 64 for n in counts),
        "routing": routing_distribution_statistics(counts),
        "sort_and_prefix": _measure_operation(layout, **measures), "phases": phases,
    }


def benchmark_routed_gemm(
    device: torch.device,
    *,
    tokens: int,
    top_k: int,
    groups: int,
    k_size: int,
    n_size: int,
    warmup: int,
    iterations: int,
    cache_path: Path | None,
    distribution: str = "quadratic_descending",
) -> dict[str, object]:
    """Measure a deterministic routed projection and its reference."""

    from mirai.core.moe.runtime.routed_gemm import (
        RoutedFusionSpec,
        RoutedGroupLayout,
        routed_gemm_reference,
    )
    from mirai.core.moe.runtime.routed_gemm_autotune import (
        build_routed_gemm_environment_fingerprint,
        routing_distribution_statistics,
    )
    from mirai.core.moe.runtime.routed_gemm_triton import triton_routed_grouped_mm

    if min(tokens, top_k, groups, k_size, n_size, iterations) <= 0 or warmup < 0:
        raise ValueError("routed GEMM benchmark dimensions and iterations must be positive")
    generator = torch.Generator(device="cpu").manual_seed(31)
    if distribution == "balanced":
        assigned_experts = torch.arange(tokens * top_k, dtype=torch.int64) % groups
    elif distribution == "quadratic_descending":
        probabilities = torch.arange(groups, 0, -1, dtype=torch.float64).square()
        assigned_experts = torch.multinomial(
            probabilities,
            tokens * top_k,
            replacement=True,
            generator=generator,
        )
    else:
        raise ValueError("routed GEMM benchmark distribution must be balanced or quadratic_descending")
    assignment_rows = torch.argsort(assigned_experts, stable=True).to(
        device=device, dtype=torch.int64
    )
    counts_cpu = torch.bincount(assigned_experts, minlength=groups)
    boundaries = counts_cpu.cumsum(0).to(device=device, dtype=torch.int32)
    gather_rows = torch.div(assignment_rows, top_k, rounding_mode="floor")
    activation = torch.randn(
        tokens, k_size, device=device, dtype=torch.bfloat16
    )
    weight = torch.randn(
        groups, k_size, n_size, device=device, dtype=torch.bfloat16
    )
    layout = RoutedGroupLayout(
        boundaries=boundaries,
        assignment_rows=assignment_rows,
        token_count=tokens,
        top_k=top_k,
        group_count=groups,
    )

    def reference() -> torch.Tensor:
        return routed_gemm_reference(
            activation, weight, layout, RoutedFusionSpec(gather_tokens=True)
        )

    def candidate() -> torch.Tensor:
        return triton_routed_grouped_mm(
            activation,
            weight,
            boundaries,
            gather_rows=gather_rows,
            output_rows=tokens * top_k,
            role="forward",
            top_k=top_k,
        )

    expected = reference()
    actual = candidate()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    absolute_error = (actual.float() - expected.float()).abs()
    denominator = expected.float().abs().clamp_min(1e-6)
    parity = {
        "passed": True,
        "rtol": 0.02,
        "atol": 0.02,
        "max_absolute_error": float(absolute_error.max().item()),
        "max_relative_error": float((absolute_error / denominator).max().item()),
    }
    del actual, expected, absolute_error, denominator

    environment = build_routed_gemm_environment_fingerprint(
        activation, kernel_abi_fingerprint="routed-grouped-mm-v2"
    )
    cache_bytes_before = _path_size_bytes(cache_path)
    reference_measurement = _measure_operation(
        reference,
        warmup=warmup,
        iterations=iterations,
        device=device,
    )
    candidate_measurement = _measure_operation(
        candidate,
        warmup=warmup,
        iterations=iterations,
        device=device,
    )
    return {
        "schema": "mirai.routed_gemm_benchmark.v1",
        "environment": environment.to_dict(),
        "shape": {
            "tokens": tokens,
            "top_k": top_k,
            "routed_rows": tokens * top_k,
            "groups": groups,
            "k_size": k_size,
            "n_size": n_size,
            "dtype": str(activation.dtype).removeprefix("torch."),
        },
        "routing": {
            "seed": 31,
            "distribution": distribution,
            "counts": [int(value) for value in counts_cpu.tolist()],
            **routing_distribution_statistics(counts_cpu.tolist()),
        },
        "protocol": {
            "warmup_iterations": warmup,
            "measured_iterations": iterations,
            "synchronized_per_sample": True,
            "operation": "gathered_grouped_forward",
        },
        "reference": reference_measurement,
        "candidate": candidate_measurement,
        "parity": parity,
        "persistent_cache": {
            "path_configured": cache_path is not None,
            "bytes_before": cache_bytes_before,
            "bytes_after": _path_size_bytes(cache_path),
        },
    }


def benchmark_managed_pages(device, *, size_bytes, warmup, iterations):
    """Compare CPU-written bytes consumed once on the current GPU stream.

    Includes host-to-device prefetch or copy and the first GPU read. CPU
    repopulation and byte checks are outside the measured interval.
    """
    import ctypes as ct
    import sys
    from types import SimpleNamespace

    if not 0 < size_bytes <= 2**30 or iterations <= 0 or warmup < 0:
        raise ValueError("Managed probe needs 1..2^30 bytes and positive iterations.")
    driver = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")

    def check(fn, *args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{fn.__name__} failed with driver status {status}.")

    def attribute(index):
        result = ct.c_int()
        check(driver.cuDeviceGetAttribute, ct.byref(result), index, device_id)
        return bool(result.value)

    with torch.cuda.device(device):
        stream = torch.cuda.current_stream()
        device_id = torch.cuda.current_device()
        if not attribute(83):  # CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY
            return {"supported": False}
        can_prefetch = attribute(89) and hasattr(driver, "cuMemPrefetchAsync")
        target = torch.empty(size_bytes, dtype=torch.uint8, device=device)
        output = torch.empty_like(target)
        pinned = torch.empty(size_bytes, dtype=torch.uint8, pin_memory=True)
        ptr = ct.c_uint64()
        size = ct.c_size_t(size_bytes)
        check(driver.cuMemAllocManaged, ct.byref(ptr), size, 1)
        try:
            exported = SimpleNamespace(__cuda_array_interface__={
                "version": 3, "typestr": "|u1", "shape": (size_bytes,),
                "data": (ptr.value, False), "strides": None,
            })
            managed = torch.as_tensor(exported, device=device)
            if managed.data_ptr() != ptr.value:
                raise RuntimeError("Managed probe requires a zero-copy import.")
            report = {"supported": True, "bytes": size_bytes, "prefetch_supported": can_prefetch}
            modes = ["pinned", "managed"]
            if can_prefetch:
                modes.append("prefetch")
            for mode in modes:
                samples = []
                for i in range(warmup + iterations):
                    # Basic managed memory forbids CPU access during any GPU work.
                    torch.cuda.synchronize(device)
                    value = (i + 11) % 256
                    ct.memset(pinned.data_ptr() if mode == "pinned" else ptr.value, value, size_bytes)
                    start = time.perf_counter_ns()
                    if mode == "pinned":
                        target.copy_(pinned, non_blocking=True)
                    elif mode == "prefetch":
                        check(driver.cuMemPrefetchAsync, ptr, size, device_id, ct.c_void_p(stream.cuda_stream))
                    torch.bitwise_not(target if mode == "pinned" else managed, out=output)
                    stream.synchronize()
                    elapsed = time.perf_counter_ns() - start
                    if not torch.all(output == 255 - value).item():
                        raise AssertionError(f"Incorrect bytes for {mode}.")
                    if i >= warmup:
                        samples.append(elapsed / 1e6)
                report[mode] = _summarize_latency(samples)
            return report
        finally:
            try:
                stream.synchronize()
            finally:
                check(driver.cuMemFree_v2, ptr)


def benchmark_expert_h2d(
    device: torch.device,
    *,
    expert_bytes: int,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    """Measure the actual pinned-host transfer used by expert streaming."""

    if expert_bytes <= 0 or warmup < 0 or iterations <= 0:
        raise ValueError("expert H2D benchmark sizes and iterations must be positive")
    elements = (int(expert_bytes) + 1) // 2
    source = torch.empty(elements, dtype=torch.bfloat16, pin_memory=True)
    destination = torch.empty(elements, dtype=torch.bfloat16, device=device)
    moved_bytes = int(source.numel() * source.element_size())
    samples = _latency_samples_ms(
        lambda: destination.copy_(source, non_blocking=True),
        warmup=warmup,
        iterations=iterations,
    )
    latency = _summarize_latency(samples)
    gib_per_second = (moved_bytes / float(1024**3)) / (
        float(latency["median_ms"]) / 1000.0
    )
    return {
        "bytes_per_transfer": moved_bytes,
        "latency": latency,
        "gib_per_second": gib_per_second,
        "pinned_source": bool(source.is_pinned()),
    }


def emit_expert_transfer_profile(
    *,
    output: Path,
    device: torch.device,
    expert_format: str,
    expert_bytes: int,
    working_set_experts: int,
    cache_budget_gib: float,
    h2d: dict[str, object],
    routed_gemm: dict[str, object],
    minimum_probe_ratio: float = 0.0,
    volume_path: Path | None = None,
) -> dict[str, object]:
    """Derive and atomically persist a profile from measured probe results."""

    from mirai.core.moe.runtime.expert_transfer_profile import (
        build_expert_transfer_profile,
        save_expert_transfer_profile,
    )

    shape = routed_gemm["shape"]
    candidate = routed_gemm["candidate"]
    weight_bytes = int(shape["groups"]) * int(shape["k_size"]) * int(shape["n_size"]) * 2
    compute_seconds = float(candidate["latency"]["median_ms"]) / 1000.0
    compute_gib_per_second = (weight_bytes / float(1024**3)) / compute_seconds
    capability = torch.cuda.get_device_capability(device)
    protocol = {
        "schema": "mirai.expert_transfer_benchmark.v1",
        "h2d": h2d,
        "routed_gemm": routed_gemm,
        "device_index": device.index,
    }
    profile = build_expert_transfer_profile(
        gpu_name=torch.cuda.get_device_name(device),
        compute_capability=f"{capability[0]}.{capability[1]}",
        expert_format=expert_format,
        expert_bytes=expert_bytes,
        working_set_experts=working_set_experts,
        cache_budget_gib=cache_budget_gib,
        h2d_gib_per_second=float(h2d["gib_per_second"]),
        routed_compute_gib_per_second=compute_gib_per_second,
        benchmark_protocol=protocol,
        checked_device=device if minimum_probe_ratio else None,
        minimum_probe_ratio=minimum_probe_ratio, volume_path=volume_path,
    )
    save_expert_transfer_profile(output, profile)
    return {"path": str(output), "profile": profile.to_dict(), "protocol": protocol}


def run_probe(device: torch.device) -> dict[str, float | int | bool]:
    torch.manual_seed(19)

    weight = torch.randn(64, 64, device=device, dtype=torch.bfloat16)
    sparse_state = prune_to_2_4(weight)
    inputs = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    dense_output = sparse_2_4_linear(inputs, sparse_state, backend="reference")
    sparse_output = sparse_2_4_linear(inputs, sparse_state, backend="cuda")
    torch.testing.assert_close(sparse_output, dense_output, rtol=0.02, atol=0.02)

    mixed = MixedPrecisionGroupedExperts(
        _DenseExperts(experts=2, width=64, device=device),
        formats=("int8", "mxfp4"),
    )
    tokens = torch.randn(16, 64, device=device, requires_grad=True)
    scores = torch.softmax(torch.randn(16, 2, device=device), dim=-1).requires_grad_(True)
    indices = torch.tensor([[0, 1]] * 16, device=device)
    mixed_output = mixed.run_direct_routed(tokens, scores, indices)
    mixed_output.float().square().mean().backward()
    if tokens.grad is None or scores.grad is None:
        raise AssertionError("Mixed-precision routed execution lost trainable gradients.")

    compression = LowRankActivationCompression(rank=8, min_bytes=0, seed=23)
    low_rank = (
        torch.randn(1024, 8, device=device)
        @ torch.randn(8, 512, device=device)
    ).requires_grad_(True)
    projection = (
        torch.randn(512, 8, device=device)
        @ torch.randn(8, 128, device=device)
    ).requires_grad_(True)
    reference_low_rank = low_rank.detach().clone().requires_grad_(True)
    reference_projection = projection.detach().clone().requires_grad_(True)
    reference_loss = (reference_low_rank @ reference_projection).square().mean()
    reference_loss.backward()
    with compression.context():
        loss = (low_rank @ projection).square().mean()
    loss.backward()
    if compression.compressed_tensors <= 0:
        raise AssertionError("Activation compression did not claim an eligible tensor.")
    if compression.stored_bytes >= compression.original_bytes:
        raise AssertionError("Activation compression did not reduce saved storage.")
    torch.testing.assert_close(loss, reference_loss, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(
        low_rank.grad, reference_low_rank.grad, rtol=3e-2, atol=3e-3
    )
    torch.testing.assert_close(
        projection.grad, reference_projection.grad, rtol=3e-2, atol=3e-3
    )

    return {
        "structured_2_4_parity": True,
        "mixed_precision_gradients": True,
        "activation_compressed_tensors": int(compression.compressed_tensors),
        "activation_original_bytes": int(compression.original_bytes),
        "activation_stored_bytes": int(compression.stored_bytes),
        "activation_storage_ratio": float(
            compression.stored_bytes / compression.original_bytes
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-gate-up-dir", type=Path,
                        help="New directory for matched synthetic NF4 separate, paired and fused runs.")
    parser.add_argument("--benchmark-managed-bytes", type=int,
                        help="Standalone pinned vs managed first-read comparison, in bytes.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--packed-stream-probe-dir", type=Path)
    parser.add_argument("--packed-stream-calibration", type=Path,
                        help="JSON grid for fixed-accumulation window, segment and prefetch calibration.")
    parser.add_argument("--packed-stream-disk", action="append", default=[],
                        help="System disk name from psutil for read counters. Repeat for multiple devices.")
    parser.add_argument("--packed-stream-storage-label", default="unspecified")
    parser.add_argument("--packed-stream-backend", choices=("staged", "direct_io", "io_uring", "gds"), default="staged")
    parser.add_argument("--packed-stream-prefetch-depth", type=int, default=2)
    parser.add_argument("--packed-stream-compare-cache-bytes", type=int, default=0,
                        help="Positive partial cache budget enables matched resident, partial and full RAM controls.")
    parser.add_argument("--routed-gemm-warmup-cache", type=Path)
    parser.add_argument("--benchmark-routed-gemm", action="store_true")
    parser.add_argument("--benchmark-routed-layouts", action="store_true")
    parser.add_argument("--benchmark-group-counts", type=int, nargs="+")
    parser.add_argument("--benchmark-tokens", type=int, default=1024)
    parser.add_argument("--benchmark-top-k", type=int, default=2)
    parser.add_argument("--benchmark-groups", type=int, default=8)
    parser.add_argument("--benchmark-k", type=int, default=1024)
    parser.add_argument("--benchmark-n", type=int, default=2048)
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--benchmark-iterations", type=int, default=50)
    parser.add_argument("--expert-transfer-profile-out", type=Path)
    parser.add_argument("--expert-minimum-probe-ratio", type=float, default=0.0,
                        help="Require this fraction of calibrated pinned H2D throughput at placement (0 disables).")
    parser.add_argument("--expert-packed-path", type=Path, help="Bind a checked profile to this packed artifact layout and volume.")
    parser.add_argument("--expert-format", default="int8")
    parser.add_argument("--expert-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--expert-working-set", type=int, default=32)
    parser.add_argument("--expert-cache-budget-gib", type=float, default=2.0)
    parser.add_argument(
        "--benchmark-routing-distribution",
        choices=("balanced", "quadratic_descending"),
        default="quadratic_descending",
    )
    args = parser.parse_args()
    if args.benchmark_gate_up_dir is not None and (
        args.benchmark_managed_bytes is not None or args.packed_stream_probe_dir is not None
        or args.benchmark_routed_layouts or args.benchmark_routed_gemm
        or args.expert_transfer_profile_out or args.routed_gemm_warmup_cache
    ):
        parser.error("Run the gate/up comparison separately.")
    if args.benchmark_managed_bytes is not None and (
        args.packed_stream_probe_dir is not None or args.benchmark_routed_layouts
        or args.benchmark_routed_gemm or args.expert_transfer_profile_out or args.routed_gemm_warmup_cache
    ):
        parser.error("Run the managed memory comparison separately.")
    if args.benchmark_group_counts is not None and not args.benchmark_routed_layouts:
        parser.error("--benchmark-group-counts requires --benchmark-routed-layouts")
    if args.benchmark_routed_layouts and args.packed_stream_probe_dir is not None:
        parser.error("Run the routed layout and packed stream probes separately.")
    if args.packed_stream_calibration is not None and args.packed_stream_probe_dir is None:
        parser.error("--packed-stream-calibration requires --packed-stream-probe-dir")
    if args.packed_stream_disk and args.packed_stream_probe_dir is None:
        parser.error("--packed-stream-disk requires --packed-stream-probe-dir")
    if args.packed_stream_compare_cache_bytes and args.packed_stream_probe_dir is None:
        parser.error("--packed-stream-compare-cache-bytes requires --packed-stream-probe-dir")
    if not 0 <= args.expert_minimum_probe_ratio <= 1:
        parser.error("--expert-minimum-probe-ratio must be in [0, 1]")
    if args.expert_packed_path and not args.expert_minimum_probe_ratio:
        parser.error("--expert-packed-path requires a positive --expert-minimum-probe-ratio")
    if args.packed_stream_probe_dir is not None and args.expert_transfer_profile_out is not None:
        parser.error("Run the packed stream probe separately from transfer profile generation.")
    if args.expert_minimum_probe_ratio and not args.expert_transfer_profile_out:
        parser.error("--expert-minimum-probe-ratio requires --expert-transfer-profile-out")
    device = torch.device(args.device)
    if args.packed_stream_probe_dir is not None:
        calibration = None
        if args.packed_stream_calibration is not None:
            calibration = json.loads(args.packed_stream_calibration.read_text(encoding="utf-8"))
            _window_candidates(calibration, args.benchmark_groups)

        def packed_probe():
            return benchmark_packed_expert_stream(
                device, directory=args.packed_stream_probe_dir,
                storage_label=args.packed_stream_storage_label, backend=args.packed_stream_backend,
                groups=args.benchmark_groups, inputs=args.benchmark_k, hidden=args.benchmark_n,
                tokens=args.benchmark_tokens, warmup=args.benchmark_warmup,
                iterations=args.benchmark_iterations, prefetch_depth=args.packed_stream_prefetch_depth,
                compare_cache_bytes=args.packed_stream_compare_cache_bytes,
                disks=tuple(args.packed_stream_disk),
                calibration=calibration,
            )

        if device.type == "cpu":
            report = packed_probe()
        elif device.type == "cuda" and torch.cuda.is_available():
            with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
                report = packed_probe()
        else:
            parser.error("Packed stream probe requires CPU or an explicitly leased CUDA device.")
        print(json.dumps({"packed_stream_benchmark": report}, indent=2, sort_keys=True))
        return 0
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This probe requires an explicitly leased CUDA device.")
    with acquire_gpu_lease(
        lock_path=resolve_lease_lock_path(Path.cwd()),
        timeout_seconds=0.0,
    ):
        if args.benchmark_gate_up_dir is not None:
            comparison = benchmark_gate_up(
                device, directory=args.benchmark_gate_up_dir, groups=args.benchmark_groups,
                inputs=args.benchmark_k, hidden=args.benchmark_n, tokens=args.benchmark_tokens,
                warmup=args.benchmark_warmup, iterations=args.benchmark_iterations,
            )
            print(json.dumps({"gate_up": comparison}, indent=2, sort_keys=True))
            return 0
        if args.benchmark_managed_bytes is not None:
            comparison = benchmark_managed_pages(device, size_bytes=args.benchmark_managed_bytes,
                                                 warmup=args.benchmark_warmup, iterations=args.benchmark_iterations)
            print(json.dumps({"managed_pages": comparison}, indent=2, sort_keys=True))
            return 0
        layout_only = args.benchmark_routed_layouts and not (
            args.routed_gemm_warmup_cache or args.benchmark_routed_gemm or args.expert_transfer_profile_out
        )
        report = {} if layout_only else run_probe(device)
        if args.benchmark_routed_layouts:
            with torch.cuda.device(device):
                report["routed_layouts"] = benchmark_routed_layouts(
                    device, tokens=args.benchmark_tokens, top_k=args.benchmark_top_k,
                    groups=args.benchmark_groups, k_size=args.benchmark_k, n_size=args.benchmark_n,
                    warmup=args.benchmark_warmup, iterations=args.benchmark_iterations,
                    counts=args.benchmark_group_counts, distribution=args.benchmark_routing_distribution,
                )
        if args.routed_gemm_warmup_cache is not None:
            report.update(warmup_routed_gemm(device, args.routed_gemm_warmup_cache))
        routed_gemm_report = None
        if args.benchmark_routed_gemm or args.expert_transfer_profile_out is not None:
            routed_gemm_report = benchmark_routed_gemm(
                device,
                tokens=args.benchmark_tokens,
                top_k=args.benchmark_top_k,
                groups=args.benchmark_groups,
                k_size=args.benchmark_k,
                n_size=args.benchmark_n,
                warmup=args.benchmark_warmup,
                iterations=args.benchmark_iterations,
                cache_path=args.routed_gemm_warmup_cache,
                distribution=args.benchmark_routing_distribution,
            )
            report["routed_gemm_benchmark"] = routed_gemm_report
        if args.expert_transfer_profile_out is not None:
            h2d = benchmark_expert_h2d(
                device, expert_bytes=args.expert_bytes,
                warmup=args.benchmark_warmup, iterations=args.benchmark_iterations,
            )
            report["expert_transfer"] = emit_expert_transfer_profile(
                output=args.expert_transfer_profile_out,
                minimum_probe_ratio=args.expert_minimum_probe_ratio, volume_path=args.expert_packed_path,
                device=device,
                expert_format=args.expert_format,
                expert_bytes=args.expert_bytes,
                working_set_experts=args.expert_working_set,
                cache_budget_gib=args.expert_cache_budget_gib,
                h2d=h2d,
                routed_gemm=routed_gemm_report,
            )
        torch.cuda.synchronize(device)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
