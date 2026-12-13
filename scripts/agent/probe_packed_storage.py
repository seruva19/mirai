"""Read-only, bounded storage sweep over one existing packed safetensors shard."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path

from mirai.core.models.compressed_weights.packed.packed_stream_io import (
    DirectPackedShardReader,
    IoUringPackedShardReader,
    PackedShardReader,
    buffer_address,
)
from mirai.core.models.compressed_weights.packed.packed_stream_layout import load_packed_regions

_MIB = 1 << 20


def _positive(values, maximum):
    if not isinstance(values, list) or not values or any(
        type(n) is not int or not 1 <= n <= maximum for n in values
    ):
        raise ValueError(f"Expected a nonempty integer list in [1, {maximum}].")
    return values


def _cases(path, plan):
    size = path.stat().st_size
    sample = _positive([plan.get("sample_mib", 128)], 16384)[0] * _MIB
    for kib in _positive(plan.get("blocks_kib", [64 << i for i in range(10)]), 32768):
        block = kib * 1024
        slots = size // block
        if not slots:
            yield {"kind": "block", "block_bytes": block}, [], 0
            continue
        count = math.ceil(sample / block)
        if count > 262144:
            raise ValueError("Limit each storage case to 262144 requests.")
        rng = random.Random(31)
        for pattern in ("sequential", "sparse"):
            starts = range(count) if pattern == "sequential" else (rng.randrange(slots) for _ in range(count))
            requests = [(i % slots * block, block) for i in starts]
            yield {"kind": pattern, "block_bytes": block}, requests, count * block

    if "trace" in plan:
        requests = []
        for pair in plan["trace"]:
            if (not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
                    or pair[0] < 0 or pair[1] <= 0 or sum(pair) > size):
                raise ValueError("Trace entries must be in-shard [offset, length] pairs.")
            requests.append(tuple(pair))
        if not requests:
            raise ValueError("Empty storage trace.")
        yield {"kind": "trace"}, requests, sum(n for _, n in requests)

    if "fields" in plan:
        regions, _ = load_packed_regions(path)
        fields = plan["fields"]
        if not isinstance(fields, list) or not fields or any(k not in regions for k in fields):
            raise ValueError("Specify packed tensor names in this shard.")
        indices = plan.get("expert_ids")
        if not isinstance(indices, list) or not indices:
            raise ValueError("Specify nonempty expert_ids with fields.")
        for key in fields:
            region = regions[key]
            if not region.shape or not region.nbytes or any(
                type(i) is not int or not 0 <= i < region.shape[0] for i in indices
            ):
                raise ValueError("Expert IDs must index the first axis of every selected field.")
            rows = region.shape[0]
            stride = region.nbytes // rows
            for span in _positive(plan.get("spans", [4, 8, 16]), 65536):
                # Fetch each touched physical group once, preserving first use.
                starts = dict.fromkeys(i // span * span for i in indices)
                requests = [(region.offset + i * stride, min(span, rows - i) * stride) for i in starts]
                yield {"kind": "experts", "field": key, "span": span, "row_bytes": stride}, requests, len(set(indices)) * stride


class _MeasuredRing(IoUringPackedShardReader):
    fixed_wave_bytes = 0

    def _read_waves(self, windows, priority, *, use_fixed):
        before = self.read_bytes
        super()._read_waves(windows, priority, use_fixed=use_fixed)
        if use_fixed:
            self.fixed_wave_bytes += self.read_bytes - before


def _destination(capacity):
    # Keep exported buffers valid even if an exception retains a worker view.
    raw = memoryview(bytearray(capacity + 4095))
    start = -buffer_address(raw) % 4096
    return raw[start:start + capacity]


def _open_reader(path, mode):
    if mode == "direct_io":
        return DirectPackedShardReader(path, zero_copy_reads=True)
    if mode == "io_uring":
        # Direct-to-output reads bypass registered slots on aligned requests.
        return _MeasuredRing(path, zero_copy_reads=False)
    if mode not in {"staged", "sequential", "willneed"}:
        raise ValueError(f"Unknown storage mode {mode!r}.")
    reader = PackedShardReader(path)
    try:
        if mode != "staged":
            if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_WILLNEED"):
                raise RuntimeError("The selected buffered advice requires POSIX fadvise.")
            advice = os.POSIX_FADV_SEQUENTIAL if mode == "sequential" else os.POSIX_FADV_NORMAL
            os.posix_fadvise(reader.file.fileno(), 0, 0, advice)
        return reader
    except BaseException:
        reader.close()
        raise


def _run_cell(path, mode, requests, useful, depth, rounds, warmup, cap):
    if not requests:
        return {"skipped": "block exceeds shard size"}
    width = min(depth, len(requests))
    capacity = max(n for _, n in requests)
    if width * capacity > cap:
        return {"skipped": "destination byte limit", "required_bytes": width * capacity}
    with ExitStack() as stack:
        def open_reader():
            reader = _open_reader(path, mode)
            stack.callback(reader.close)
            return reader

        reader = open_reader()
        windows = getattr(reader, "_windows_file", None)
        parallel = mode != "io_uring" and windows is None and width > 1
        readers = [reader]
        if parallel and not hasattr(os, "preadv"):
            readers.extend(open_reader() for _ in range(width - 1))
        buffers = [stack.enter_context(_destination(capacity)) for _ in range(width)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=width)) if parallel else None
        check = stack.enter_context(path.open("rb", buffering=0))

        def run(verify):
            samples = []
            for start in range(0, len(requests), width):
                wave = requests[start:start + width]
                batch = [(buffers[i][:n], off) for i, (off, n) in enumerate(wave)]
                try:
                    begin = time.perf_counter_ns()
                    if mode == "willneed":
                        for off, n in requests[start + width:start + 2 * width]:
                            os.posix_fadvise(reader.file.fileno(), off, n, os.POSIX_FADV_WILLNEED)
                    if pool is None:
                        counts = reader.readinto_batch(batch)
                        if len(counts) != len(batch):
                            raise EOFError("Incomplete packed storage wave.")
                    else:
                        futures = []
                        try:
                            for i, (buf, off) in enumerate(batch):
                                futures.append(pool.submit(readers[i % len(readers)].readinto, buf, off))
                        finally:
                            wait(futures)
                        for future in futures:
                            future.result()
                    samples.append(time.perf_counter_ns() - begin)
                    if verify:
                        for buf, off in batch:
                            check.seek(off)
                            for pos in range(0, len(buf), _MIB):
                                chunk = buf[pos:pos + _MIB]
                                try:
                                    if chunk != check.read(len(chunk)):
                                        raise ValueError("Packed storage probe byte mismatch.")
                                finally:
                                    chunk.release()
                finally:
                    for buf, _ in batch:
                        buf.release()
            return samples

        for _ in range(warmup):
            run(False)
        initial = sum(r.read_bytes for r in readers)
        initial_fixed = getattr(reader, "fixed_wave_bytes", 0)
        start = time.perf_counter_ns()
        samples = [elapsed for _ in range(rounds) for elapsed in run(False)]
        elapsed_ns = time.perf_counter_ns() - start
        read = sum(r.read_bytes for r in readers) - initial
        fixed = getattr(reader, "fixed_wave_bytes", 0) - initial_fixed
        if mode == "io_uring" and reader.mode in reader._FIXED_MODES | reader._ROLLING_MODES:
            fixed = read
        run(True)
        samples.sort()
        requested = sum(n for _, n in requests) * rounds
        return {
            "mode": getattr(reader, "mode", mode),
            "registered_bytes": getattr(reader, "fixed_buffer_bytes", 0),
            "registered_read_bytes": fixed,
            "random_advice": getattr(reader, "random_advice", False) if mode == "staged" else False,
            "ring_depth": getattr(reader, "queue_depth", None),
            "windows_depth": getattr(windows, "depth", None),
            "threaded": parallel, "wave_width": width, "waves": len(samples),
            "requests": len(requests) * rounds, "verified": True,
            "useful_bytes": useful * rounds, "requested_bytes": requested, "reader_bytes": read,
            "group_overread_bytes": requested - useful * rounds,
            "alignment_and_merge_delta_bytes": read - requested,
            "elapsed_ns": elapsed_ns, "useful_gb_per_second": useful * rounds / max(1, elapsed_ns),
            "reader_gb_per_second": read / max(1, elapsed_ns),
            "wave_ms": {f"p{p}": samples[math.ceil(p * len(samples) / 100) - 1] / 1e6 for p in (50, 95, 99)},
        }


def storage_matrix(path: Path, plan: dict) -> dict:
    if not isinstance(plan, dict) or set(plan) - {
        "modes", "depths", "blocks_kib", "rounds", "warmup", "max_wave_mib", "sample_mib",
        "trace", "fields", "expert_ids", "spans",
    }:
        raise ValueError("Invalid storage matrix plan or unknown option.")
    if not path.is_file() or path.suffix != ".safetensors":
        raise ValueError("Specify a single existing .safetensors shard.")
    modes = plan.get("modes", ["staged"])
    if not isinstance(modes, list) or not modes or not all(isinstance(m, str) for m in modes):
        raise ValueError("Specify a nonempty list of storage modes.")
    depths = _positive(plan.get("depths", [1, 2, 4, 8, 16, 32]), 64)
    cap = _positive([plan.get("max_wave_mib", 256)], 1024)[0] * _MIB
    rounds = _positive([plan.get("rounds", 1)], 100)[0]
    warmup = plan.get("warmup", 0)
    if type(warmup) is not int or not 0 <= warmup <= 100:
        raise ValueError("Storage warmup must be an integer from 0 to 100.")
    cells = []
    for case, requests, useful in _cases(path, plan):
        for depth in depths:
            for mode in modes:
                result = _run_cell(path, mode, requests, useful, depth, rounds, warmup, cap)
                cells.append({**case, "backend": mode, "requested_depth": depth, **result})
    return {"schema": "mirai.packed_storage_matrix.v1", "rounds": rounds, "warmup": warmup,
            "cache": "uncontrolled", "cells": cells}


def directstorage_control(path, executable, plan):
    """Run an isolated D3D12 interop child and a matched staged CUDA control.

    Build in an x64 MSVC developer prompt with the DirectStorage NuGet
    package's native/include and native/lib/x64 on INCLUDE and LIB, along
    with CUDA Toolkit include and lib/x64. Put both x64 DirectStorage
    runtime DLLs beside the executable. From a separate output directory::

        cl /std:c++17 /EHsc /O2 <source>/probe_directstorage.cpp /link cuda.lib dxgi.lib d3d12.lib dstorage.lib

    Only a trusted, explicitly supplied executable is launched. The plan
    describes data ranges only. The timeout bounds external fence waits.
    """
    import subprocess
    import torch

    if os.name != "nt":
        raise RuntimeError("The DirectStorage control requires Windows.")
    if not isinstance(plan, dict) or set(plan) - {"offset", "size", "rounds", "device", "measure"}:
        raise ValueError("Invalid DirectStorage plan keys.")
    offset, size, rounds = plan.get("offset", 0), plan.get("size", 65536), plan.get("rounds", 1)
    device, measure = plan.get("device", 0), plan.get("measure", False)
    if (any(type(n) is not int for n in (offset, size, rounds, device)) or type(measure) is not bool
            or offset < 0 or offset % 4096 or not 0 < size <= 32 * _MIB or size % 4096
            or not 1 <= rounds <= 100 or not 0 <= device < torch.cuda.device_count()
            or offset + size > path.stat().st_size):
        raise ValueError("Invalid DirectStorage range, device or rounds.")
    executable = executable.resolve()
    if executable.suffix.lower() != ".exe":
        raise ValueError("Specify the compiled DirectStorage probe executable.")
    command = [str(executable), str(path.resolve()), str(device), str(offset), str(size), str(rounds), str(int(measure))]
    report = {"backend": "directstorage", "offset": offset, "size": size, "rounds": rounds, "device": device,
              "internal_driver_copies": None, "cache": "uncontrolled"}
    try:
        result = subprocess.run(command, capture_output=True, timeout=90, text=True)
    except FileNotFoundError:
        report.update(backend="staged", fallback="missing_executable")
    else:
        if result.returncode == 2:
            report.update(backend="staged", fallback=result.stderr.strip())
        elif result.returncode:
            raise RuntimeError(f"DirectStorage verification failed ({result.returncode}): {result.stderr.strip()}")
        else:
            native = json.loads(result.stdout)
            if native["verified_bytes"] != size * rounds or native["fence_value"] != rounds:
                raise RuntimeError("Incomplete DirectStorage verification.")
            report["directstorage"] = native

    with torch.cuda.device(device), path.open("rb", buffering=0) as source:
        pinned = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        gpu = torch.empty_like(pinned, device="cuda")
        stream = torch.cuda.current_stream()
        elapsed = 0
        count = (path.stat().st_size - offset) // size
        view = memoryview(pinned.numpy())
        for i in range(rounds):
            pos = offset + (i % count) * size
            start = time.perf_counter_ns() if measure else 0
            source.seek(pos)
            if source.readinto(view) != size:
                raise EOFError("Short staged control read.")
            gpu.copy_(pinned, non_blocking=True)
            stream.synchronize()
            if measure:
                elapsed += time.perf_counter_ns() - start
            if not torch.equal(gpu.cpu(), pinned):
                raise RuntimeError("Staged control verification failed.")
        report["staged"] = {"verified_bytes": size * rounds, "explicit_staging_copies": rounds,
                            "validation_d2h_copies": rounds, "read_wait_ms": elapsed / 1e6 if measure else None}
    return report


def aggregate_lora_runs(runs):
    """Count completed examples over the wall span, including launch skew and idle gaps."""
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("Provide at least two LoRA runs.")
    names = set()
    for row in runs:
        if (not isinstance(row, dict) or not isinstance(row.get("run"), str) or not row["run"].strip()
                or row["run"] in names or not isinstance(row.get("checkpoint"), str)
                or not row["checkpoint"].strip() or row["checkpoint"] != runs[0]["checkpoint"]
                or any(type(row.get(k)) is not int or row[k] < 0 for k in ("start_ns", "end_ns", "examples"))
                or row["start_ns"] >= row["end_ns"]):
            raise ValueError("Expected distinct LoRA runs on a common checkpoint with valid intervals and counts.")
        names.add(row["run"])
    duration = max(r["end_ns"] for r in runs) - min(r["start_ns"] for r in runs)
    overlap = max(0, min(r["end_ns"] for r in runs) - max(r["start_ns"] for r in runs))
    examples = sum(r["examples"] for r in runs)
    return {"runs": len(names), "wall_ns": duration, "common_ns": overlap, "examples": examples,
            "examples_per_second": examples * 1_000_000_000 / duration}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, nargs="?")
    parser.add_argument("plan", type=Path, nargs="?", help="JSON storage sweep plan")
    parser.add_argument("--lora-runs", type=Path, help="Summarize JSON run intervals without reading weights")
    parser.add_argument("--directstorage-exe", type=Path,
                        help="Standalone Windows comparison. Plan keys: offset, size, rounds, device, measure.")
    args = parser.parse_args()
    if args.lora_runs:
        if args.shard or args.plan or args.directstorage_exe:
            parser.error("--lora-runs takes no shard, sweep plan or DirectStorage executable")
        print(json.dumps(aggregate_lora_runs(json.loads(args.lora_runs.read_text(encoding="utf-8"))), indent=2))
        return
    if not args.shard or not args.plan:
        parser.error("shard and plan are required for storage probes")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if args.directstorage_exe:
        from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

        with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
            result = directstorage_control(args.shard, args.directstorage_exe, plan)
    else:
        result = storage_matrix(args.shard, plan)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
