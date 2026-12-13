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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("plan", type=Path, help="JSON storage sweep plan")
    args = parser.parse_args()
    result = storage_matrix(args.shard, json.loads(args.plan.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
