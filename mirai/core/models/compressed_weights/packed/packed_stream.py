"""Bounded direct-range streaming for packed safetensors expert weights."""

from __future__ import annotations

import threading
import warnings
import time
import os
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from itertools import chain, islice
from pathlib import Path
from typing import Any

from mirai.core.persistence.io_priority import checkpoint_delay_ms, demand_read

from .packed_stream_layout import PackedTensorRegion
from .packed_trace import (
    _request, _row_observer, _run_read, _storage, _traffic, _upload, trace_prefetch, trace_warm_job, trace_warm_read,
)
from .packed_stream_layout import load_packed_regions
from .packed_stream_layout import load_packed_shard_replicas
from .packed_stream_layout import load_replica_io_plan
from .packed_stream_layout import torch_dtype
from .packed_stream_prefetch import PackedCudaSlotTransfer, PackedCudaTransfer, PackedStreamPrefetchHost
from .packed_stream_prefetch import PackedStreamPrefetchRing
from .packed_stream_prefetch import _layer_fields, bind_packed_reuse
from .packed_stream_prefetch import packed_prefetch_identity
from .packed_stream_cache import PackedStreamCacheKey, PackedStreamHostCache
from .packed_stream_cache import packed_stream_cache_key, snapshot_delta
from .packed_stream_gds import GdsBatchReadRequest, _SpeculationCancelled, check_gds_destinations, validate_gds_options
from .packed_stream_io import contiguous_runs as _contiguous_runs
from .packed_stream_io import (
    DirectPackedShardReader,
    IoUringPackedShardReader,
    PackedShardReader,
    SharedMappedShardReader,
    ReplicaAwareDeviceDispatcher,
)
from .packed_stream_io import allocate_aligned_uint8_tensor
from .packed_stream_io import pin_budget_bytes as _pin_budget_bytes
from .packed_stream_io import restore_order as _restore_order
from .packed_stream_io import stack_tensors as _stack_tensors

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


_DEFAULT_READ_WORKERS = 4
_MAX_RANGE_BYTES = 32 * 1024 * 1024
# Backward holds three dense projections while decoding the last packed input.
_CUDA_STAGING_SLOTS = 4
_CUDA_PREFETCH_DENSE_SLOTS = 3


@dataclass(frozen=True)
class ExpertReadPlan:
    """Choose adjacent spans for dense misses, retaining sparse reads elsewhere.

    Adapted from MoE-CORE and DuoServe-MoE (arXiv:2610.01950, 2509.07379).
    The gap budget prices one saved request in bytes at the measured storage rate.
    """

    runs: tuple[tuple[int, int], ...]
    extra_bytes: int

    @classmethod
    def build(
        cls, runs: Sequence[tuple[int, int]], row_bytes: int, gap_bytes: int, *,
        extra_limit: int = _MAX_RANGE_BYTES,
    ) -> ExpertReadPlan:
        spans: list[tuple[int, int]] = []
        extra = 0
        # Bound transient overread to 25% of demand and one range per batch.
        limit = min(extra_limit, _MAX_RANGE_BYTES, sum(count for _, count in runs) * row_bytes // 4)
        # Spend a constrained read budget on the cheapest gaps first.
        gaps = []
        for i in range(1, len(runs)):
            previous, length = runs[i - 1]
            gap = (runs[i][0] - previous - length) * row_bytes
            if 0 < gap <= gap_bytes:
                gaps.append((gap, i))
        chosen = set()
        # Track the outer endpoints of each merged interval. An infeasible
        # join must not consume the budget for a later, feasible join.
        left = list(range(len(runs)))
        right = left.copy()
        for gap, i in sorted(gaps):
            if gap > limit:
                break
            first, last = left[i - 1], right[i]
            if (sum(runs[last]) - runs[first][0]) * row_bytes > _MAX_RANGE_BYTES:
                continue
            left[last], right[first] = first, last
            chosen.add(i)
            limit -= gap
        for i, (start, count) in enumerate(runs):
            if spans:
                first, length = spans[-1]
                gap = (start - first - length) * row_bytes
                extent = start + count - first
                if i in chosen and extent * row_bytes <= _MAX_RANGE_BYTES:
                    spans[-1] = (first, extent)
                    extra += gap
                    continue
            spans.append((start, count))
        return cls(tuple(spans), extra)


@dataclass
class _OverlapBlock:
    wait_ms: float = 0.0
    compute_ms: float = 0.0
    untimed_wait_ms: float = 0.0
    untimed_compute_ms: float = 0.0
    waits: list[tuple[float, float]] = field(default_factory=list)
    computes: list[tuple[float, float]] = field(default_factory=list)
    extra_timelines: dict[Any, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = field(
        default_factory=dict
    )

    @staticmethod
    def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        edges = [(point, delta) for start, end in intervals
                 for point, delta in ((start, 1), (end, -1))]
        active = 0
        previous = merged = 0.0
        for point, delta in sorted(edges):
            if active:
                merged += point - previous
            previous = point
            active += delta
        return merged * 1000.0

    @staticmethod
    def _exposed_intervals(
        waits: Sequence[tuple[float, float]], computes: Sequence[tuple[float, float]]
    ) -> float:
        if not waits:
            return 0.0
        edges = [(point, delta, 0) for start, end in waits
                 for point, delta in ((start, 1), (end, -1))]
        edges.extend((point, 0, delta) for start, end in computes
                     for point, delta in ((start, 1), (end, -1)))
        waiting = computing = 0
        previous = exposed = 0.0
        for point, wait_delta, compute_delta in sorted(edges):
            if waiting and not computing:
                exposed += point - previous
            previous = point
            waiting += wait_delta
            computing += compute_delta
        return exposed * 1000.0

    def effective_compute_ms(self) -> float:
        total = self.untimed_compute_ms + self._merge_intervals(self.computes)
        for _w, comps in self.extra_timelines.values():
            total += self._merge_intervals(comps)
        return total

    def exposed_wait(self) -> float:
        total = self.untimed_wait_ms + self._exposed_intervals(self.waits, self.computes)
        for waits, comps in self.extra_timelines.values():
            total += self._exposed_intervals(waits, comps)
        return total


class PackedStreamOverlapTelemetry:
    """Accumulate I/O and compute timings without synchronizing inside a scope."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stream_locks: dict[Any, threading.RLock] = {}
        self._blocks: dict[str, _OverlapBlock] = {}
        self._copies: dict[Any, deque[tuple[Any, Any]]] = {}
        self._copy_seconds = 0.0
        self._pending: list[tuple[str, bool, Any, Any, Any, float | None, float | None]] = []
        self._cuda_anchors: dict[Any, Any] = {}
        self._cuda_anchor_origins: dict[Any, float | None] = {}
        self._io_active = ContextVar("packed_io_scope_active", default=False)
        self._active_compute_block: ContextVar[str | None] = ContextVar(
            "packed_compute_block_active", default=None
        )

    def _record(
        self, block_id: str | int, compute: bool, *, elapsed_ms: float | None = None,
        start_event: Any = None, end_event: Any = None, start_s: float | None = None,
        end_s: float | None = None, stream: Any = None, timeline: Any = None,
    ) -> None:
        with self._lock:
            interval = (start_s, end_s) if start_s is not None and end_s is not None else None
            if interval is not None and interval[1] < interval[0]:
                raise ValueError("Packed stream timing interval ends before it starts.")
            if elapsed_ms is None and start_event is not None and end_event is not None:
                self._blocks.setdefault(str(block_id), _OverlapBlock())
                self._pending.append((str(block_id), compute, start_event, end_event, stream, start_s, end_s))
                return
            if elapsed_ms is None:
                if interval is None:
                    raise ValueError("Packed stream timing requires a duration, interval, or event pair.")
                elapsed_ms = (interval[1] - interval[0]) * 1000.0
            block = self._blocks.setdefault(str(block_id), _OverlapBlock())
            if compute:
                block.compute_ms += elapsed_ms
                if interval is None:
                    block.untimed_compute_ms += elapsed_ms
                elif timeline is None:
                    block.computes.append(interval)
                else:
                    block.extra_timelines.setdefault(timeline, ([], []))[1].append(interval)
            else:
                block.wait_ms += elapsed_ms
                if interval is None:
                    block.untimed_wait_ms += elapsed_ms
                elif timeline is None:
                    block.waits.append(interval)
                else:
                    block.extra_timelines.setdefault(timeline, ([], []))[0].append(interval)

    def record_io_wait(
        self, block_id: str | int, *, elapsed_ms: float | None = None,
        start_event: Any = None, end_event: Any = None, start_s: float | None = None,
        end_s: float | None = None, stream: Any = None,
    ) -> None:
        self._record(block_id, False, elapsed_ms=elapsed_ms, start_event=start_event,
                     end_event=end_event, start_s=start_s, end_s=end_s, stream=stream)

    def record_block_compute(
        self, block_id: str | int, *, elapsed_ms: float | None = None,
        start_event: Any = None, end_event: Any = None, start_s: float | None = None,
        end_s: float | None = None, stream: Any = None,
    ) -> None:
        self._record(block_id, True, elapsed_ms=elapsed_ms, start_event=start_event,
                     end_event=end_event, start_s=start_s, end_s=end_s, stream=stream)

    @contextmanager
    def _scope(self, block_id: str | int, compute: bool, stream: Any) -> Iterator[None]:
        io_token = self._io_active.set(True) if not compute else None
        compute_token = self._active_compute_block.set(str(block_id)) if compute else None
        try:
            if stream is None:
                started = time.perf_counter()
                try:
                    yield
                finally:
                    self._record(block_id, compute, start_s=started, end_s=time.perf_counter())
            else:
                device_key = getattr(stream, "device", None)
                with self._lock:
                    if device_key not in self._cuda_anchors:
                        anchor = torch.cuda.Event(enable_timing=True)
                        anchor.record(stream)
                        self._cuda_anchors[device_key] = anchor
                        self._cuda_anchor_origins[device_key] = None
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(stream)
                try:
                    yield
                finally:
                    with self._lock:
                        end.record(stream)
                        self._record(block_id, compute, start_event=start, end_event=end, stream=stream)
        finally:
            if compute_token is not None:
                self._active_compute_block.reset(compute_token)
            if io_token is not None:
                self._io_active.reset(io_token)

    def io_wait_scope(self, block_id: str | int, *, stream: Any = None) -> AbstractContextManager[None]:
        return self._scope(block_id, False, stream)

    def block_compute_scope(self, block_id: str | int, *, stream: Any = None) -> AbstractContextManager[None]:
        return self._scope(block_id, True, stream)

    @contextmanager
    def h2d_scope(self, stream):
        import torch

        if stream is None or not torch.cuda.is_available():
            yield
            return
        with self._lock:
            self._harvest_copies(wait=False)
            stream_lock = self._stream_locks.get(stream)
            if stream_lock is None:
                stream_lock = self._stream_locks[stream] = threading.RLock()
        with stream_lock:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            yield
            end.record(stream)
            with self._lock:
                self._copies.setdefault(stream, deque()).append((start, end))

    def _harvest_copies(self, *, wait: bool) -> None:
        # Events on one stream complete in submission order.
        for queue in self._copies.values():
            while queue:
                start, end = queue[0]
                if not end.query():
                    if not wait:
                        break
                    end.synchronize()
                self._copy_seconds += start.elapsed_time(end) / 1000.0
                queue.popleft()

    def flush(self) -> None:
        with self._lock:
            self._harvest_copies(wait=True)
            if not self._pending:
                return
            # Coalesce synchronization per proven CUDA stream; synchronize every
            # event pair whose stream is unknown.
            stream_last: dict[Any, Any] = {}
            unknown_stream_events: list[Any] = []
            for _, _, start, end, stream, _, _ in self._pending:
                if stream is None:
                    unknown_stream_events.append(end)
                else:
                    stream_last[stream] = end
            for event in (*stream_last.values(), *unknown_stream_events):
                was_pending = not hasattr(event, "query") or not event.query()
                if was_pending:
                    event.synchronize()
                    wall_after_sync = time.perf_counter()
                    # Calibrate the device anchor strictly at an observed GPU completion
                    # boundary so prior stream backlog cannot shift intervals earlier.
                    for stream_obj, last_ev in stream_last.items():
                        if last_ev is event:
                            dev_key = getattr(stream_obj, "device", None)
                            origin = self._cuda_anchors.get(dev_key)
                            if origin is not None and self._cuda_anchor_origins.get(dev_key) is None:
                                try:
                                    elapsed_ms = float(origin.elapsed_time(event))
                                    if elapsed_ms >= 0.0:
                                        self._cuda_anchor_origins[dev_key] = wall_after_sync - elapsed_ms / 1000.0
                                except (AttributeError, RuntimeError, TypeError):
                                    pass
            origins: dict[Any, Any] = dict(self._cuda_anchors)
            for _, _, start, _, stream, start_s, end_s in self._pending:
                if start_s is None or end_s is None:
                    device_key = getattr(stream, "device", None)
                    origins.setdefault(device_key, start)
            timings: list[tuple[str, bool, float, float | None, float | None, Any]] = []
            for block, compute, start, end, stream, start_s, end_s in self._pending:
                duration = float(start.elapsed_time(end))
                resolved_start = start_s
                resolved_end = end_s
                timeline: Any = None
                if resolved_start is None or resolved_end is None:
                    device_key = getattr(stream, "device", None)
                    origin = origins.get(device_key)
                    origin_s = self._cuda_anchor_origins.get(device_key)
                    if origin is not None:
                        try:
                            s_ms = 0.0 if origin is start else float(origin.elapsed_time(start))
                            e_ms = float(origin.elapsed_time(end))
                            if e_ms >= s_ms:
                                if origin_s is not None:
                                    # Calibrated against an observed GPU completion boundary:
                                    # safe to correlate with host wall-clock intervals.
                                    resolved_start = origin_s + s_ms / 1000.0
                                    resolved_end = origin_s + e_ms / 1000.0
                                else:
                                    # Keep uncalibrated GPU events on their own relative GPU
                                    # timeline so GPU-vs-GPU overlap is exact without falsely
                                    # intersecting CPU wall-clock intervals.
                                    resolved_start = s_ms / 1000.0
                                    resolved_end = e_ms / 1000.0
                                    timeline = ("cuda", device_key)
                        except (AttributeError, RuntimeError, TypeError):
                            resolved_start = None
                            resolved_end = None
                    else:
                        resolved_start = None
                        resolved_end = None
                timings.append((block, compute, duration, resolved_start, resolved_end, timeline))
            for block, compute, duration, start_s, end_s, timeline in timings:
                self._record(
                    block, compute, elapsed_ms=duration, start_s=start_s, end_s=end_s, timeline=timeline
                )
            self._pending.clear()

    def reset(self) -> None:
        with self._lock:
            self._pending.clear()
            self._blocks.clear()
            self._copies.clear()
            self._copy_seconds = 0.0
            self._cuda_anchors.clear()
            self._cuda_anchor_origins.clear()

    reset_telemetry = reset

    def snapshot(self) -> dict[str, Any]:
        def summarize(wait: float, compute: float, exposed: float) -> dict[str, float]:
            return {
                "t_wait_io_ms": wait,
                "t_block_compute_ms": compute,
                "exposed_io_wait_ms": exposed,
                "stall_ratio": exposed / (compute + exposed) if compute + exposed > 0 else 0.0,
            }

        with self._lock:
            self.flush()
            blocks = {
                key: summarize(block.wait_ms, block.effective_compute_ms(), block.exposed_wait())
                for key, block in self._blocks.items()
            }
            return {
                "h2d_cuda_seconds": self._copy_seconds,
                **summarize(
                    sum((row["t_wait_io_ms"] for row in blocks.values()), 0.0),
                    sum((row["t_block_compute_ms"] for row in blocks.values()), 0.0),
                    sum((row["exposed_io_wait_ms"] for row in blocks.values()), 0.0),
                ),
                "block_order": list(blocks.keys()),
                "blocks": blocks,
            }


class _LayerPackedRows:
    """Owned immutable field batches, scoped to one layer and consumer stream."""

    def __init__(self, budget, *, prefer_device=False, return_costs=()):
        self.remaining = budget
        self.return_costs = return_costs
        self.device_leases = ExitStack() if prefer_device else None
        self.batches = {}
        self.owners = {}
        self.shared = {}
        self.hits = self.saved_bytes = 0

    def _prefer_return(self, size):
        disk_rate, d2h_rate, disk_setup, d2h_setup = self.return_costs
        return d2h_setup + size / d2h_rate < disk_setup + size / disk_rate

    def restore_host_run(self, reader, field, start, count, row_bytes):
        """Only recover an entire contiguous miss from its ready producing stream."""
        if not self._prefer_return(count * row_bytes):
            return None
        for key, owners in tuple(self.owners.items()):
            epoch, fields, target, stream = key
            if epoch is not reader._cache_epoch or stream is None or field not in fields:
                continue
            owner = owners.get(start)
            if owner is None or torch.cuda.current_stream(target) != stream:
                continue
            _, positions, values = self.batches[key][owner]
            offset = positions[start]
            if any(positions.get(start + i) != offset + i for i in range(1, count)):
                continue
            value = values[fields.index(field)].narrow(0, offset, count)
            if not value.is_contiguous() or value.numel() * value.element_size() != count * row_bytes:
                continue
            if torch.cuda.is_current_stream_capturing() or not stream.query():
                return None
            # No cache lock or outstanding producer work while waiting for D2H.
            with torch.no_grad():
                return value.cpu()
        return None

    def _remember(self, reader, key, rows, owned, size):
        batches = self.batches.setdefault(key, [])
        positions = {row: i for i, row in enumerate(rows)}
        self.owners.setdefault(key, {}).update(dict.fromkeys(positions, len(batches)))
        batches.append((rows, positions, owned))
        self.remaining -= size
        if self.device_leases is not None and key[3] is not None and reader._cache_expert_slices:
            copies = tuple(
                packed_stream_cache_key(field_name, (row,), access="slice")
                for field_name, tensor in zip(key[1], owned, strict=True)
                if not self.return_costs or self._prefer_return(tensor.numel() * tensor.element_size() // len(rows))
                for row in positions
            )
            self.device_leases.enter_context(reader._cache.device_copies(copies))

    @contextmanager
    def borrow(self, reader, keys, indices, device):
        target = torch.device(device)
        rows = reader._normalize_indices(keys[0], indices)
        if _layer_fields.get() and hasattr(reader, "_union_covers"):
            covered_idx = [i for i, k in enumerate(keys) if reader._union_covers(k, rows, target)]
            if covered_idx:
                if len(covered_idx) == len(keys):
                    with reader._borrow_fields_uncached(keys, rows, device=target) as values:
                        yield values
                    return
                covered_set = set(covered_idx)
                covered_keys = tuple(keys[i] for i in covered_idx)
                uncovered_idx = [i for i in range(len(keys)) if i not in covered_set]
                uncovered_keys = tuple(keys[i] for i in uncovered_idx)
                with ExitStack() as stack:
                    covered_vals = stack.enter_context(
                        reader._borrow_fields_uncached(covered_keys, rows, device=target)
                    )
                    uncovered_vals = stack.enter_context(
                        self._borrow_cached(reader, uncovered_keys, rows, target)
                    )
                    combined = [None] * len(keys)
                    for pos, val in zip(covered_idx, covered_vals, strict=True):
                        combined[pos] = val
                    for pos, val in zip(uncovered_idx, uncovered_vals, strict=True):
                        combined[pos] = val
                    yield combined
                return
        with self._borrow_cached(reader, keys, rows, target) as values:
            yield values

    @contextmanager
    def _borrow_cached(self, reader, keys, rows, target):
        stream = torch.cuda.current_stream(target) if target.type == "cuda" else None
        key = (reader._cache_epoch, keys, target, stream)
        batches = self.batches.get(key, ())
        owners = self.owners.get(key, {})
        owner = owners.get(rows[0])
        if owner is not None and all(owners.get(i) == owner for i in rows):
            original, positions, tensors = batches[owner]
            if rows == original:
                values = tensors
            else:
                offsets = [positions[i] for i in rows]
                start = offsets[0]
                if all(pos == start + i for i, pos in enumerate(offsets)):
                    values = [t.narrow(0, start, len(rows)) for t in tensors]
                else:
                    index = torch.tensor(offsets, dtype=torch.long, device="cpu", pin_memory=stream is not None)
                    index = index.to(target, non_blocking=True)
                    values = [t.index_select(0, index) for t in tensors]
            self.hits += 1
            self.saved_bytes += sum(t.numel() * t.element_size() for t in values)
            yield values
            return
        if batches:
            missing = {}
            parts = []
            grouped = {}
            for j, row in enumerate(rows):
                group = owners.get(row)
                if group is None:
                    missing.setdefault(row, len(missing))
                else:
                    grouped.setdefault(group, []).append(j)
            for group, matched in grouped.items():
                _, positions, tensors = batches[group]
                parts.append((matched, [positions[rows[j]] for j in matched], tensors))
            if parts:
                with ExitStack() as stack:
                    reused = sum(len(dst) for dst, _, _ in parts)
                    if missing:
                        fresh = stack.enter_context(self._miss(reader, key, tuple(missing), stream, target, keys))
                        dst = [j for j, row in enumerate(rows) if row in missing]
                        parts.append((dst, [missing[rows[j]] for j in dst], fresh))
                    values = self._assemble(parts, len(rows), target)
                    self.hits += 1
                    self.saved_bytes += sum(t.numel() * t.element_size() // len(rows) for t in values) * reused
                yield values
                return
        with self._miss(reader, key, rows, stream, target, keys) as values:
            yield values

    @staticmethod
    def _assemble(parts, count, target):
        outputs = [
            torch.empty((count, *t.shape[1:]), dtype=t.dtype, device=target)
            for t in parts[0][2]
        ]
        for dst, src, fields in parts:
            indices = torch.tensor([dst, src], dtype=torch.long, device="cpu", pin_memory=target.type == "cuda")
            write, read = indices.to(target, non_blocking=True).unbind()
            for out, tensor in zip(outputs, fields, strict=True):
                # Byte copies also support packed dtypes without arithmetic kernels.
                source = tensor.contiguous().reshape(len(tensor), -1).view(torch.uint8)
                out.reshape(count, -1).view(torch.uint8).index_copy_(0, write, source.index_select(0, read))
        return outputs

    @contextmanager
    def _miss(self, reader, key, rows, stream, target, keys):
        if stream is not None and len(keys) > 1:
            batch = reader._stage_owned_fields(keys, rows, target, stream, self.remaining)
            if batch is not None:
                owned, size = batch
                self._remember(reader, key, rows, owned, size)
                yield owned
                return
        with reader._borrow_fields_uncached(keys, rows, device=target, return_ownership=True) as items:
            values = [t for t, _ in items]
            size = sum(t.numel() * t.element_size() for t in values)
            if 0 < size <= self.remaining:
                # Arena or slab views expire or pin oversized storage; retain directly only
                # when the tensor is an exclusive, contiguous standalone allocation.
                owned = []
                for t, borrowed in items:
                    standalone = (
                        not borrowed
                        and t._base is None
                        and t.storage_offset() == 0
                        and t.is_contiguous()
                        and t.untyped_storage().nbytes() == t.nbytes
                    )
                    if standalone:
                        kept = t.detach()
                        if stream is not None and kept.is_cuda:
                            kept.record_stream(stream)
                        owned.append(kept)
                    else:
                        owned.append(t.detach().clone(memory_format=torch.contiguous_format))
                self._remember(reader, key, rows, owned, size)
            yield values


_layer_rows: ContextVar[_LayerPackedRows | None] = ContextVar("packed_layer_rows", default=None)


def layer_shared_tensor(source, *, device, dtype=None, reader=None):
    """Reuse a frozen projection constant under the same byte and stream limits as packed rows."""
    cache = _layer_rows.get()
    if cache is None or source.requires_grad or source.is_inference():
        return source.to(device=device, dtype=dtype)
    target = torch.device(device)
    stream = torch.cuda.current_stream(target) if target.type == "cuda" else None
    if stream is not None:
        target = stream.device
    dtype = source.dtype if dtype is None else dtype
    if source.device == target and source.dtype == dtype:
        return source
    key = (getattr(reader, "_cache_epoch", None), source, source._version, target, dtype, stream)
    retained = cache.shared.get(key)
    if retained is not None:
        cache.hits += 1
        cache.saved_bytes += retained.numel() * retained.element_size()
        return retained
    value = source.detach().to(device=target, dtype=dtype)
    size = value.untyped_storage().nbytes()
    if 0 < size <= cache.remaining:
        cache.shared[key] = value
        cache.remaining -= size
    return value


@contextmanager
def reuse_packed_rows(capacity_bytes: int, *, prefer_device: bool = False, return_costs=()):
    cache = _LayerPackedRows(capacity_bytes, prefer_device=prefer_device, return_costs=return_costs)
    try:
        with bind_packed_reuse(_layer_rows, cache):
            yield cache
    finally:
        if cache.device_leases is not None:
            cache.device_leases.close()
        cache.batches.clear()
        cache.owners.clear()
        cache.shared.clear()


class StreamingPackedTensorMapping(PackedStreamPrefetchHost, Mapping[str, Any]):
    """Stream expert-aligned safetensors ranges without resident payloads."""

    def __init__(
        self,
        path: str | Path,
        *,
        read_workers: int = _DEFAULT_READ_WORKERS,
        cache_capacity_bytes: int = 0,
        staging_capacity_bytes: int | None = None,
        backend: str = "staged",
        prefetch_depth: int = 0,
        tensor_aliases: Mapping[str, tuple[str, str]] | None = None,
        cache_expert_slices: bool = False,
        expert_read_gap_bytes: int = 0,
        overlap_telemetry: bool = False,
        persistent_wave_arena: bool = False,
        readv_slot_bank: bool = False,
        native_victim_select: bool = False,
        zero_copy_reads: bool = False,
        cache_eviction: str = "lru",
        scale_fields: Sequence[str] = (),
        cache_pin_layers: int = 0,
        cache_pinned_fraction: float = 0.0,
        cache_scan_resistant: bool = False,
        lossless_pages: bool = False,
        adaptive_backward: bool = False,
        cache_exclusive_vram: bool = False,
        share_host_runs: bool = False,
        gds_batch_depth: int = 0,
        gds_vram_lookahead_slots: int = 0,
        gds_allow_compat: bool = False,
        gds_batch_backend: Any | None = None,
        io_uring_opt_flags: int | str | Sequence[str] | None = None,
        write_combined_staging: bool | None = None,
        cuda_batch_copy: bool | None = None,
    ):
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for packed tensor streaming.")
        self._backend = _normalize_backend(backend)
        shared = os.environ.get("MIRAI_PACKED_SHARED_MMAP", "0")
        if shared not in {"0", "1"} or (shared == "1" and (self._backend != "staged" or lossless_pages)):
            raise ValueError("MIRAI_PACKED_SHARED_MMAP must be 0 or 1 and requires plain staged shards when enabled.")
        self._shared_mmap = shared == "1"
        if type(share_host_runs) is not bool or (
            share_host_runs and (not cache_expert_slices or cache_capacity_bytes <= 0 or self._backend == "gds")
        ):
            raise ValueError("share_host_runs requires a positive host expert cache.")
        if (readv_slot_bank or native_victim_select) and self._backend != "io_uring":
            raise ValueError("Packed READV and native victim selection require the io_uring backend.")
        if type(lossless_pages) is not bool or (lossless_pages and self._backend != "staged"):
            raise ValueError("lossless_pages requires staged reads.")
        if type(adaptive_backward) is not bool or (
            adaptive_backward and (not cache_expert_slices or cache_capacity_bytes <= 0 or self._backend == "gds")
        ):
            raise ValueError("adaptive_backward requires a positive host expert cache.")
        if type(expert_read_gap_bytes) is not int or not 0 <= expert_read_gap_bytes <= _MAX_RANGE_BYTES:
            raise ValueError("expert_read_gap_bytes must be an integer in [0, 33554432].")
        if expert_read_gap_bytes:
            if not cache_expert_slices or cache_capacity_bytes <= 0 or self._backend == "gds":
                raise ValueError("expert_read_gap_bytes requires host-backed expert slice caching.")
            self._expert_read_gap_bytes = expert_read_gap_bytes
            self._merged_requests = self._merged_extra_bytes = 0
            self._read_modes = {}
            self._read_counts = dict(sparse=0, mixed=0, full=0, held=0)
        validate_gds_options(self._backend, gds_batch_depth, gds_vram_lookahead_slots, gds_allow_compat)
        if gds_batch_backend is not None and (self._backend != "gds" or not gds_batch_depth):
            raise ValueError("An injected GDS batch backend requires backend 'gds' and nonzero batch depth.")
        self._path = Path(path)
        self._io_devices = {} if checkpoint_delay_ms() else None
        metadata_counts: list[int] = []
        self._regions, shard_paths = load_packed_regions(
            self._path, tensor_aliases=tensor_aliases, metadata_read=metadata_counts.append,
        )
        self._metadata_read_bytes = sum(metadata_counts)
        self._lossless_pages = lossless_pages
        self._overlap_telemetry = PackedStreamOverlapTelemetry() if overlap_telemetry else None
        self._report_read_optimizations = persistent_wave_arena or zero_copy_reads
        self._zero_copy_reads = zero_copy_reads and self._backend in {"direct_io", "io_uring"}
        self._cache = PackedStreamHostCache(
            cache_capacity_bytes,
            eviction_policy=cache_eviction,
            scale_fields=scale_fields,
            pin_layers=cache_pin_layers,
            # Alias insertion order preserves streamed module order across shards.
            streamed_fields=tuple(tensor_aliases or self._regions) if cache_pin_layers else (),
            pinned_fraction=cache_pinned_fraction,
            scan_resistant=cache_scan_resistant,
            exclusive_vram=cache_exclusive_vram,
            share_runs=share_host_runs,
            adaptive_backward=adaptive_backward,
        )
        if cache_eviction == "hot_scales":
            self._scale_cache = self._cache
        if staging_capacity_bytes is not None and (staging_capacity_bytes < 0 or self._backend == "gds"):
            raise ValueError("Packed staging capacity requires a nonnegative host-backed buffer budget.")
        self._staging_capacity_bytes = staging_capacity_bytes
        self._io_uring_opt_flags = io_uring_opt_flags
        self._write_combined_staging = write_combined_staging
        self._cuda_batch_copy = cuda_batch_copy
        depth = int(prefetch_depth)
        if depth < 0 or depth > 16:
            raise ValueError("Packed stream prefetch depth must be between 0 and 16.")
        if self._backend == "gds" and int(cache_capacity_bytes) > 0:
            raise ValueError(
                "GPUDirect Storage bypasses host RAM, so "
                "memory.packed_stream_cache_gib must be 0 when "
                "memory.packed_stream_backend='gds'."
            )
        self._shards = {}
        self._page_stripes = set()
        self._replica_readers: list[Any] = []
        self._shard_candidates: dict[str, tuple[tuple[int, Path, Any], ...]] = {}
        self._profiled_primary = {}
        self._replica_dispatcher: ReplicaAwareDeviceDispatcher | None = None
        shard_reader = {"direct_io": DirectPackedShardReader, "io_uring": IoUringPackedShardReader}.get(
            self._backend, SharedMappedShardReader if self._shared_mmap else PackedShardReader,
        )
        # Partition io_uring queues per physical block device (st_dev) so fast and
        # slow NVMe drives never serialize on a single shared ring lock.
        fixed_readers_by_dev: dict[int, IoUringPackedShardReader] = {}
        rolling_fds_by_ring: dict[int, tuple[Any, list[int]]] = {}

        def _open_shard_reader(target_path: Path) -> tuple[int, Any]:
            resolved_path = target_path.resolve()
            dev_id = int(os.stat(resolved_path).st_dev)
            if self._io_devices is not None:
                self._io_devices[target_path] = dev_id
            if self._backend == "io_uring":
                shared_for_dev = fixed_readers_by_dev.get(dev_id)
                reader = IoUringPackedShardReader(
                    target_path, shared=shared_for_dev, persistent_wave_arena=persistent_wave_arena,
                    zero_copy_reads=zero_copy_reads, opt_flags=self._io_uring_opt_flags,
                    readv_slot_bank=readv_slot_bank,
                )
                if native_victim_select and self._cache.victim_selector is None:
                    self._cache.victim_selector = reader.victim_selector()
                if reader.mode != "legacy" and shared_for_dev is None:
                    fixed_readers_by_dev[dev_id] = reader
                rolling = getattr(reader, "_rolling_ring", None)
                if rolling is not None:
                    entry = rolling_fds_by_ring.setdefault(id(rolling), (rolling, []))
                    entry[1].append(int(reader.fd))
            elif self._backend == "direct_io":
                reader = DirectPackedShardReader(
                    target_path, persistent_wave_arena=persistent_wave_arena, zero_copy_reads=zero_copy_reads,
                )
            elif lossless_pages:
                from .packed_pages import PackedPageReader

                reader = PackedPageReader(target_path)
            else:
                reader = shard_reader(target_path)
            self._metadata_read_bytes += int(getattr(reader, "metadata_read_bytes", 0))
            return dev_id, reader

        indexed = tensor_aliases is None and path.name.endswith(".index.json")
        plan = load_replica_io_plan(path) if self._backend != "gds" and (indexed or tensor_aliases) else None
        raw_replicas = load_packed_shard_replicas(path, local_only=not indexed) if indexed or plan else {}
        from mirai.core.training.residency.worker_affinity import worker_affinity

        paths = chain(shard_paths.values(), chain.from_iterable(raw_replicas.values()))
        self._io_affinity = worker_affinity("IO", devices=(p.stat().st_dev for p in paths if p.is_file()))
        self._replica_validation_bytes = 0
        if plan is not None and not raw_replicas:
            raise ValueError("replica_io requires shard_replicas.")
        if raw_replicas:
            from mirai.core.lineage import sha256_file

            for name, replicas in raw_replicas.items():
                if name not in shard_paths or not replicas:
                    raise ValueError("Invalid replica_io shard.")
                primary = shard_paths[name]
                lanes = {plan.lane_id(primary)} if plan is not None else set()
                original = sha256_file(primary)
                self._replica_validation_bytes += primary.stat().st_size
                admitted = []
                for replica in replicas:
                    if plan is not None:
                        lane = plan.lane_id(replica)
                        if lane in lanes:
                            raise ValueError("Duplicate replica_io lane for one shard.")
                        lanes.add(lane)
                    try:
                        digest = sha256_file(replica)
                        self._replica_validation_bytes += replica.stat().st_size
                    except OSError:
                        if plan is not None:
                            raise
                        warnings.warn(f"Skipping unreadable shard replica: {replica}", RuntimeWarning, stacklevel=2)
                        continue
                    if digest != original:
                        if plan is not None:
                            raise ValueError("replica_io requires byte-identical shard replicas.")
                        warnings.warn(f"Skipping shard replica with SHA256 mismatch: {replica}", RuntimeWarning, stacklevel=2)
                        continue
                    admitted.append(replica)
                raw_replicas[name] = tuple(admitted)
        try:
            for name, shard_path in shard_paths.items():
                primary_dev, reader = _open_shard_reader(shard_path)
                if self._io_devices is not None:
                    self._io_devices[name] = primary_dev
                if lossless_pages:
                    reader.trace_shard = name
                self._shards[name] = reader
                if plan is not None and name in raw_replicas:
                    primary_dev = plan.lane_id(shard_path)
                candidates: list[tuple[int, Path, Any]] = [(primary_dev, shard_path, reader)]
                for replica_path in raw_replicas.get(name, ()):
                    if replica_path.is_file() and replica_path.resolve() != shard_path.resolve():
                        rep_dev, rep_reader = _open_shard_reader(replica_path)
                        if lossless_pages:
                            rep_reader.trace_shard = name
                            rep_reader.share_decodes(reader)
                        self._replica_readers.append(rep_reader)
                        if plan is not None:
                            rep_dev = plan.lane_id(replica_path)
                        candidates.append((rep_dev, replica_path, rep_reader))
                if len(candidates) > 1:
                    if plan is not None and lossless_pages:
                        if all(candidate.starts == reader.starts and all(
                            a[2] == b[2] for a, b in zip(candidate.pages, reader.pages, strict=True)
                        ) for _, _, candidate in candidates[1:]):
                            self._page_stripes.add(name)
                        for lane, _, candidate in candidates:
                            candidate.trace_lane = lane
                    self._shard_candidates[name] = tuple(candidates)
                elif plan is not None and shard_path.resolve().parent in plan.roots:
                    self._profiled_primary[name] = ((plan.lane_id(shard_path), shard_path, reader),)
            for rolling_ring, fds in rolling_fds_by_ring.values():
                if fds:
                    rolling_ring.register_files(fds)
            if self._shard_candidates:
                self._replica_dispatcher = ReplicaAwareDeviceDispatcher(plan=plan)
            self._io_uring_device_queues = len(fixed_readers_by_dev) if self._backend == "io_uring" else 0
        except Exception:
            for rep_reader in self._replica_readers:
                rep_reader.close()
            for shard in self._shards.values():
                shard.close()
            raise
        self._gds: Any | None = None
        self._gds_batch_depth = gds_batch_depth
        self._gds_device: Any | None = None
        workers = max(1, min(int(read_workers), _DEFAULT_READ_WORKERS))
        if self._backend == "gds":
            from .packed_stream_gds import KvikioGdsReader
            from .packed_storage_alignment import GDS_STORAGE_ALIGNMENT_BYTES

            cap = max(
                (max(min(region.nbytes, _MAX_RANGE_BYTES), region.nbytes // region.shape[0])
                 for region in self._regions.values() if region.shape and region.shape[0]),
                default=0,
            )
            alignment = GDS_STORAGE_ALIGNMENT_BYTES
            slot_bytes = ((cap + 2 * alignment - 2) // alignment) * alignment
            try:
                options = {}
                if gds_batch_depth or gds_vram_lookahead_slots or gds_allow_compat:
                    options = dict(
                        batch_depth=gds_batch_depth, vram_lookahead_slots=gds_vram_lookahead_slots,
                        allow_compat=gds_allow_compat, batch_backend=gds_batch_backend,
                    )
                self._gds = KvikioGdsReader(shard_paths, slots=workers, slot_bytes=slot_bytes, **options)
            except Exception:
                for rep_reader in self._replica_readers:
                    rep_reader.close()
                for shard in self._shards.values():
                    shard.close()
                raise
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="mirai-packed-read", initializer=self._io_affinity,
        )
        # A range worker may itself submit stripes. Never wait on its own pool.
        self._stripe_pool = (
            ThreadPoolExecutor(max_workers=min(len(plan.lanes), _DEFAULT_READ_WORKERS),
                               thread_name_prefix="mirai-packed-stripe", initializer=self._io_affinity)
            if plan is not None and self._replica_dispatcher is not None else None
        )
        self._closed = False
        self._cache_epoch = object()
        self._teardown_complete = False
        self._close_lock = threading.Lock()
        self._warmer_closed = False
        self._prefetch_closed = False
        self._executor_closed = False
        self._gds_closed = False
        self._closed_readers: set[int] = set()
        self._stats_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._streams: dict[str, Any] = {}
        self._warm_id_streams: dict[str, Any] = {}
        self._cache_expert_slices = bool(cache_expert_slices)
        self._warm_lock = threading.Lock()
        self._warm_offer_lock = threading.Lock()
        self._warm_wave: tuple[str, frozenset[int], threading.Event] | None = None
        self._warm_joins = self._warm_timeouts = 0
        self._warm_executor: ThreadPoolExecutor | None = None
        self._warm_future: Future[None] | None = None
        self._warm_submitted = 0
        self._warm_reserve = None
        self._transfer_reserve = None
        self._transfer_workers = 1 + depth
        self._warm_capacity = int(cache_capacity_bytes)
        self._warm_dropped = 0
        self._warm_failed = 0
        self._prefetch: Any | None = None
        if depth:
            self._prefetch = PackedStreamPrefetchRing(depth, backward_cache=self._cache if adaptive_backward else None)
        self._uring_fixed_bytes = sum(
            int(reader.fixed_buffer_bytes) for reader in fixed_readers_by_dev.values()
        )
        self._pin_cap_bytes = max(0, _pin_budget_bytes() - self._uring_fixed_bytes)
        self._staging_lock = threading.RLock()
        self._budget_lock = threading.Lock()
        self._window_limit = None
        self._snapshot_limit = None
        self._snapshot_bytes = 0
        self._staging_pool = None
        self._raw_staging = os.environ.get("MIRAI_PACKED_CUDA_ARENA", "") == "raw"
        self._staging_arena = None
        self._staging_arena_device = None
        self._prefetch_dense_lock = threading.RLock()
        self._prefetch_dense_arena = None
        self._prefetch_dense_device = None
        self._prefetch_packed_lock = threading.Lock()
        self._prefetch_packed_arena = None
        self._prefetch_packed_device = None
        self._staging_unavailable = False
        self._readv_reserve = 0
        if readv_slot_bank:
            spare = self._pin_cap_bytes - self._host_staging_plan()[0]
            for reader in fixed_readers_by_dev.values():
                reserved = reader.reserve_readv_pinning(spare)
                spare -= reserved
                self._readv_reserve += reserved
        self._pinned_in_flight = 0
        self._pinned_peak = 0
        self._read_ops = 0
        self._read_bytes = 0
        self._direct_io_read_bytes = 0
        self._direct_pinned_bytes = 0
        self._read_seconds = 0.0
        self._h2d_ops = 0
        self._h2d_bytes = 0
        self._batch_requests = 0
        self._requested_slices = 0
        self._unique_slices = 0
        self._reordered_batches = 0

    def __iter__(self) -> Iterator[str]:
        return iter(self._regions)

    def __len__(self) -> int:
        return len(self._regions)

    def __contains__(self, key: object) -> bool:
        return str(key) in self._regions

    def __getitem__(self, key: str) -> Any:
        region = self._region(key)
        return self._read_region(
            region,
            offset=region.offset,
            shape=region.shape,
            nbytes=region.nbytes,
        )

    def get_slice(self, key: str, index: int) -> Any:
        region = self._region(key)
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        extent = int(region.shape[0])
        resolved = int(index)
        if resolved < 0:
            resolved += extent
        if resolved < 0 or resolved >= extent:
            raise IndexError(index)
        cache_key = packed_stream_cache_key(
            str(key), (resolved,), access="slice"
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached[0]
        generation = self._cache.generation
        slice_nbytes = region.nbytes // max(extent, 1)
        tensor = self._read_region(
            region,
            offset=region.offset + resolved * slice_nbytes,
            shape=region.shape[1:],
            nbytes=slice_nbytes,
        )
        self._publish_read(cache_key, (tensor,), generation)
        return tensor

    def _publish_read(self, cache_key, tensors, generation):
        if not self._cache.put(cache_key, tensors, generation=generation) and generation != self._cache.generation:
            raise RuntimeError("Packed cache invalidated during read.")

    def tensor_nbytes(self, key: str) -> int:
        return int(self._region(key).nbytes)

    def tensor_shape_dtype(self, key: str) -> tuple[tuple[int, ...], str]:
        region = self._region(key)
        return region.shape, region.dtype_name

    @property
    def stream_backend(self) -> str:
        """Expose the selected storage path to consumers with strict I/O contracts."""
        return self._backend

    def invalidate_cache(self) -> None:
        """Discard all cached ranges after an integrity or lineage failure."""
        self._cache_epoch = object()
        self._cache.clear()
        self.cancel_page_prefixes()
        if hasattr(self, "_read_modes"):
            with self._stats_lock:
                self._read_modes.clear()
        if self._prefetch is not None:
            self._prefetch.invalidate()
        if self._gds is not None and self._gds.vram_lookahead_enabled:
            self._gds.invalidate_lookahead()

    @property
    def prefetch_enabled(self) -> bool:
        return self._prefetch is not None

    def _get_slices_to_device_now(
        self,
        key: str,
        indices: Sequence[int],
        *,
        device: Any,
        dtype: Any | None = None,
        _normalized: bool = False,
    ) -> Any:
        key_str = str(key)
        requested = indices if _normalized else self._normalize_indices(key_str, indices)
        if not requested:
            raise ValueError("Packed stream batch requires at least one expert index.")
        strictly_increasing = all(a < b for a, b in zip(requested, requested[1:]))
        if strictly_increasing:
            unique_indices = requested
            reordered = False
            restore_order: tuple[int, ...] | None = None
        else:
            unique_indices = tuple(sorted(set(requested)))
            restore_order = _restore_order(requested, unique_indices)
            reordered = restore_order != tuple(range(len(requested)))
        with self._stats_lock:
            self._batch_requests += 1
            self._requested_slices += len(requested)
            self._unique_slices += len(unique_indices)
            self._reordered_batches += int(reordered)
        target = torch.device(device)
        if self._backend == "gds":
            runs = self._bounded_runs(key_str, unique_indices)
            if restore_order is None:
                restore_order = tuple(range(len(requested)))
            if target.type != "cuda" and not (
                target.type == "cpu" and self._gds_batch_depth and self._gds.allows_cpu_batch
            ):
                raise ValueError(
                    "memory.packed_stream_backend='gds' requires a CUDA target."
                )
            started = time.perf_counter() if self._overlap_telemetry is not None else None
            stream = self._cuda_stream(target) if target.type == "cuda" else None
            target = stream.device if stream is not None else target
            with self._gds_cached_field(key_str, unique_indices, target, stream) as (transfers, order, missing):
                cached = bool(transfers)
                if cached:
                    runs = self._bounded_runs(key_str, missing)
                    if order + missing != unique_indices:
                        restore_order = _restore_order(requested, order + missing)
                        reordered = restore_order != tuple(range(len(requested)))
                if runs and self._gds_batch_depth:
                    transfers.extend(self._read_gds_run_batch(key_str, runs, target))
                elif runs:
                    read = self._read_slice_run_to_device
                    if (request := _request.get()) is not None:
                        read = partial(_run_read, request, read)
                    futures = [
                        self._executor.submit(read, key_str, start, count, target)
                        for start, count in runs
                    ]
                    transfers.extend(future.result() for future in futures)
                if started is not None:
                    self._record_io_wait(key, started)
                transfer = self._assemble_gds_transfers(
                    transfers, target, stream, dtype, restore_order, reordered, copy=cached and len(transfers) == 1,
                )
                return transfer.tensor if stream is None else transfer

        if target.type == "cuda" and self._zero_copy_reads and not reordered and dtype is None:
            stream = self._cuda_stream(target)
            with torch.cuda.stream(stream):
                direct = self._direct_pinned_run(key_str, unique_indices, target, stream)
                if direct is not None:
                    event = torch.cuda.Event(enable_timing=self._cache.adaptive_backward)
                    event.record(stream)
                    return PackedCudaTransfer(direct, event)
        joint = target.type == "cuda" and getattr(self, "_transfer_reserve", None) is not None
        if joint:
            region = self._region(key_str)
            row_bytes = region.nbytes // region.shape[0]
            span = max(1, _MAX_RANGE_BYTES // max(1, row_bytes))
            if len(unique_indices) > span:
                return self._upload_bounded_rows(
                    key_str, region, unique_indices, restore_order if reordered else None, span, target, dtype,
                )
        if self._cache_expert_slices and (self._cache.enabled or joint):
            slabs = None if reordered else self._cached_expert_runs(key_str, unique_indices, sorted_unique=True)
            host_slices = slabs or self._host_expert_slice_tensors(key_str, unique_indices)
            if target.type != "cuda":
                stacked = torch.cat(slabs) if slabs else (
                    torch.stack(list(host_slices), dim=0)
                    if not reordered
                    else torch.stack([host_slices[idx] for idx in restore_order], dim=0)
                )
                return (
                    stacked.to(device=target, dtype=dtype)
                    if dtype is not None
                    else stacked
                )
            ordered_slices = host_slices
            needs_gpu_reorder = reordered
            if reordered and len(requested) == len(unique_indices):
                ordered_slices = tuple(host_slices[idx] for idx in restore_order)
                needs_gpu_reorder = False
            stream = self._cuda_stream(target)
            with torch.cuda.stream(stream):
                stacked, h2d_ops = self._copy_slices_to_contiguous_device(
                    ordered_slices, target, dtype, stream, slab_rows=len(requested) if slabs else None
                )
                if needs_gpu_reorder:
                    try:
                        restore_idx = torch.tensor(
                            restore_order, dtype=torch.long, pin_memory=True
                        ).to(device=target, non_blocking=True)
                    except RuntimeError:
                        restore_idx = torch.as_tensor(
                            restore_order, device=target, dtype=torch.long
                        )
                    stacked = stacked.index_select(0, restore_idx)
                event = torch.cuda.Event(enable_timing=self._cache.adaptive_backward)
                event.record(stream)
            transferred = sum(view.nbytes for view in slabs) if slabs else len(unique_indices) * host_slices[0].nbytes
            _upload(transferred, h2d_ops)
            with self._stats_lock:
                self._h2d_ops += h2d_ops
                self._h2d_bytes += transferred
            return PackedCudaTransfer(stacked, event)
        else:
            runs = self._bounded_runs(key_str, unique_indices)
            cache_key = packed_stream_cache_key(key_str, unique_indices)
            host_tensors = self._cache.get(cache_key)
            if host_tensors is None:
                generation = self._cache.generation
                trace_request = _request.get()
                read = self._read_slice_run
                if trace_request is not None:
                    read = partial(_run_read, trace_request, read)
                futures = [self._executor.submit(read, key_str, start, count) for start, count in runs]
                started = time.perf_counter() if self._overlap_telemetry is not None else None
                host_tensors = tuple(future.result() for future in futures)
                if started is not None:
                    self._record_io_wait(key, started)
                self._publish_read(cache_key, host_tensors, generation)
        if target.type != "cuda":
            stacked = _stack_tensors(host_tensors)
            if reordered:
                stacked = stacked.index_select(
                    0, torch.as_tensor(restore_order, dtype=torch.long)
                )
            return (
                stacked.to(device=target, dtype=dtype)
                if dtype is not None
                else stacked
            )

        stream = self._cuda_stream(target)
        with torch.cuda.stream(stream):
            device_tensors = self._copy_staged_to_device(host_tensors, target, dtype, stream)
            stacked = _stack_tensors(device_tensors)
            if reordered:
                stacked = stacked.index_select(
                    0,
                    torch.as_tensor(
                        restore_order,
                        device=target,
                        dtype=torch.long,
                    ),
                )
            event = torch.cuda.Event(enable_timing=self._cache.adaptive_backward)
            event.record(stream)
        transferred = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in host_tensors
        )
        _upload(transferred, len(host_tensors))
        with self._stats_lock:
            self._h2d_ops += len(host_tensors)
            self._h2d_bytes += transferred
        return PackedCudaTransfer(stacked, event)

    @contextmanager
    def _gds_cached_field(self, key, indices, target, stream):
        if not getattr(self._gds, "vram_lookahead_enabled", False):
            yield [], (), indices
            return
        with self._stream_lock:
            if self._gds_device is not None and self._gds_device != target:
                raise ValueError("GPUDirect Storage lookahead is bound to one device.")
            self._gds_device = target
        cache = self._gds.lookahead_cache(target, stream)
        transfers, order, missing = [], [], indices
        with ExitStack() as leases:
            while missing:
                hit = cache.acquire_rows(key, missing, allow_wait=not transfers)
                if hit is None:
                    break
                tensor, ready, lease = hit
                leases.callback(cache.release_slot, lease)
                rows = lease.key[1]
                if rows == missing:
                    transfers.append(PackedCudaTransfer(tensor, ready))
                    order.extend(rows)
                    missing = ()
                    break
                positions = {row: i for i, row in enumerate(rows)}
                selected = [row for row in missing if row in positions]
                offsets = [positions[row] for row in selected]
                for start, count in _contiguous_runs(offsets, max_count=len(rows)):
                    transfers.append(PackedCudaTransfer(tensor.narrow(0, start, count), ready))
                order.extend(selected)
                missing = tuple(row for row in missing if row not in positions)
            if missing:
                leases.enter_context(cache.prioritize_demand())
            yield transfers, tuple(order), missing

    @staticmethod
    def _assemble_gds_transfers(transfers, target, stream, dtype, restore_order, reordered, *, copy):
        with nullcontext() if stream is None else torch.cuda.stream(stream):
            if stream is not None:
                for transfer in transfers:
                    stream.wait_event(transfer.ready)
                    if not copy:
                        transfer.tensor.record_stream(stream)
            stacked = _stack_tensors([transfer.tensor for transfer in transfers])
            if dtype is not None:
                stacked = stacked.to(dtype=dtype, copy=copy and not reordered)
            elif copy and not reordered:
                stacked = stacked.clone()
            if reordered:
                stacked = stacked.index_select(
                    0, torch.as_tensor(restore_order, device=target, dtype=torch.long),
                )
            event = None
            if stream is not None:
                event = torch.cuda.Event()
                event.record(stream)
        return PackedCudaTransfer(stacked, event)

    @contextmanager
    def borrow_cuda_weight(self, shape, *, dtype, device):
        with self.borrow_cuda_weight_lease(shape, dtype=dtype, device=device) as (tensor, _):
            yield tensor

    @contextmanager
    def borrow_cuda_weight_lease(self, shape, *, dtype, device):
        target = torch.device(device)
        if not self._raw_staging or target.type != "cuda":
            yield None, None
            return
        size = torch.Size(shape).numel() * torch.empty((), device="meta", dtype=dtype).element_size()
        if size > _MAX_RANGE_BYTES:
            yield None, None
            return
        # A demand consumer may wait for a prefetch worker that uses staging.
        lock = self._prefetch_dense_lock if self.prefetch_enabled else self._staging_lock
        with lock:
            if self._closed:
                raise RuntimeError("Packed stream mapping is closed.")
            stream = torch.cuda.current_stream(target)
            arena = (
                self._cuda_prefetch_dense_arena(target, stream)
                if self.prefetch_enabled else self._cuda_staging_arena(target, stream)
            )
            with self._borrow_cuda_slot(arena, stream, context="borrow_cuda_weight") as (slot, lease):
                yield slot[:size].view(dtype).view(shape), lease

    @staticmethod
    @contextmanager
    def _borrow_cuda_slot(arena, stream, *, context):
        from .fixed_cuda_arena import current_scoped_weight_borrow_scope

        checked = getattr(arena, "lease_checked", None)
        checked_context = checked(stream) if callable(checked) else None
        if not isinstance(checked_context, AbstractContextManager):
            with arena.lease(stream) as slot, StreamingPackedTensorMapping._drain_on_error(stream):
                yield slot, None
            return

        scope = current_scoped_weight_borrow_scope()
        with checked_context as lease, StreamingPackedTensorMapping._drain_on_error(stream):
            if scope is not None:
                scope.enter_lease(lease)
            try:
                lease.assert_valid(f"{context}.enter")
                if scope is not None:
                    scope.record_generation_check()
                yield lease.storage, lease
                lease.assert_valid(f"{context}.exit")
                if scope is not None:
                    scope.record_generation_check()
            finally:
                if scope is not None:
                    scope.exit_lease(lease)

    def active_cuda_arena_leases(self) -> int:
        return sum(
            getattr(arena, "active_leases", 0)
            for arena in (self._staging_arena, self._prefetch_dense_arena, self._prefetch_packed_arena)
        )

    @property
    def cuda_weight_slot_bytes(self) -> int:
        return _MAX_RANGE_BYTES if self._raw_staging else 0

    @contextmanager
    def borrow_packed_fields(self, keys, indices, *, device):
        """Supply short-lived packed fields on the current CUDA stream."""
        cache = _layer_rows.get()
        observer = _row_observer.get()
        trace = _traffic.get()
        if observer is not None:
            observer = observer.callback
        if trace is not None:
            trace = trace.callback
        storage = _storage.get()
        if cache is not None or observer is not None or trace is not None or storage is not None:
            keys, indices = tuple(keys), tuple(indices)
            if self._closed:
                raise RuntimeError("Packed stream mapping is closed.")
            if observer is not None and keys and indices:
                observer(self, keys, indices)
            if (trace is not None or storage is not None) and keys and indices:
                borrow = cache.borrow(self, keys, indices, device) if cache is not None else (
                    self._borrow_fields_uncached(keys, indices, device=device)
                )
                with ExitStack() as leases:
                    with (storage.acquire(self, keys, indices, device, trace) if storage is not None
                          else trace(self, keys, indices, device)):
                        values = leases.enter_context(borrow)
                    yield values
                return
            if cache is not None and keys and indices:
                with cache.borrow(self, keys, indices, device) as values:
                    yield values
                return
        with self._borrow_fields_uncached(keys, indices, device=device) as values:
            yield values

    def _stage_owned_fields(self, keys, rows, target, stream, remaining):
        """Assemble cacheable fields directly into one owned device allocation."""
        if self._gds is not None or self.prefetch_enabled or not self._cache_expert_slices or not self._cache.enabled:
            return None
        size = 0
        layout = []
        for key in keys:
            region = self._region(key)
            if not region.shape or not region.shape[0]:
                return None
            row_bytes = region.nbytes // region.shape[0]
            offset = (size + 15) // 16 * 16
            size = offset + len(rows) * row_bytes
            if not row_bytes or size > min(remaining, _MAX_RANGE_BYTES):
                return None
            layout.append((key, region, row_bytes, offset))
        with self._staging_lock:
            pool = self._pinned_staging_pool()
            if pool is None:
                return None
            sources, offsets = [], []
            used = 0
            for key, region, row_bytes, offset in layout:
                if offset > used:
                    offsets.append(used)
                    sources.append(torch.zeros(offset - used, dtype=torch.uint8, device="cpu"))
                ids = self._normalize_indices(key, rows)
                slabs = self._cached_expert_runs(key, ids)
                if slabs:
                    sources.extend(slabs)
                    positions, used = self._slice_offsets(slabs, offset)
                    offsets.extend(positions)
                else:
                    unique = tuple(sorted(set(ids)))
                    values = dict(zip(unique, self._host_expert_slice_tensors(key, unique), strict=True))
                    sources.extend(values[idx] for idx in ids)
                    offsets.extend(offset + i * row_bytes for i in range(len(ids)))
                    used = offset + len(ids) * row_bytes
            flat = torch.empty(size, dtype=torch.uint8, device=target)
            ops = pool.copy_coalesced_into(sources, flat, offsets, stream=stream, total_bytes=size)
            _upload(size, ops)
            with self._stats_lock:
                self._h2d_ops += ops
                self._h2d_bytes += size
        fields = [
            flat[offset:offset + len(rows) * stride].view(torch_dtype(region.dtype_name)).view(
                len(rows), *region.shape[1:]
            )
            for _, region, stride, offset in layout
        ]
        return fields, size

    @contextmanager
    def _borrow_fields_uncached(self, keys, indices, *, device, return_ownership: bool = False):
        target = torch.device(device)
        if not self._raw_staging or target.type != "cuda":
            values = [self.get_slices_to_device(key, indices, device=target) for key in keys]
            may_alias = (
                (target.type == "cpu" and self._cache.enabled and not self._cache_expert_slices)
                or (target.type == "cuda" and self._zero_copy_reads)
            )
            yield [(t, may_alias) for t in values] if return_ownership else values
            return

        indices = tuple(indices)
        layout = {}
        size = 0
        for key in keys:
            region = self._region(key)
            if not region.shape:
                raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
            size = (size + 15) // 16 * 16
            nbytes = region.nbytes // max(region.shape[0], 1) * len(indices)
            layout[key] = region, size, nbytes
            size += nbytes
        prefetched = self.prefetch_enabled
        lock = self._prefetch_dense_lock if prefetched else self._staging_lock
        with lock, ExitStack() as leases:
            if self._closed:
                raise RuntimeError("Packed stream mapping is closed.")
            gds_batch_views = self._try_borrow_gds_field_group(keys, indices, target, leases)
            if gds_batch_views is not None:
                yield [(t, True) for t in gds_batch_views] if return_ownership else gds_batch_views
                return
            slot = None

            def fill_on_miss(key, requested):
                nonlocal slot
                if self._gds is not None:
                    borrowed_gds = self._try_borrow_gds_field(
                        key, requested, target, leases, allow_batch_borrow=False
                    )
                    if borrowed_gds is not None:
                        return borrowed_gds
                if slot is None:
                    with self._staging_lock:
                        stream = torch.cuda.current_stream(target)
                        arena = self._cuda_staging_arena(target, stream)
                        slot, _ = leases.enter_context(
                            self._borrow_cuda_slot(arena, stream, context="borrow_packed_fields")
                        )
                region, offset, nbytes = layout[key]
                return self._fill_packed_slot(key, region, requested, slot[offset:], target, nbytes)

            fill = fill_on_miss if size <= _MAX_RANGE_BYTES else None
            items = [
                leases.enter_context(self._borrow_slices_to_device(key, indices, device=target, on_miss=fill))
                for key in keys
            ]
            yield items if return_ownership else [t for t, _ in items]

    def get_slices_to_device(self, key, indices, *, device, dtype=None, claim=None):
        if self._raw_staging and self.prefetch_enabled:
            with self._prefetch_dense_lock:
                if self._closed:
                    raise RuntimeError("Packed stream mapping is closed.")
                return super().get_slices_to_device(key, indices, device=device, dtype=dtype, claim=claim)
        return super().get_slices_to_device(key, indices, device=device, dtype=dtype, claim=claim)

    def prefetch_packed_fields(self, keys, indices, *, device):
        """Match the exact residual request that scoped borrow will consume."""
        keys = tuple(keys)
        if not keys:
            return
        target = torch.device(device)
        rows = self._normalize_indices(keys[0], indices)
        if _layer_fields.get():
            keys = tuple(key for key in keys if not self._union_covers(key, rows, target))
            if not keys:
                return
        cache = _layer_rows.get()
        if cache is not None:
            stream = torch.cuda.current_stream(target) if target.type == "cuda" else None
            owners = cache.owners.get((self._cache_epoch, keys, target, stream))
            if owners and any(row in owners for row in rows):
                rows = tuple(dict.fromkeys(row for row in rows if row not in owners))
                if not rows:
                    return
        for key in keys:
            self.prefetch_slices_to_device(key, rows, device=target)

    def prefetch_slices_to_device(
        self, key, indices, *, device, dtype=None, lookahead=False, lookahead_distance: int | None = None, claim=None,
    ):
        target = torch.device(device)
        if not self._raw_staging or self._prefetch is None or target.type != "cuda" or dtype is not None:
            return super().prefetch_slices_to_device(
                key, indices, device=device, dtype=dtype, lookahead=lookahead,
                lookahead_distance=lookahead_distance, claim=claim,
            )
        requested = self._normalize_indices(str(key), indices)
        if not requested:
            raise ValueError("Packed stream prefetch requires at least one expert.")
        region = self._region(str(key))
        nbytes = region.nbytes // region.shape[0] * len(requested)
        if nbytes > _MAX_RANGE_BYTES:
            return super().prefetch_slices_to_device(
                key, indices, device=device, dtype=dtype, lookahead=lookahead,
                lookahead_distance=lookahead_distance, claim=claim,
            )
        return self._prefetch.submit(
            packed_prefetch_identity(str(key), requested, device=target, dtype=None),
            self._prefetch_loader(
                str(key), requested, target,
                lambda: self._load_prefetched_slot(str(key), region, requested, target, nbytes),
            ),
            discard=lambda transfer: transfer.release() if transfer is not None else None,
            lookahead=lookahead, lookahead_distance=lookahead_distance, claim=claim,
        )

    def _load_prefetched_slot(self, key, region, indices, target, nbytes):
        from .fixed_cuda_arena import FixedCudaArena

        producer = self._cuda_stream(target)
        with self._prefetch_packed_lock:
            if self._prefetch_packed_arena is None:
                self._prefetch_packed_arena = FixedCudaArena(
                    device=target, slots=_CUDA_STAGING_SLOTS, slot_bytes=_MAX_RANGE_BYTES, alignment=4096,
                )
                self._prefetch_packed_device = producer.device
            elif self._prefetch_packed_device != producer.device:
                raise ValueError("Packed CUDA prefetch slots are bound to one device.")
            arena = self._prefetch_packed_arena
        with torch.cuda.stream(producer), ExitStack() as ownership:
            lease = ownership.enter_context(arena.lease_checked(producer, wait=False, prefer_ready=True))
            if lease is None:
                return None
            with self._drain_on_error(producer):
                tensor = self._fill_packed_slot(key, region, indices, lease.storage, target, nbytes)
                ready = torch.cuda.Event(enable_timing=self._cache.adaptive_backward)
                ready.record(producer)
            return PackedCudaSlotTransfer(tensor, ready, producer, ownership.pop_all().close, lease)

    def _try_borrow_gds_field_group(self, keys, indices, target, leases: ExitStack):
        """Atomically borrow zero-D2D GDS batch slots for an entire field group."""
        if (
            self._gds is None
            or self.prefetch_enabled
            or getattr(self._gds, "vram_lookahead_enabled", False)
            or not getattr(self, "_gds_batch_depth", 0)
            or not hasattr(self._gds, "borrow_batch_device")
        ):
            return None
        key_list = list(keys)
        if not key_list or len(key_list) > int(self._gds.batch_depth):
            return None
        requests: list[GdsBatchReadRequest] = []
        meta: list[tuple[Any, int, int]] = []
        for key in key_list:
            requested = self._normalize_indices(str(key), indices)
            unique_indices = tuple(sorted(set(requested)))
            if _restore_order(requested, unique_indices) != tuple(range(len(requested))):
                return None
            runs = self._bounded_runs(str(key), unique_indices)
            if len(runs) != 1:
                return None
            region = self._region(str(key))
            slice_bytes = region.nbytes // region.shape[0]
            start, count = runs[0]
            nbytes = count * slice_bytes
            requests.append(
                GdsBatchReadRequest(
                    region.shard, region.offset + start * slice_bytes, nbytes, None
                )
            )
            meta.append((region, count, nbytes))
        transfers = leases.enter_context(
            self._gds.borrow_batch_device(requests, device=target, wait=False)
        )
        if transfers is None:
            return None
        consumer = torch.cuda.current_stream(target)
        views = []
        total_bytes = 0
        for transfer, (region, count, nbytes) in zip(transfers, meta, strict=True):
            if transfer.ready is not None:
                consumer.wait_event(transfer.ready)
            total_bytes += nbytes
            views.append(
                transfer.tensor.view(torch_dtype(region.dtype_name)).reshape(
                    count, *region.shape[1:]
                )
            )
        with self._stats_lock:
            self._read_ops += len(views)
            self._read_bytes += total_bytes
        return views

    def _try_borrow_gds_field(
        self, key, requested, target, leases: ExitStack, *, allow_batch_borrow: bool = True
    ):
        """Return a zero-D2D view from GDS lookahead or GDS batch slots when safe."""
        unique_indices = tuple(sorted(set(requested)))
        restore_order = _restore_order(requested, unique_indices)
        if restore_order != tuple(range(len(requested))):
            return None
        stream = self._cuda_stream(target)
        consumer = torch.cuda.current_stream(target)
        if getattr(self._gds, "vram_lookahead_enabled", False):
            cache = self._gds.lookahead_cache(stream.device, stream)
            hit = cache.acquire_demand((key, unique_indices))
            if hit is not None:
                tensor, ready, lease = hit
                try:
                    if ready is not None:
                        consumer.wait_event(ready)
                except BaseException:
                    cache.release_slot(lease)
                    raise

                def _release_lookahead() -> None:
                    try:
                        done = torch.cuda.Event()
                        done.record(consumer)
                        stream.wait_event(done)
                    except BaseException:
                        try:
                            consumer.synchronize()
                        except BaseException:
                            cache.release_slot(lease, quarantine=consumer)
                            raise
                        cache.release_slot(lease)
                        raise
                    cache.release_slot(lease)

                leases.callback(_release_lookahead)
                return tensor
            return None
        if allow_batch_borrow and getattr(self, "_gds_batch_depth", 0) and hasattr(self._gds, "borrow_batch_device"):
            runs = self._bounded_runs(key, unique_indices)
            if len(runs) == 1:
                region = self._region(key)
                slice_bytes = region.nbytes // region.shape[0]
                start, count = runs[0]
                nbytes = count * slice_bytes
                request = GdsBatchReadRequest(
                    region.shard, region.offset + start * slice_bytes, nbytes, None
                )
                transfers = leases.enter_context(
                    self._gds.borrow_batch_device([request], device=target, wait=False)
                )
                if transfers is None:
                    return None
                transfer = transfers[0]
                if transfer.ready is not None:
                    consumer.wait_event(transfer.ready)
                with self._stats_lock:
                    self._read_ops += 1
                    self._read_bytes += nbytes
                return transfer.tensor.view(torch_dtype(region.dtype_name)).reshape(
                    count, *region.shape[1:]
                )
        if not getattr(self, "_gds_batch_depth", 0) and hasattr(self._gds, "borrow_device"):
            runs = self._bounded_runs(key, unique_indices)
            if len(runs) == 1:
                region = self._region(key)
                slice_bytes = region.nbytes // region.shape[0]
                start, count = runs[0]
                nbytes = count * slice_bytes
                transfer = leases.enter_context(
                    self._gds.borrow_device(
                        region.shard,
                        offset=region.offset + start * slice_bytes,
                        nbytes=nbytes,
                        device=target,
                        wait=False,
                    )
                )
                if transfer is None:
                    return None
                if transfer.ready is not None:
                    consumer.wait_event(transfer.ready)
                with self._stats_lock:
                    self._read_ops += 1
                    self._read_bytes += nbytes
                return transfer.tensor.view(torch_dtype(region.dtype_name)).reshape(
                    count, *region.shape[1:]
                )
        return None

    def _direct_pinned_run(self, key, ids, target, stream, *, slot=None):
        if self._backend != "direct_io" or self._cache.enabled or not ids:
            return None
        start = ids[0]
        if start < 0 or any(index != start + i for i, index in enumerate(ids)):
            return None
        region = self._region(key)
        if start + len(ids) > region.shape[0]:
            return None
        row_bytes = region.nbytes // region.shape[0]
        offset = region.offset + start * row_bytes
        size = len(ids) * row_bytes
        reader = self._shards[region.shard]
        if not reader.supports_zero_copy_window(offset, size):
            return None
        with self._staging_lock:
            pool = self._pinned_staging_pool()
            if pool is None:
                return None
            out = torch.empty(size, dtype=torch.uint8, device=target) if slot is None else slot[:size]

            def read(buffer, relative):
                started = time.perf_counter()
                read_ops = 1
                if self._stripe_pool is not None and region.shard in self._shard_candidates:
                    read_ops, physical = self._read_striped(
                        region.shard, [(buffer.cast("B"), offset + relative)], "high",
                    )
                else:
                    with self._select_shard_reader(region.shard, buffer.nbytes) as shard:
                        physical = shard.readinto(buffer, offset + relative)
                    if (request := _request.get()) is not None:
                        request.read(region.shard, offset + relative, buffer.nbytes, physical, started)
                elapsed = time.perf_counter() - started
                if self._overlap_telemetry is not None:
                    self._record_io_wait(key, started)
                with self._stats_lock:
                    self._read_ops += read_ops
                    self._read_bytes += buffer.nbytes
                    self._direct_io_read_bytes += physical
                    self._read_seconds += elapsed

            ops = pool.read_aligned_into(out, read, alignment=reader.alignment.alignment_bytes, stream=stream)
            if not ops:
                return None
        _upload(size, ops)
        with self._stats_lock:
            self._h2d_ops += ops
            self._h2d_bytes += size
            self._direct_pinned_bytes += size
        return out.view(torch_dtype(region.dtype_name)).reshape(len(ids), *region.shape[1:])

    def _fill_packed_slot(self, key, region, indices, slot, target, nbytes):
        if self._gds is not None:
            if getattr(self._gds, "vram_lookahead_enabled", False):
                transfer = self._get_slices_to_device_now(key, indices, device=target)
                consumer = torch.cuda.current_stream(target)
                consumer.wait_event(transfer.ready)
                transfer.tensor.record_stream(consumer)
                dest = slot[:nbytes].view(transfer.tensor.dtype).view(transfer.tensor.shape)
                dest.copy_(transfer.tensor)
                return dest
            return self._read_borrowed_gds_field(key, region, indices, slot, target)
        if getattr(self, "_zero_copy_reads", False) and self._backend == "direct_io":
            direct = self._direct_pinned_run(key, indices, target, torch.cuda.current_stream(target), slot=slot)
            if direct is not None:
                return direct
        if getattr(self, "_cache_expert_slices", False) and (
            self._cache.enabled or getattr(self, "_transfer_reserve", None) is not None
        ):
            requested = self._normalize_indices(key, indices)
            ordered = self._cached_expert_runs(key, requested)
            if ordered:
                shape = ordered[0].shape[1:]
            else:
                unique_indices = tuple(sorted(set(requested)))
                host_slices = self._host_expert_slice_tensors(key, unique_indices)
                slice_map = dict(zip(unique_indices, host_slices, strict=True))
                ordered = [slice_map[idx] for idx in requested]
                shape = ordered[0].shape
            tensor = slot[:nbytes].view(ordered[0].dtype).reshape(len(requested), *shape)
            ops = self._upload_packed_slices_to_slot(ordered, slot[:nbytes], target)
            _upload(nbytes, ops)
            with self._stats_lock:
                self._h2d_ops += ops
                self._h2d_bytes += nbytes
            return tensor
        source = self._get_slices_to_device_now(key, indices, device="cpu")
        tensor = slot[:nbytes].view(source.dtype).view(source.shape)
        self._upload_packed_slot(source, tensor, target)
        _upload(nbytes, 1)
        with self._stats_lock:
            self._h2d_ops += 1
            self._h2d_bytes += nbytes
        return tensor

    def _upload_bounded_rows(self, key, region, rows, restore, span, target, dtype):
        """Release each host wave before reading the next, even at zero cache capacity."""
        epoch = self.prediction_epoch
        stream = self._cuda_stream(target)
        with torch.cuda.stream(stream):
            result = torch.empty(
                (len(rows), *region.shape[1:]), dtype=torch_dtype(region.dtype_name), device=target,
            )
            for start in range(0, len(rows), span):
                ids = rows[start:start + span]
                slices = self._cached_expert_runs(key, ids, sorted_unique=True) or self._host_expert_slice_tensors(
                    key, ids
                )
                flat = result[start:start + span].view(-1).view(torch.uint8)
                ops = self._upload_packed_slices_to_slot(slices, flat, target)
                del slices
                _upload(flat.numel(), ops)
                with self._stats_lock:
                    self._h2d_bytes += flat.numel()
                    self._h2d_ops += ops
                if self.prediction_epoch != epoch:
                    raise RuntimeError("Packed cache invalidated during a multi-wave upload.")
            if restore is not None:
                result = result.index_select(0, torch.as_tensor(restore, device=target, dtype=torch.long))
            if dtype is not None:
                result = result.to(dtype=dtype)
            ready = torch.cuda.Event(enable_timing=self._cache.adaptive_backward)
            ready.record(stream)
        return PackedCudaTransfer(result, ready)

    def _upload_packed_slices_to_slot(self, slices, flat_slot, target) -> int:
        consumer = torch.cuda.current_stream(target)
        producer = self._cuda_stream(target)
        if producer != consumer:
            producer.wait_stream(consumer)
        offsets, total_bytes = self._slice_offsets(slices)
        try:
            with self._staging_lock, torch.cuda.stream(producer):
                pool = self._pinned_staging_pool()
                if pool is None:
                    with self._h2d_scope(producer):
                        for offset, src in zip(offsets, slices, strict=True):
                            flat_slot[offset : offset + src.nbytes].copy_(
                                src.view(-1).view(torch.uint8)
                            )
                        ops = len(slices)
                else:
                    ops = pool.copy_coalesced_into(
                        list(slices),
                        flat_slot,
                        offsets,
                        stream=producer,
                        total_bytes=total_bytes,
                    )
            if producer != consumer:
                consumer.wait_stream(producer)
            return max(int(ops), 1)
        except BaseException:
            producer.synchronize()
            raise

    def _upload_packed_slot(self, source, tensor, target):
        consumer = torch.cuda.current_stream(target)
        producer = self._cuda_stream(target)
        if producer != consumer:
            producer.wait_stream(consumer)
        try:
            with self._staging_lock, torch.cuda.stream(producer):
                pool = self._pinned_staging_pool()
                if pool is None:
                    with self._h2d_scope(producer):
                        tensor.copy_(source)
                else:
                    pool.copy_into([source], [tensor], stream=producer)
            if producer != consumer:
                consumer.wait_stream(producer)
        except BaseException:
            producer.synchronize()
            raise

    def _read_borrowed_gds_field(self, key, region, indices, slot, device):
        requested = self._normalize_indices(key, indices)
        if not requested:
            raise ValueError("Packed stream batch requires at least one expert index.")
        slice_bytes = region.nbytes // region.shape[0]
        destination = slot[:len(requested) * slice_bytes]
        runs = self._bounded_runs(key, requested)
        if getattr(self, "_gds_batch_depth", 0):
            self._read_gds_run_batch(key, runs, device, destination=destination)
            return destination.view(torch_dtype(region.dtype_name)).reshape(len(requested), *region.shape[1:])
        cursor = 0
        transfers = []
        for start, count in runs:
            nbytes = count * slice_bytes
            with self._demand(region.shard):
                transfer = self._gds.read_device(
                    region.shard, offset=region.offset + start * slice_bytes, nbytes=nbytes, device=device,
                    destination=destination[cursor:cursor + nbytes],
                )
                if transfer is not None:
                    transfers.append(transfer)
            cursor += nbytes
            with self._stats_lock:
                self._read_ops += 1
                self._read_bytes += nbytes
        check_gds_destinations(transfers)
        return destination.view(torch_dtype(region.dtype_name)).reshape(len(requested), *region.shape[1:])

    def _read_gds_run_batch(self, key, runs, device, *, destination=None, cancelled=None):
        region = self._region(key)
        slice_bytes = region.nbytes // region.shape[0]
        requests = []
        cursor = 0
        for start, count in runs:
            nbytes = count * slice_bytes
            dest = None if destination is None else destination[cursor:cursor + nbytes]
            requests.append(GdsBatchReadRequest(region.shard, region.offset + start * slice_bytes, nbytes, dest))
            cursor += nbytes
        if cancelled is None:
            with self._demand(region.shard):
                transfers = self._gds.read_batch_device(requests, device=device)
        else:
            transfers = self._gds.read_batch_device(requests, device=device, cancelled=cancelled)
        with self._stats_lock:
            self._read_ops += len(runs)
            self._read_bytes += cursor
        return [
            PackedCudaTransfer(
                transfer.tensor.view(torch_dtype(region.dtype_name)).reshape(count, *region.shape[1:]),
                transfer.ready,
            )
            for (_, count), transfer in zip(runs, transfers, strict=True)
        ]

    def limit_weight_cache(self, available: int | None) -> None:
        if not self._cache_expert_slices or self._gds is not None:
            raise ValueError("Joint host budgeting requires host-backed expert slice caching.")
        with self._budget_lock:
            limit = self._snapshot_limit if available is None else available
            if self._snapshot_limit is not None:
                limit = min(limit, self._snapshot_limit)
            self._cache.limit_capacity(limit)
            self._window_limit = available

    def pending_snapshot_bytes(self) -> int:
        with self._budget_lock:
            return self._snapshot_bytes

    def reserve_snapshot(self, size: int, joint_bytes: int):
        """Reserve a single checkpoint between steps until serialization finishes."""
        limit = joint_bytes - self.reserved_host_io_bytes() - size
        if size < 0 or limit < 0:
            raise MemoryError("Checkpoint snapshot exceeds the joint host RAM budget.")
        with self._budget_lock:
            if self._window_limit is not None or self._snapshot_limit is not None:
                raise RuntimeError("Checkpoint reservation requires an idle layerwise budget.")
            self._cache.limit_capacity(limit)
            self._snapshot_limit = limit
            self._snapshot_bytes = size

        def release():
            with self._budget_lock:
                # A concurrent step already subtracted this snapshot from
                # its window. Never increase its active cache allowance.
                if self._window_limit is None:
                    self._cache.limit_capacity(None)
                self._snapshot_limit = None
                self._snapshot_bytes = 0

        return release

    def layer_prefetch_fits(self, key: str, count: int) -> bool:
        region = self._region(key)
        return region.nbytes // max(1, region.shape[0]) * count <= _MAX_RANGE_BYTES

    @contextmanager
    def protect_forward_fields(self, fields: Sequence[str]) -> Iterator[None]:
        if self._cache_expert_slices and self._gds is None:
            with self._cache.protect_active_fields(fields):
                yield
        else:
            yield

    @contextmanager
    def hold_expert_slices(self, requests: Mapping[str, Sequence[int]]) -> Iterator[None]:
        """Protect the current layer against concurrent speculative cache fills."""
        if not self._cache_expert_slices or not self._cache.enabled or self._cache.static_pin:
            yield
            return
        total = 0
        for key, ids in requests.items():
            region = self._region(key)
            total += region.nbytes // max(1, region.shape[0]) * len(ids)
            if total > self._cache.capacity_bytes:
                # Leave room for rolling demand when a full layer cannot fit.
                yield
                return
        keys = tuple(
            packed_stream_cache_key(key, (idx,), access="slice")
            for key, ids in requests.items() for idx in ids
        )
        with self._cache.reservation(keys):
            yield

    def _cached_expert_runs(self, key, ids, *, sorted_unique=False):
        if not self._cache.share_runs or len(ids) < 2 or getattr(self, "_warm_wave", None) is not None:
            return None
        if sorted_unique and ids[-1] - ids[0] + 1 == len(ids):
            return self._cache.cached_slice_runs(str(key), ((ids[0], len(ids)),))
        runs = _contiguous_runs(ids, max_count=len(ids))
        if len(runs) == len(ids) or any(
            start + count >= following for (start, count), (following, _) in zip(runs, runs[1:])
        ):
            return None
        return self._cache.cached_slice_runs(str(key), runs)

    @staticmethod
    def _slice_offsets(slices, start=0):
        offsets = []
        for source in slices:
            offsets.append(start)
            start += source.nbytes
        return offsets, start

    def _host_expert_slice_tensors(self, key, indices) -> tuple[Any, ...]:
        region = self._region(key)
        slice_nbytes = region.nbytes // max(int(region.shape[0]), 1)
        wave = getattr(self, "_warm_wave", None)
        if wave is None:
            return self._cache.load_slice_rows(
                key,
                indices,
                slice_nbytes,
                lambda missing: self._read_expert_rows(key, missing, slice_nbytes, priority="high"),
            )
        key_str = str(key)
        cache_keys = {index: ("slice", key_str, (index,)) for index in indices}
        with self._cache.reservation(tuple(cache_keys.values()), deduplicated=True):
            # Only join an already issued physical wave. A queued job may depend
            # on the very worker requesting this row. Demand always retries.
            if self._cache.adaptive_backward:
                self._cache.mark_demand(cache_keys.values())
            if wave[0] == key and any(
                idx in wave[1] and not self._cache.contains(cache_key)
                for idx, cache_key in cache_keys.items()
            ):
                started = time.perf_counter()
                completed = wave[2].wait(timeout=0.010)
                self._record_io_wait(key, started)
                with self._warm_lock:
                    self._warm_joins += int(completed)
                    self._warm_timeouts += int(not completed)
            tensors = self._cache.load_rows(
                cache_keys, slice_nbytes,
                lambda missing: self._read_expert_rows(key, missing, slice_nbytes, priority="high"),
            )
            return tuple(tensors[index] for index in indices)

    def _plan_expert_reads(self, key, runs, row_bytes, gap, priority, extra_limit):
        epoch = self._cache_epoch
        plan = ExpertReadPlan.build(runs, row_bytes, gap, extra_limit=extra_limit)
        mode = "full" if len(plan.runs) == 1 else "mixed" if plan.extra_bytes else "sparse"
        lane = (key, priority)
        with self._stats_lock:
            previous, pending = self._read_modes.get(lane, (None, None))
        # A marginal saving must recur before switching. Replan from current
        # misses even during a hold, never replay a previous set of extents.
        saved = len(runs) - len(plan.runs)
        hold = (saved and previous in ("sparse", "mixed") and previous != mode
                and pending != mode and plan.extra_bytes * 8 > saved * gap * 7)
        if hold:
            conservative = ExpertReadPlan.build(runs, row_bytes, gap * 7 // 8, extra_limit=extra_limit)
            actual = "mixed" if conservative.extra_bytes else "sparse"
            hold = actual == previous
            if hold:
                plan = conservative
        with self._stats_lock:
            if epoch is self._cache_epoch:
                self._read_modes[lane] = (previous, mode) if hold else (mode, None)
            self._read_counts[previous if hold else mode] += 1
            self._read_counts["held"] += int(hold)
            self._merged_requests += len(runs) - len(plan.runs)
            self._merged_extra_bytes += plan.extra_bytes
        return plan

    def _read_expert_rows(self, key, missing, row_bytes, *, priority):
        runs = self._bounded_runs(key, missing)
        if not runs:
            return
        scope = _layer_rows.get()
        if priority == "high" and scope is not None and scope.return_costs and len(runs) == 1:
            start, count = runs[0]
            restored = scope.restore_host_run(self, key, start, count, row_bytes)
            if restored is not None:
                with self._stats_lock:
                    self._return_bytes = getattr(self, "_return_bytes", 0) + count * row_bytes
                    self._return_ops = getattr(self, "_return_ops", 0) + 1
                if self._cache.share_runs:
                    yield start, restored
                else:
                    for offset, row in enumerate(restored):
                        yield start + offset, row if count == 1 or self._cache.defer_row_copy else row.clone()
                return
        budget = _MAX_RANGE_BYTES
        if priority == "low":
            budget = min(budget, max(self._cache.capacity_bytes // 2, 1))
        gap = getattr(self, "_expert_read_gap_bytes", 0)
        selected = None
        if gap and len(runs) > 1:
            bounded = priority == "low" or getattr(self, "_transfer_reserve", None) is not None
            extra_limit = max(0, budget - len(missing) * row_bytes) if bounded else budget
            plan = self._plan_expert_reads(key, runs, row_bytes, gap, priority, extra_limit)
            if plan.extra_bytes:
                selected = set(missing)
                runs = plan.runs
        # Keep complete reads intact for shared cache admission.
        if priority != "low" and getattr(self, "_backend", None) == "io_uring":
            budget = sum(count for _, count in runs) * row_bytes
        begin = 0
        while begin < len(runs):
            if priority == "low" and (self._closed or not self._cache.enabled):
                return
            end = begin + 1
            size = runs[begin][1] * row_bytes
            while end < len(runs) and size + runs[end][1] * row_bytes <= budget:
                size += runs[end][1] * row_bytes
                end += 1
            batch = runs[begin:end]
            done = None
            if priority == "low":
                done = threading.Event()
                members = frozenset(
                    idx for start, count in batch for idx in range(start, start + count)
                    if selected is None or idx in selected
                )
                self._warm_wave = (key, members, done)
            try:
                if priority == "low" and _traffic.get() is not None:
                    with trace_warm_read(self, key, members):
                        loaded = self._read_slice_run_batch(key, batch, priority=priority)
                else:
                    loaded = self._read_slice_run_batch(key, batch, priority=priority)
                for (start, count), rows in zip(batch, loaded, strict=True):
                    if priority == "low" and self._closed:
                        return
                    if not self._cache.share_runs:
                        for offset, row in enumerate(rows):
                            if selected is None or start + offset in selected:
                                yield start + offset, row if count == 1 or self._cache.defer_row_copy else row.clone()
                        del row
                    else:
                        yield start, rows
                del loaded, rows
            finally:
                if done is not None:
                    self._warm_wave = None
                    done.set()
            begin = end

    def _host_expert_slice_batch(self, key, indices):
        return torch.stack(list(self._host_expert_slice_tensors(key, indices)))

    @property
    def prediction_epoch(self):
        return self._cache_epoch, self._cache.generation

    @property
    def host_slice_cache_enabled(self):
        return self._cache_expert_slices and self._cache.enabled and self._gds is None

    def host_ready_groups(self, fields, groups):
        """Snapshot complete local groups without starting reads or changing LRU state."""
        if not fields or not self._cache_expert_slices:
            return frozenset()
        return frozenset(group for group in groups if all(
            self._cache.contains(packed_stream_cache_key(field, (group,), access="slice"))
            for field in fields
        ))

    def ready_segment_order(self, fields, segments):
        """Prioritize complete host hits without reserving or touching LRU state."""
        epoch = self.prediction_epoch
        ready, waiting = [], []
        for index, ids in enumerate(segments):
            cached = all(
                self._cache.contains(packed_stream_cache_key(field, (group,), access="slice"))
                for field in fields for group in ids
            )
            (ready if cached else waiting).append(index)
        if ready and waiting and waiting[0] < ready[-1]:
            # Start the oldest displaced read while the caller works through hits.
            self.warm_predicted_groups(
                [(fields, segments[waiting[0]])], budget_bytes=self._cache.capacity_bytes // 2, epoch=epoch
            )
            with self._stats_lock:
                self._ready_bypasses = getattr(self, "_ready_bypasses", 0) + sum(i > waiting[0] for i in ready)
        return ready + waiting

    def cancel_page_prefixes(self, token=None):
        if self._lossless_pages:
            for shard in self._shards.values():
                shard.cancel_prefixes(token)

    def warm_page_prefixes(self, bundles, budget_bytes, epoch, token):
        """Reserve half of each predicted encoded page once across all fields and layers."""
        if (not self._lossless_pages or not self._can_warm_expert_cache()
                or not self._warm_offer_lock.acquire(blocking=False)):
            return {}
        accepted = False
        try:
            remaining = min(budget_bytes, self._cache.capacity_bytes // 2)
            remaining -= sum(shard.prefix_reserved for shard in self._shards.values())
            if remaining <= 0 or self.prediction_epoch != epoch:
                return {}
            selected = {}
            jobs = {}
            # Bound scheduler metadata even for tiny per-expert scale pages.
            max_pages = 4096
            for fields, groups in bundles:
                for group in groups:
                    pages = {}
                    for name in fields:
                        region = self._region(name)
                        if not region.shape or not 0 <= group < region.shape[0]:
                            continue
                        if self._cache.pending_or_cached(packed_stream_cache_key(name, (group,), access="slice")):
                            continue
                        size = region.nbytes // region.shape[0]
                        shard = self._shards[region.shard]
                        for page in shard.covering_pages(region.offset + group * size, size):
                            if page[3] > 1:
                                pages[shard, page] = name
                    extra = sum(page[3] // 2 for shard, page in pages if (shard, page) not in jobs)
                    if not pages or extra > remaining or len(jobs) + sum(k not in jobs for k in pages) > max_pages:
                        continue
                    for shard, page in pages:
                        if (shard, page) not in jobs and shard.reserve_prefix(page, token):
                            jobs[shard, page] = pages[shard, page], group
                            remaining -= page[3] // 2
                    if any(key in jobs for key in pages):
                        selected.setdefault(fields, []).append(group)

            def submit():
                try:
                    for (shard, page), (name, group) in jobs.items():
                        if self._closed or self.prediction_epoch != epoch:
                            break
                        with trace_warm_read(self, name, (group,)):
                            shard.read_prefix(page, token)
                except Exception:
                    self.cancel_page_prefixes(token)
                    with self._warm_lock:
                        self._warm_failed += 1

            if jobs and self.prediction_epoch == epoch:
                accepted = self._offer_warm_job(submit)
            return selected if accepted else {}
        finally:
            if not accepted:
                self.cancel_page_prefixes(token)
            self._warm_offer_lock.release()

    def warm_predicted_groups(self, bundles, *, budget_bytes: int, epoch, policy="first_use", page_costs=()):
        """Offer complete missing bundles in forecast order, never crossing a reader epoch."""
        if (self._gds is not None or not self._can_warm_expert_cache()
                or self.prediction_epoch != epoch or budget_bytes <= 0):
            return {}
        remaining = min(budget_bytes, self._cache.capacity_bytes // 2)
        requests, selected = {}, {}
        for fields, groups in bundles:
            regions = {name: self._region(name) for name in fields}
            if not regions or any(not r.shape or not r.shape[0] for r in regions.values()):
                continue
            sizes = {name: r.nbytes // r.shape[0] for name, r in regions.items()}
            if policy == "physical":
                first = regions[fields[0]]
                groups = [g for g in groups if 0 <= g < first.shape[0]]
                if self._lossless_pages and sizes[fields[0]]:
                    shard = self._shards[first.shard]

                    def position(group, shard=shard, offset=first.offset, stride=sizes[fields[0]]):
                        index = shard.page_index(offset + group * stride)
                        return shard.pages[index][1], group

                    groups.sort(key=position)
                else:
                    groups.sort()
            candidates = []
            planned = {}
            for group in groups:
                if any(not 0 <= group < r.shape[0] for r in regions.values()):
                    continue
                missing = [
                    name for name in fields if not self._cache.pending_or_cached(
                        packed_stream_cache_key(name, (group,), access="slice")
                    )
                ]
                size = sum(sizes[name] for name in missing)
                if not size or size > remaining:
                    continue
                if policy == "page_value":
                    if not self._lossless_pages:
                        return {}
                    pages = set()
                    for name in missing:
                        region = regions[name]
                        start = region.offset + group * sizes[name]
                        for page in self._shards[region.shard].covering_pages(start, sizes[name]):
                            pages.add((region.shard, page))
                    candidates.append((group, size, groups[group][0], pages))
                    planned[group] = missing, size
                    continue
                remaining -= size
                for name in missing:
                    requests.setdefault(name, []).append(group)
                selected.setdefault(fields, []).append(group)
                if not remaining:
                    break
            if candidates:
                from .packed_pages import rank_page_bundles

                for group in rank_page_bundles(candidates, page_costs, remaining, groups[candidates[0][0]][1]):
                    missing, size = planned[group]
                    remaining -= size
                    for name in missing:
                        requests.setdefault(name, []).append(group)
                    selected.setdefault(fields, []).append(group)
            if not remaining:
                break
        if not requests or not self._warm_offer_lock.acquire(blocking=False):
            return {}
        try:
            def submit():
                if self.prediction_epoch == epoch:
                    self._warm_expert_cache({key: sorted(ids) for key, ids in requests.items()}, generation=epoch[1])

            return selected if self._offer_warm_job(submit) else {}
        finally:
            self._warm_offer_lock.release()

    @property
    def backward_gemm_observer(self):
        return self._cache.first_gemm if self._cache.adaptive_backward else None

    def warm_backward_layers(
        self, layers: Sequence[Mapping[str, Sequence[int]]], *, budget_bytes: int = 0, on_accept=None,
        consumer_device=None,
    ) -> bool:
        """Offer complete expert bundles nearest first, leaving half the cache for demand."""
        if not layers or not self._cache_expert_slices or not self._cache.enabled or self._gds is not None:
            return False
        remaining = self._cache.capacity_bytes // 2
        if budget_bytes:
            remaining = min(remaining, budget_bytes)
        ceiling = remaining
        depth, remaining = self._cache.backward_window(ceiling, len(layers), layers[0], consumer_device=consumer_device)
        requests = {}
        for fields in layers[:depth]:
            if not fields:
                continue
            costs = {}
            groups = next(iter(fields.values()))
            for key, ids in fields.items():
                if ids != groups:
                    raise ValueError("Backward warm-up requires shared group IDs across packed fields.")
                region = self._region(key)
                costs[key] = region.nbytes // max(1, region.shape[0])
            if budget_bytes or self._cache.adaptive_backward:
                smallest = min(costs.values())
                for i in groups:
                    if remaining < smallest and (requests or not self._cache.adaptive_backward):
                        break
                    missing = [
                        key for key in fields
                        if not self._cache.pending_or_cached(packed_stream_cache_key(key, (i,), access="slice"))
                    ]
                    if not missing:
                        continue
                    cost = sum(costs[key] for key in missing)
                    if self._cache.adaptive_backward and not requests:
                        remaining = min(ceiling, max(remaining, cost))
                    if cost > remaining:
                        continue
                    for key in missing:
                        requests.setdefault(key, []).append(i)
                    remaining -= cost
                continue
            row_bytes = sum(costs.values())
            count = min(len(groups), remaining // max(row_bytes, 1))
            if not count:
                break
            selected = groups[:count]
            requests.update(dict.fromkeys(fields, selected))
            remaining -= count * row_bytes
        if self._cache.adaptive_backward and requests:
            sizes = {}
            for key, ids in requests.items():
                region = self._region(key)
                size = region.nbytes // max(1, region.shape[0])
                sizes.update({packed_stream_cache_key(key, (i,), access="slice"): size for i in ids})
            accepted = self.warm_expert_cache(requests, track_sizes=sizes)
        else:
            accepted = bool(requests) and self.warm_expert_cache(requests)
        if accepted and on_accept is not None:
            on_accept(requests)
        return accepted

    def warm_expert_cache(self, requests: Mapping[str, Sequence[int]], *, track_sizes=None) -> bool:
        """Offer one bounded, best-effort batch of speculative reads."""
        if not self._can_warm_expert_cache():
            return False
        generation = self._cache.generation
        normalized = {
            key: tuple(sorted(set(self._normalize_indices(key, ids))))
            for key, ids in requests.items() if ids
        }
        if not normalized:
            return False
        if not self._warm_offer_lock.acquire(blocking=False):
            with self._warm_lock:
                self._warm_dropped += 1
            return False
        try:
            if track_sizes is None:
                return self._offer_warm_job(lambda: self._warm_expert_cache(normalized, generation=generation))

            def tracked():
                with self._cache.track_backward_reads(track_sizes):
                    self._warm_expert_cache(normalized, generation=generation)

            return self._offer_warm_job(tracked)
        finally:
            self._warm_offer_lock.release()

    def warm_expert_cache_async_ids(self, key_to_device_ids: Mapping[str, Any]) -> bool:
        """Offer speculative reads whose CUDA expert-ID copies are synchronized off-thread."""

        if not any(torch.is_tensor(value) and value.is_cuda for value in key_to_device_ids.values()):
            return self._stage_warm_ids(key_to_device_ids)
        if not self._warm_offer_lock.acquire(blocking=False):
            with self._warm_lock:
                self._warm_dropped += 1
            return False
        try:
            return self._stage_warm_ids(key_to_device_ids)
        finally:
            self._warm_offer_lock.release()

    def _stage_warm_ids(self, key_to_device_ids: Mapping[str, Any]) -> bool:
        host_requests: dict[str, tuple[int, ...]] = {}
        device_copies: dict[int, tuple[Any, Any, Any, list[str]]] = {}
        generation = None
        for key, value in key_to_device_ids.items():
            if torch.is_tensor(value):
                # All packed fields of a routed group can share one D2H copy.
                prior = device_copies.get(id(value))
                if prior is not None:
                    prior[3].append(str(key))
                    continue
                ids = value.detach()
                if ids.ndim != 1:
                    raise ValueError("Packed stream warm-up expert IDs must be one-dimensional.")
                if ids.numel() == 0:
                    continue
                if ids.device.type == "cuda":
                    if generation is None:
                        if not self._can_warm_expert_cache():
                            return False
                        with self._warm_lock:
                            if self._closed:
                                return False
                            if self._warm_future is not None and not self._warm_future.done():
                                self._warm_dropped += 1
                                return False
                        generation = self._cache.generation
                    device = ids.device
                    compute_stream = torch.cuda.current_stream(device=device)
                    ready_on_compute = torch.cuda.Event()
                    ready_on_compute.record(compute_stream)
                    stream = self._warm_id_stream(device)
                    stream.wait_event(ready_on_compute)
                    with torch.cuda.stream(stream):
                        staging = torch.empty(ids.shape, dtype=torch.long, pin_memory=True)
                        staging.copy_(ids, non_blocking=True)
                        ids.record_stream(stream)
                        event = torch.cuda.Event()
                        event.record(stream)
                    device_copies[id(value)] = (ids, staging, event, [str(key)])
                    continue
                host_requests[str(key)] = tuple(int(item) for item in ids.cpu().tolist())
            else:
                host_requests[str(key)] = tuple(int(item) for item in value)
        if not device_copies:
            return self.warm_expert_cache(host_requests)

        def load() -> None:
            requests: dict[str, tuple[int, ...]] = {}
            for key, raw in host_requests.items():
                if raw:
                    requests[key] = tuple(sorted(set(self._normalize_indices(key, raw))))
            for _source, staging, event, keys in device_copies.values():
                event.synchronize()
                copied = tuple(sorted(set(staging.tolist())))
                if copied:
                    for key in keys:
                        requests[key] = tuple(sorted(set(self._normalize_indices(key, copied))))
            if requests:
                self._warm_expert_cache(requests, generation=generation)

        return self._offer_warm_job(load)

    def _offer_warm_job(self, job) -> bool:
        if not self._can_warm_expert_cache():
            return False
        with self._warm_lock:
            if self._closed:
                return False
            if self._warm_future is not None and not self._warm_future.done():
                self._warm_dropped += 1
                if self._gds is not None:
                    target = self._gds_device
                    stream = self._cuda_stream(target) if target.type == "cuda" else None
                    self._gds.lookahead_cache(target, stream).note_busy()
                return False
            if self._warm_executor is None:
                self._warm_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="mirai-packed-warm", initializer=self._io_affinity,
                )
            self._warm_future = self._warm_executor.submit(trace_warm_job(job))
            self._warm_submitted += 1
            return True

    def _can_warm_expert_cache(self) -> bool:
        if self._gds is not None:
            return self._gds_device is not None and self._gds.vram_lookahead_enabled
        return self._cache_expert_slices and self._cache.enabled

    def _warm_id_stream(self, device: Any) -> Any:
        target = torch.device(device)
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        key = str(target)
        with self._stream_lock:
            stream = self._warm_id_streams.get(key)
            if stream is None:
                stream = torch.cuda.Stream(device=target)
                self._warm_id_streams[key] = stream
            return stream

    def _page_warm_order(self, requests):
        """Preserve caller module order, scanning each module by physical page."""
        from itertools import groupby

        def module(item):
            key = item[0]
            return key.rsplit(":", 1)[0] if ":" in key else key.rpartition(".")[0]

        for _, fields in groupby(requests.items(), key=module):
            pages = {}
            for key, indices in fields:
                region = self._region(key)
                shard = self._shards[region.shard]
                stride = region.nbytes // max(1, region.shape[0])
                if not stride:
                    continue
                for index in indices:
                    offset = region.offset + index * stride
                    page = shard.pages[shard.page_index(offset)]
                    pages.setdefault((region.shard, page[1], key), []).append(index)
            for key, positions in groupby(sorted(pages), key=lambda position: position[2]):
                # Combine neighboring pages only while logical rows also
                # advance. The run builder expects sorted indices.
                batch = []
                for position in positions:
                    ids = pages[position]
                    if batch and ids[0] <= batch[-1]:
                        yield key, batch
                        batch = []
                    batch.extend(ids)
                yield key, batch

    def _warm_expert_cache(self, requests: Mapping[str, Sequence[int]], *, generation=None) -> None:
        try:
            if self._gds is not None:
                self._warm_gds_expert_cache(requests, generation=generation)
                return
            # Background reads must not block a host-budget reduction or
            # replace rows already delivered by a concurrent demand read.
            if generation is None:
                generation = self._cache.generation
            fields = self._page_warm_order(requests) if self._lossless_pages else requests.items()
            for key, indices in fields:
                region = self._region(key)
                row_bytes = max(region.nbytes // max(int(region.shape[0]), 1), 1)
                # Bound even a single contiguous run. Recheck demand after each physical wave.
                cursor = 0
                while cursor < len(indices):
                    capacity = self._cache.capacity_bytes
                    if self._closed or not capacity or generation != self._cache.generation:
                        return
                    if row_bytes > capacity:
                        break
                    limit = max(1, min(_MAX_RANGE_BYTES, capacity // 2) // row_bytes)
                    missing = tuple(
                        index for index in indices[cursor:cursor + limit]
                        if not self._cache.pending_or_cached(packed_stream_cache_key(key, (index,), access="slice"))
                    )
                    cursor += limit
                    if not missing:
                        continue
                    missing_set = set(missing)
                    for start, rows in self._read_expert_rows(key, missing, row_bytes, priority="low"):
                        if not self._cache.share_runs:
                            cache_key = packed_stream_cache_key(key, (start,), access="slice")
                            self._cache.put_read_row(cache_key, rows, speculative=True, generation=generation)
                            del rows
                            continue
                        keys = tuple(packed_stream_cache_key(key, (i,), access="slice")
                                     for i in range(start, start + len(rows)))
                        requested_offsets = tuple(
                            offset for offset in range(len(rows))
                            if (start + offset) in missing_set
                        )
                        self._cache.admit_speculative_run(
                            keys, rows, requested_offsets=requested_offsets, generation=generation
                        )
                        del rows
        except Exception:
            # The demand path retries the read and owns error reporting for required weights.
            with self._warm_lock:
                self._warm_failed += 1

    def _warm_gds_expert_cache(self, requests: Mapping[str, Sequence[int]], *, generation=None) -> None:
        target = self._gds_device
        stream = self._cuda_stream(target) if target.type == "cuda" else None
        cache = self._gds.lookahead_cache(target, stream)
        for key, indices in requests.items():
            if self._closed or (generation is not None and generation != self._cache.generation):
                return
            region = self._region(key)
            nbytes = region.nbytes // region.shape[0] * len(indices)
            if nbytes > self._gds.slot_bytes:
                continue
            try:
                loader = partial(self._load_gds_lookahead, key, indices, target, stream, nbytes, generation=generation)
                cache.submit_lookahead(
                    (key, indices), load_into=trace_prefetch(
                        self, key, indices, target, loader, cancellation=_SpeculationCancelled,
                    ),
                )
            except _SpeculationCancelled:
                return

    def _load_gds_lookahead(self, key, indices, target, stream, nbytes, storage, cancelled, *, generation=None):
        if generation is not None and generation != self._cache.generation:
            return None
        region = self._region(key)
        runs = self._bounded_runs(key, indices)
        with nullcontext() if stream is None else torch.cuda.stream(stream):
            if storage is None:
                storage = torch.empty(nbytes, dtype=torch.uint8, device=target)
            if self._gds.batch_depth:
                self._read_gds_run_batch(key, runs, target, destination=storage[:nbytes], cancelled=cancelled)
            else:
                slice_bytes = region.nbytes // region.shape[0]
                cursor = 0
                transfers = []
                for start, count in runs:
                    if cancelled.is_set():
                        raise _SpeculationCancelled("Speculative GDS read was reclaimed for demand.")
                    size = count * slice_bytes
                    transfer = self._gds.read_device(
                        region.shard, offset=region.offset + start * slice_bytes, nbytes=size, device=target,
                        destination=storage[cursor:cursor + size], speculative=True,
                    )
                    transfers.append(transfer)
                    cursor += size
                check_gds_destinations(transfers)
                with self._stats_lock:
                    self._read_ops += len(runs)
                    self._read_bytes += cursor
            if cancelled.is_set():
                raise _SpeculationCancelled("Speculative GDS read was reclaimed for demand.")
            event = None
            if stream is not None:
                event = torch.cuda.Event()
                event.record(stream)
            tensor = storage[:nbytes].view(torch_dtype(region.dtype_name)).reshape(len(indices), *region.shape[1:])
        return PackedCudaTransfer(tensor, event)

    @property
    def overlap_telemetry(self) -> PackedStreamOverlapTelemetry | None:
        return self._overlap_telemetry

    def overlap_telemetry_snapshot(self) -> dict[str, Any]:
        telemetry = self._overlap_telemetry
        return telemetry.snapshot() if telemetry is not None else {}

    def flush_overlap_telemetry(self) -> None:
        if self._overlap_telemetry is not None:
            self._overlap_telemetry.flush()

    def io_wait_scope(self, block_id: str | int, *, stream: Any = None) -> AbstractContextManager[None]:
        telemetry = self._overlap_telemetry
        return telemetry.io_wait_scope(block_id, stream=stream) if telemetry is not None else nullcontext()

    def block_compute_scope(self, block_id: str | int, *, stream: Any = None) -> AbstractContextManager[None]:
        telemetry = self._overlap_telemetry
        return telemetry.block_compute_scope(block_id, stream=stream) if telemetry is not None else nullcontext()

    def _record_io_wait(self, key: str, started: float) -> None:
        telemetry = self._overlap_telemetry
        if telemetry is not None and not telemetry._io_active.get():
            block_id = telemetry._active_compute_block.get() or key
            telemetry.record_io_wait(block_id, start_s=started, end_s=time.perf_counter())

    def set_cache_access_schedule(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        self._cache.set_access_schedule(keys)

    @property
    def layer_schedule_cache(self) -> PackedStreamHostCache | None:
        if self._cache_expert_slices and self._cache.uses_layer_schedule:
            return self._cache
        return None

    def set_exclusive_vram(self, enabled: bool) -> None:
        self._cache.set_exclusive_vram(enabled)

    def mark_vram_resident(self, keys: Sequence[PackedStreamCacheKey]) -> int:
        return self._cache.mark_vram_resident(keys)

    def unmark_vram_resident(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        self._cache.unmark_vram_resident(keys)

    def set_tail_protected_keys(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        self._cache.set_tail_protected_keys(keys)

    def finish_tail_keys(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        self._cache.finish_tail_keys(keys)

    def clear_tail_protected_keys(self) -> None:
        self._cache.clear_tail_protected_keys()

    def residency_budget_snapshot(self, *, device_bytes: int = 0) -> dict[str, int | float | bool]:
        """Return unified host + device + staging residency accounting and eviction churn."""
        cache_snap = self._cache.snapshot()
        host_bytes = int(cache_snap.get("cache_resident_bytes", 0))
        staging_bytes = int(self.reserved_host_io_bytes())
        dev_bytes = max(0, int(device_bytes))
        return {
            "host_bytes": host_bytes,
            "device_bytes": dev_bytes,
            "staging_bytes": staging_bytes,
            "total_residency_bytes": host_bytes + dev_bytes + staging_bytes,
            "host_capacity_bytes": int(cache_snap.get("cache_capacity_bytes", 0)),
            "exclusive_vram": bool(getattr(self._cache, "_exclusive_vram", False)),
            "scan_resistant": bool(getattr(self._cache, "_scan_resistant", False)),
            "evictions": int(cache_snap.get("cache_evictions", 0)),
            "evicted_bytes": int(cache_snap.get("cache_evicted_bytes", 0)),
            "churn_readmissions": int(cache_snap.get("cache_churn_readmissions", 0)),
            "churn_readmitted_bytes": int(cache_snap.get("cache_churn_readmitted_bytes", 0)),
            "churn_rate": float(cache_snap.get("cache_churn_rate", 0.0)),
        }

    def reset_telemetry(self) -> None:
        """Start a reporting interval at a step boundary without disturbing live I/O."""
        self._cache.reset_telemetry()
        if self._prefetch is not None:
            self._prefetch.reset_telemetry()
        if self._overlap_telemetry is not None:
            self._overlap_telemetry.reset_telemetry()
        # Shard, staging and device counters belong to long-lived resources.
        self._telemetry_start = self._reader_snapshot()

    def snapshot(self) -> dict[str, int | float | str]:
        snapshot = snapshot_delta(getattr(self, "_telemetry_start", {}), self._reader_snapshot())
        snapshot.update(self._cache.snapshot())
        if self._prefetch is not None:
            snapshot.update(self._prefetch.snapshot())
        if self._overlap_telemetry is not None:
            overlap = self._overlap_telemetry.snapshot()
            snapshot.update(
                h2d_cuda_seconds=overlap["h2d_cuda_seconds"],
                overlap_t_wait_io_ms=overlap["t_wait_io_ms"],
                overlap_t_block_compute_ms=overlap["t_block_compute_ms"],
                overlap_exposed_io_wait_ms=overlap["exposed_io_wait_ms"],
                overlap_stall_ratio=overlap["stall_ratio"],
                overlap_blocks_recorded=len(overlap["blocks"]),
            )
        else:
            snapshot["h2d_cuda_seconds"] = 0.0
        return snapshot

    def _reader_snapshot(self) -> dict[str, int | float | str]:
        with self._stats_lock:
            snapshot: dict[str, int | float | str] = {
                "backend": "direct_range" if self._backend == "staged" else self._backend,
                "shared_mmap": getattr(self, "_shared_mmap", False),
                "read_ops": int(self._read_ops),
                "read_bytes": int(self._read_bytes),
                "metadata_read_bytes": int(self._metadata_read_bytes),
                "storage_read_bytes": int(self._metadata_read_bytes + sum(
                    shard.read_bytes for shard in self._all_shard_readers()
                )),
                "read_seconds": float(self._read_seconds),
                "h2d_ops": int(self._h2d_ops),
                "h2d_batch_submissions": getattr(self._staging_pool, "batch_submissions", 0),
                "h2d_batched_chunks": getattr(self._staging_pool, "batched_chunks", 0),
                "h2d_write_combined": getattr(self._staging_pool, "write_combined", False),
                "h2d_bytes": int(self._h2d_bytes),
                "batch_requests": int(self._batch_requests),
                "requested_slices": int(self._requested_slices),
                "unique_slices": int(self._unique_slices),
                "reordered_batches": int(self._reordered_batches),
                "pinned_in_flight_bytes": self._pinned_in_flight,
                "pinned_peak_bytes": int(self._pinned_peak),
                "noatime_shards": sum(
                    int(shard.noatime) for shard in self._shards.values()
                ),
                "random_advice_shards": sum(
                    int(shard.random_advice) for shard in self._shards.values()
                ),
            }
            if getattr(self, "_return_ops", 0):
                snapshot.update(cache_d2h_return_bytes=self._return_bytes, cache_d2h_return_ops=self._return_ops)
            if getattr(self, "_ready_bypasses", 0):
                snapshot["ready_segment_bypasses"] = self._ready_bypasses
            if self._replica_validation_bytes:
                snapshot["replica_validation_bytes"] = self._replica_validation_bytes
                snapshot["storage_read_bytes"] += self._replica_validation_bytes
            if self._lossless_pages:
                readers = self._all_shard_readers()
                verified = sum(reader.validation_bytes for reader in readers)
                snapshot["storage_read_bytes"] += verified
                snapshot.update(
                    page_source_validation_bytes=verified,
                    page_payload_bytes=sum(reader.read_bytes for reader in readers),
                    page_decoded_bytes=sum(reader.decoded_bytes for reader in readers),
                    page_compressed_reads=sum(reader.compressed_reads for reader in readers),
                    page_raw_reads=sum(reader.raw_reads for reader in readers),
                    page_prefix_read_bytes=sum(reader.prefix_read for reader in readers),
                    page_prefix_used_bytes=sum(reader.prefix_used for reader in readers),
                    page_prefix_discarded_bytes=sum(reader.prefix_discarded for reader in readers),
                    page_prefix_reserved_bytes=sum(reader.prefix_reserved for reader in readers),
                )
            if getattr(self, "_expert_read_gap_bytes", 0):
                snapshot["merged_read_requests_saved"] = self._merged_requests
                snapshot["merged_read_extra_bytes"] = self._merged_extra_bytes
                snapshot.update({f"expert_read_{mode}": count for mode, count in self._read_counts.items()})
            if self._backend in {"direct_io", "io_uring"}:
                snapshot["direct_io_read_bytes"] = self._direct_io_read_bytes
                if self._direct_pinned_bytes:
                    snapshot["direct_pinned_bytes"] = self._direct_pinned_bytes
                snapshot["direct_io_overread_bytes"] = self._direct_io_read_bytes - self._read_bytes
            if self._backend == "io_uring":
                snapshot["io_uring_mode"] = next(iter(self._shards.values())).mode
                snapshot["io_uring_fixed_buffer_bytes"] = self._uring_fixed_bytes
                snapshot["io_uring_queue_depth"] = max(
                    (int(getattr(shard, "queue_depth", 0)) for shard in self._shards.values()), default=0,
                )
                snapshot["io_uring_batch_ops"] = sum(
                    int(getattr(shard, "_batch_ops", 0)) for shard in self._all_shard_readers()
                )
                snapshot["io_uring_batch_waves"] = sum(
                    int(getattr(shard, "_batch_waves", 0)) for shard in self._all_shard_readers()
                )
                snapshot["io_uring_device_queues"] = int(
                    getattr(self, "_io_uring_device_queues", 0)
                )
            if self._raw_staging:
                snapshot["cuda_staging_arena_bytes"] = (
                    _CUDA_STAGING_SLOTS * _MAX_RANGE_BYTES if self._staging_arena is not None else 0
                )
                snapshot["cuda_prefetch_dense_arena_bytes"] = (
                    _CUDA_PREFETCH_DENSE_SLOTS * _MAX_RANGE_BYTES if self._prefetch_dense_arena is not None else 0
                )
                snapshot["cuda_prefetch_packed_arena_bytes"] = (
                    _CUDA_STAGING_SLOTS * _MAX_RANGE_BYTES if self._prefetch_packed_arena is not None else 0
                )
        if self._report_read_optimizations:
            readers = self._all_shard_readers()
            arenas = {arena for reader in readers if (arena := getattr(reader, "_wave_arena", None)) is not None}
            snapshot.update(
                wave_arena_bytes=sum(arena.arena_bytes for arena in arenas),
                wave_arena_reuses=sum(arena.reuses for arena in arenas),
                zero_copy_read_ops=sum(getattr(reader, "zero_copy_ops", 0) for reader in readers),
                zero_copy_read_bytes=sum(getattr(reader, "zero_copy_bytes", 0) for reader in readers),
                zero_copy_fallbacks=sum(getattr(reader, "zero_copy_fallbacks", 0) for reader in readers),
            )
        if self._gds is not None:
            gds_snapshot = self._gds.snapshot()
            gds_metadata = int(gds_snapshot.get("gds_metadata_read_bytes", 0))
            snapshot["metadata_read_bytes"] = int(snapshot["metadata_read_bytes"]) + int(
                gds_metadata
            )
            snapshot["storage_read_bytes"] = int(snapshot["storage_read_bytes"]) + int(
                gds_snapshot.get("gds_read_bytes", 0) + gds_metadata
            )
            snapshot.update(gds_snapshot)
        if self._replica_dispatcher is not None:
            snapshot.update(self._replica_dispatcher.snapshot())
            snapshot["replica_shards"] = len(self._shard_candidates)
        with self._warm_lock:
            if self._warm_submitted:
                snapshot.update(
                    speculative_warm_submitted=self._warm_submitted,
                    speculative_warm_dropped=self._warm_dropped,
                    speculative_warm_failed=self._warm_failed,
                    speculative_warm_joins=self._warm_joins,
                    speculative_warm_timeouts=self._warm_timeouts,
                )
        return snapshot

    def _all_shard_readers(self) -> tuple[Any, ...]:
        return (*self._shards.values(), *self._replica_readers)

    def _demand(self, shard, priority="high"):
        devices = getattr(self, "_io_devices", None)
        return demand_read(devices.get(shard), priority) if devices else nullcontext()

    @contextmanager
    def _select_shard_reader(self, shard_name: str, read_bytes: int, priority="high") -> Iterator[Any]:
        candidates = self._shard_candidates.get(shard_name) or self._profiled_primary.get(shard_name)
        dispatcher = self._replica_dispatcher
        if not candidates or dispatcher is None:
            with self._demand(shard_name, priority):
                yield self._shards[shard_name]
            return
        by_path = {path: reader for _dev, path, reader in candidates}
        dispatch_candidates = [(dev, path) for dev, path, _reader in candidates]
        with dispatcher.dispatch(dispatch_candidates, read_bytes) as (_dev, chosen_path):
            with self._demand(chosen_path, priority):
                yield by_path[chosen_path]

    def _read_striped(self, name, requests, priority):
        if name in self._page_stripes:
            # Dispatch all fragments of a page together, even across extent
            # boundaries. Each lane can use its own physical page ordering.
            shard = self._shards[name]
            grouped = {}
            for buffer, offset in requests:
                for page in shard.covering_pages(offset, buffer.nbytes):
                    start = max(page[0], offset)
                    end = min(page[0] + page[2], offset + buffer.nbytes)
                    grouped.setdefault(page, []).append((buffer[start - offset:end - offset], start))
            pages = iter(grouped.items())
            storage = 0
            while wave := list(islice(pages, 256)):
                storage += self._read_stripe_wave(name, wave, priority, shard=shard)
            return len(grouped), storage
        extent = self._replica_dispatcher.plan.extent_bytes
        parts = (
            (buffer[start:start + extent], offset + start)
            for buffer, offset in requests
            for start in range(0, buffer.nbytes, extent)
        )
        count = storage = 0
        while wave := list(islice(parts, 256)):
            storage += self._read_stripe_wave(name, wave, priority)
            count += len(wave)
        return count, storage

    def _read_stripe_wave(self, name, wave, priority, *, shard=None):
        dispatcher = self._replica_dispatcher
        candidates = self._shard_candidates[name]
        choices = [(dev, path) for dev, path, _ in candidates]
        readers = {path: (lane, reader) for lane, path, reader in candidates}
        trace = _request.get()
        groups = {}
        with ExitStack() as reservations:
            if shard is None:
                for view, offset in wave:
                    _, path = reservations.enter_context(dispatcher.dispatch(choices, view.nbytes))
                    groups.setdefault(path, []).append((view, offset))
            else:
                for page, fragments in wave:
                    # Encoded prefixes belong to the primary file only.
                    lanes = choices[:1] if shard.has_prefix(page) else choices
                    _, path = reservations.enter_context(dispatcher.dispatch(lanes, page[3]))
                    groups.setdefault(path, []).extend(fragments)

            def read_group(path, parts):
                lane, reader = readers[path]
                started = time.perf_counter()
                with self._demand(path, priority):
                    physical = reader.readinto_batch(parts, priority=priority)
                if len(physical) != len(parts):
                    raise EOFError("Incomplete packed replica read.")
                if trace is not None and not getattr(reader, "traces_pages", False):
                    for (buf, pos), size in zip(parts, physical, strict=True):
                        trace.read(name, pos, buf.nbytes, size, started, replica_lane=lane)
                return sum(physical)

            if len(groups) == 1:
                path, parts = next(iter(groups.items()))
                return read_group(path, parts)
            futures = []
            try:
                for path, parts in groups.items():
                    futures.append(self._stripe_pool.submit(_run_read, trace, read_group, path, parts))
                return sum(f.result() for f in futures)
            finally:
                # Even a failed sibling must finish before the destination buffers
                # and dispatch reservations can be reused by the next batch.
                wait(futures)

    def evict_file_cache(self) -> bool:
        """Request cold-cache reads where the OS exposes POSIX fadvise."""
        return self._backend != "gds" and all(
            shard.evict_file_cache() for shard in self._all_shard_readers()
        )

    def close(self) -> None:
        with self._close_lock:
            with self._warm_lock:
                if self._teardown_complete:
                    return
                self._closed = True
                warmer = self._warm_executor if not self._warmer_closed else None
            self.cancel_page_prefixes()
            if not self._warmer_closed:
                if warmer is not None:
                    if self._gds is not None and self._gds_device is not None:
                        self._gds.cancel_lookahead()
                    warmer.shutdown(wait=True, cancel_futures=True)
                self._warmer_closed = True
            with self._prefetch_dense_lock:
                if self._prefetch_dense_arena is not None:
                    self._prefetch_dense_arena.synchronize()
                    self._prefetch_dense_arena = None
            if self._prefetch is not None and not self._prefetch_closed:
                self._prefetch.close()
                self._prefetch_closed = True
            with self._prefetch_packed_lock:
                if self._prefetch_packed_arena is not None:
                    self._prefetch_packed_arena.synchronize()
                    self._prefetch_packed_arena = None
            if not self._executor_closed:
                self._executor.shutdown(wait=True, cancel_futures=False)
                if self._stripe_pool is not None:
                    self._stripe_pool.shutdown(wait=True, cancel_futures=False)
                self._executor_closed = True
            with self._staging_lock:
                if self._staging_arena is not None:
                    self._staging_arena.synchronize()
                    for stream in self._streams.values():
                        stream.synchronize()
                    self._staging_arena = None
                if self._staging_pool is not None:
                    self._staging_pool.close()
                    self._staging_pool = None
                    with self._stats_lock:
                        self._pinned_in_flight = 0
            self._cache.clear()
            if self._gds is not None and not self._gds_closed:
                self._gds.close()
                self._gds_closed = True
            first_error: BaseException | None = None
            for reader in self._all_shard_readers():
                rid = id(reader)
                if rid in self._closed_readers:
                    continue
                try:
                    reader.close()
                    self._closed_readers.add(rid)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error
            with self._warm_lock:
                self._teardown_complete = True

    def __enter__(self) -> StreamingPackedTensorMapping:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - defensive interpreter cleanup
        try:
            self.close()
        except Exception:
            pass

    def _region(self, key: str) -> PackedTensorRegion:
        if self._closed:
            raise RuntimeError("Packed tensor stream is closed.")
        try:
            return self._regions[str(key)]
        except KeyError as exc:
            raise KeyError(str(key)) from exc

    def _read_region(
        self,
        region: PackedTensorRegion,
        *,
        offset: int,
        shape: tuple[int, ...],
        nbytes: int,
    ) -> Any:
        buffer = self._read_buffer(region, nbytes, offset=int(offset))
        started = time.perf_counter()
        ops = 1
        if nbytes and self._stripe_pool is not None and region.shard in self._shard_candidates:
            ops, physical_bytes = self._read_striped(region.shard, [(memoryview(buffer.numpy()), int(offset))], "high")
        else:
            with self._select_shard_reader(region.shard, int(nbytes)) as shard_reader:
                physical_bytes = shard_reader.readinto(memoryview(buffer.numpy()), int(offset))
            if (request := _request.get()) is not None and not getattr(shard_reader, "traces_pages", False):
                request.read(region.shard, offset, nbytes, nbytes if physical_bytes is None else physical_bytes, started)
        elapsed = time.perf_counter() - started
        with self._stats_lock:
            self._read_ops += ops
            self._read_bytes += int(nbytes)
            if self._backend in {"direct_io", "io_uring"}:
                self._direct_io_read_bytes += int(physical_bytes)
            self._read_seconds += float(elapsed)
        dtype = torch_dtype(region.dtype_name)
        return buffer.view(dtype).reshape(shape)

    def _read_slice_run(self, key: str, start: int, count: int) -> Any:
        region = self._region(key)
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        extent = int(region.shape[0])
        if start < 0 or count <= 0 or start + count > extent:
            raise IndexError((start, count))
        slice_nbytes = region.nbytes // max(extent, 1)
        return self._read_region(
            region,
            offset=region.offset + start * slice_nbytes,
            shape=(count, *region.shape[1:]),
            nbytes=count * slice_nbytes,
        )

    def _read_slice_run_batch(
        self, key: str, runs: Sequence[tuple[int, int]], *, priority: str
    ) -> tuple[Any, ...]:
        region = self._region(key)
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        extent = int(region.shape[0])
        slice_nbytes = region.nbytes // max(extent, 1)
        buffers = []
        requests = []
        payload_bytes = 0
        for start, count in runs:
            if start < 0 or count <= 0 or start + count > extent:
                raise IndexError((start, count))
            nbytes = count * slice_nbytes
            req_offset = region.offset + start * slice_nbytes
            buffer = self._read_buffer(region, nbytes, offset=req_offset)
            buffers.append((buffer, count, nbytes))
            requests.append((memoryview(buffer.numpy()), req_offset))
            payload_bytes += nbytes
        if not requests:
            return ()
        started = time.perf_counter()
        if payload_bytes and self._stripe_pool is not None and region.shard in self._shard_candidates:
            ops, physical_bytes = self._read_striped(region.shard, requests, priority)
        else:
            with self._select_shard_reader(region.shard, int(payload_bytes), priority) as shard_reader:
                physical = shard_reader.readinto_batch(requests, priority=priority)
            ops = len(requests)
            physical_bytes = sum(physical) if self._backend in {"direct_io", "io_uring"} else 0
            if (request := _request.get()) is not None and not getattr(shard_reader, "traces_pages", False):
                for (buf, offset), stored in zip(requests, physical, strict=True):
                    request.read(region.shard, offset, buf.nbytes, stored, started)
        elapsed = time.perf_counter() - started
        if self._overlap_telemetry is not None:
            self._record_io_wait(key, started)
        with self._stats_lock:
            self._read_ops += ops
            self._read_bytes += payload_bytes
            if self._backend in {"direct_io", "io_uring"}:
                self._direct_io_read_bytes += physical_bytes
            self._read_seconds += float(elapsed)
        dtype = torch_dtype(region.dtype_name)
        tail = region.shape[1:]
        return tuple(
            [buffer.view(dtype).view(count, *tail) for buffer, count, _nbytes in buffers]
        )

    def _read_buffer(self, region: PackedTensorRegion, nbytes: int, *, offset: int = 0) -> torch.Tensor:
        if self._zero_copy_reads:
            reader = self._shards[region.shard]
            if reader.supports_zero_copy_window(offset, nbytes):
                return allocate_aligned_uint8_tensor(nbytes, reader.alignment.alignment_bytes)
        return torch.empty(int(nbytes), dtype=torch.uint8)

    def _read_slice_run_to_device(
        self,
        key: str,
        start: int,
        count: int,
        device: Any,
    ) -> Any:
        region = self._region(key)
        if self._gds is None:
            raise RuntimeError("GPUDirect Storage reader is not configured.")
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        extent = int(region.shape[0])
        if start < 0 or count <= 0 or start + count > extent:
            raise IndexError((start, count))
        slice_nbytes = region.nbytes // max(extent, 1)
        nbytes = count * slice_nbytes
        with self._demand(region.shard):
            buffer = self._gds.read_device(
                region.shard,
                offset=region.offset + start * slice_nbytes,
                nbytes=nbytes,
                device=device,
            )
        with self._stats_lock:
            self._read_ops += 1
            self._read_bytes += int(nbytes)
        return PackedCudaTransfer(
            buffer.tensor.view(torch_dtype(region.dtype_name)).reshape(count, *region.shape[1:]),
            buffer.ready,
        )

    def _bounded_runs(
        self, key: str, indices: Sequence[int]
    ) -> tuple[tuple[int, int], ...]:
        region = self._region(key)
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        slice_nbytes = region.nbytes // max(int(region.shape[0]), 1)
        max_count = max(1, _MAX_RANGE_BYTES // max(slice_nbytes, 1))
        return _contiguous_runs(indices, max_count=max_count)

    def _normalize_indices(
        self, key: str, indices: Sequence[int]
    ) -> tuple[int, ...]:
        region = self._region(key)
        if not region.shape:
            raise IndexError(f"Packed tensor {key!r} is scalar and cannot be sliced.")
        extent = int(region.shape[0])
        normalized: list[int] = []
        for index in indices:
            resolved = index if type(index) is int else int(index)
            if resolved < 0:
                resolved += extent
            if resolved < 0 or resolved >= extent:
                raise IndexError(index)
            normalized.append(resolved)
        return tuple(normalized)

    def _host_staging_plan(self):
        requested = self._staging_capacity_bytes
        preferred = 4 if self._cuda_batch_copy else 3
        budget = min(self._pin_cap_bytes, preferred * _MAX_RANGE_BYTES if requested is None else requested)
        if budget < 3 or self._staging_unavailable:
            return 0, 0
        candidates = (3,) if requested is None else (3, 2)
        if preferred == 4 and budget >= 4:
            candidates = (4,) if requested is None else (4, 3, 2)
        capacity = {slots: slots * (1 << ((budget // slots).bit_length() - 1)) for slots in candidates}
        slots = max(capacity, key=capacity.get)
        return capacity[slots], slots

    def reserved_warm_bytes(self) -> int:
        """Bound payloads of the single speculative host reader and its replica lanes."""
        if self._warm_reserve is not None:
            return self._warm_reserve
        # A wave may exceed half the cache only for one indivisible row.
        capacity = self._warm_capacity
        wave = min(_MAX_RANGE_BYTES, capacity // 2)
        payload = 0
        for region in self._regions.values():
            if region.shape and region.shape[0]:
                row = region.nbytes // region.shape[0]
                if 0 < row <= capacity:
                    payload = max(payload, min(region.nbytes, max(row, wave)))
        if not payload:
            return 0
        self._warm_reserve = self._host_wave_bytes(payload)
        return self._warm_reserve

    def reserve_host_transfer_waves(self) -> int:
        """Bound CUDA uploads for this reader, including workers retiring after a step."""
        if self._transfer_reserve is None:
            regions = [r for r in self._regions.values() if r.shape and r.shape[0]]
            # Scoped leases can combine several small fields into one aligned upload.
            payload = min(_MAX_RANGE_BYTES, sum((r.nbytes + 15) // 16 * 16 for r in regions))
            largest_row = max((r.nbytes // r.shape[0] for r in regions), default=0)
            self._transfer_reserve = self._transfer_workers * self._host_wave_bytes(max(payload, largest_row))
        return self._transfer_reserve

    def _host_wave_bytes(self, payload):
        if not payload:
            return 0
        readers = (*self._shards.values(), *self._replica_readers)
        lanes = 1
        if self._stripe_pool is not None:
            lanes = min(_DEFAULT_READ_WORKERS, max(map(len, self._shard_candidates.values()), default=1))
        scratch = 0
        if self._lossless_pages:
            # One encoded and one decoded page per concurrent stripe.
            scratch = lanes * max(
                stored + (raw if stored < raw else 0)
                for reader in readers for _, _, raw, stored, _ in reader.pages
            )
        elif self._backend in {"direct_io", "io_uring"}:
            alignment = max(reader.alignment.alignment_bytes for reader in readers)
            # io_uring issues at most 16 windows per lane. Each can have
            # both leading and trailing alignment padding.
            windows = 16 if self._backend == "io_uring" else 1
            scratch = payload + 2 * alignment * windows * lanes
            if self._zero_copy_reads:
                # Each aligned output owns less than one extra alignment unit.
                scratch += payload
        # Cloning cache rows can briefly duplicate a full wave after I/O.
        return payload + max(payload, scratch)

    def reserved_host_io_bytes(self) -> int:
        """Include fixed io_uring buffers and the lazy pinned pool without allocating it."""
        with self._staging_lock:
            pool = self._staging_pool
            staging = pool.pinned_bytes if pool is not None else self._host_staging_plan()[0]
            return self._uring_fixed_bytes + self._readv_reserve + staging

    def _pinned_staging_pool(self):
        from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

        if self._staging_pool is not None:
            return self._staging_pool
        budget, slots = self._host_staging_plan()
        if budget:
            try:
                pool_kwargs: dict[str, Any] = {"slots": slots}
                if self._write_combined_staging is not None:
                    pool_kwargs["write_combined"] = self._write_combined_staging
                if self._cuda_batch_copy is not None:
                    pool_kwargs["batch_copy"] = self._cuda_batch_copy
                self._staging_pool = PinnedHostStagingPool(budget, **pool_kwargs)
                if self._overlap_telemetry is not None:
                    self._staging_pool.h2d_scope = self._overlap_telemetry.h2d_scope
            except (RuntimeError, MemoryError, OSError):
                self._staging_unavailable = True
            else:
                with self._stats_lock:
                    self._pinned_in_flight = self._staging_pool.pinned_bytes
                    self._pinned_peak = self._pinned_in_flight
        return self._staging_pool

    def _h2d_scope(self, stream):
        telemetry = self._overlap_telemetry
        return telemetry.h2d_scope(stream) if telemetry is not None else nullcontext()

    def _copy_staged_to_device(self, host_tensors, target, dtype, stream):
        with self._staging_lock:
            pool = self._pinned_staging_pool()
            if self._raw_staging:
                return self._copy_owned_to_device(host_tensors, target, dtype, stream)
            if pool is not None:
                copies = pool.copy_to_device(list(host_tensors), device=target, stream=stream)
                return copies if dtype is None else [tensor.to(dtype=dtype) for tensor in copies]
        with self._h2d_scope(stream):
            return [tensor.to(device=target, dtype=dtype) for tensor in host_tensors]

    def _cuda_staging_arena(self, target, stream):
        from .fixed_cuda_arena import FixedCudaArena

        if self._staging_arena is None:
            self._staging_arena = FixedCudaArena(
                device=target, slots=_CUDA_STAGING_SLOTS, slot_bytes=_MAX_RANGE_BYTES, alignment=4096,
            )
            self._staging_arena_device = stream.device
        elif self._staging_arena_device != stream.device:
            raise ValueError("Packed CUDA staging slots are bound to one device.")
        return self._staging_arena

    def _cuda_prefetch_dense_arena(self, target, stream):
        from .fixed_cuda_arena import FixedCudaArena

        if self._prefetch_dense_arena is None:
            self._prefetch_dense_arena = FixedCudaArena(
                device=target, slots=_CUDA_PREFETCH_DENSE_SLOTS, slot_bytes=_MAX_RANGE_BYTES, alignment=4096,
            )
            self._prefetch_dense_device = stream.device
        elif self._prefetch_dense_device != stream.device:
            raise ValueError("Packed CUDA prefetch dense slots are bound to one device.")
        return self._prefetch_dense_arena

    def _copy_slices_to_contiguous_device(self, slices, target, dtype, stream, *, slab_rows=None):
        """Upload cached host slices directly into one contiguous GPU tensor."""
        if slab_rows:
            offsets, total_bytes = self._slice_offsets(slices)
            shape = (slab_rows, *slices[0].shape[1:])
            assemble = torch.cat
        else:
            stride = slices[0].nbytes
            total_bytes = len(slices) * stride
            offsets = range(0, total_bytes, stride) if stride else [0] * len(slices)
            shape = (len(slices), *slices[0].shape)
            assemble = torch.stack
        with self._staging_lock, self._drain_on_error(stream):
            pool = self._pinned_staging_pool()
            if pool is not None:
                stacked = torch.empty(
                    shape,
                    dtype=slices[0].dtype,
                    device=target,
                )
                ops = pool.copy_coalesced_into(
                    slices,
                    stacked.view(-1).view(torch.uint8),
                    offsets,
                    stream=stream,
                    total_bytes=total_bytes,
                )
                return (
                    stacked if dtype is None else stacked.to(dtype=dtype),
                    max(int(ops), 1),
                )
        if self._raw_staging:
            with self._drain_on_error(stream), self._h2d_scope(stream):
                stacked = torch.empty(shape, dtype=dtype or slices[0].dtype, device=target)
                if slab_rows:
                    destinations = stacked.split([source.shape[0] for source in slices])
                else:
                    destinations = stacked.unbind()
                for source, dest in zip(slices, destinations, strict=True):
                    dest.copy_(source, non_blocking=bool(source.is_pinned()))
                return stacked, len(slices)
        with self._h2d_scope(stream):
            copies = [
                tensor.to(device=target, dtype=dtype, non_blocking=bool(tensor.is_pinned()))
                for tensor in slices
            ]
        return assemble(copies, dim=0), len(slices)

    @contextmanager
    def borrow_through_cuda_arena(self, host_tensors, target, dtype, stream):
        """Yield zero-D2D views inside a leased FixedCudaArena slot when they fit."""
        tensors = list(host_tensors)
        if not tensors:
            yield []
            return
        total_bytes = 0
        offsets: list[int] = []
        same_dtype = True
        for source in tensors:
            if dtype is not None and source.dtype != dtype:
                same_dtype = False
            total_bytes = (total_bytes + 15) // 16 * 16
            offsets.append(total_bytes)
            total_bytes += int(source.numel()) * int(source.element_size())
        if not same_dtype or total_bytes > _MAX_RANGE_BYTES:
            with self._staging_lock:
                copies = self._copy_owned_to_device(tensors, target, dtype, stream)
            yield copies
            return
        stream_ctx = (
            torch.cuda.stream(stream)
            if stream is not None and torch.device(target).type == "cuda"
            else nullcontext()
        )
        with stream_ctx, ExitStack() as leases, self._drain_on_error(stream):
            with self._staging_lock:
                arena = self._cuda_staging_arena(target, stream)
                storage = leases.enter_context(arena.lease(stream))
                slot = storage[:total_bytes]
                if self._staging_pool is not None:
                    self._staging_pool.copy_coalesced_into(
                        tensors, slot, offsets, stream=stream, total_bytes=total_bytes
                    )
                else:
                    with self._h2d_scope(stream):
                        for source, offset in zip(tensors, offsets, strict=True):
                            nbytes = int(source.numel()) * int(source.element_size())
                            slot[offset : offset + nbytes].copy_(source.view(-1).view(torch.uint8))
            views = [
                slot[offset : offset + int(source.numel()) * int(source.element_size())]
                .view(source.dtype)
                .view(source.shape)
                for source, offset in zip(tensors, offsets, strict=True)
            ]
            yield views

    @staticmethod
    @contextmanager
    def _drain_on_error(stream):
        try:
            yield
        except BaseException:
            if stream is not None:
                stream.synchronize()
            raise

    def _copy_owned_to_device(self, host_tensors, target, dtype, stream):
        stream_ctx = (
            torch.cuda.stream(stream)
            if stream is not None and torch.device(target).type == "cuda"
            else nullcontext()
        )
        with stream_ctx, self._drain_on_error(stream):
            sources = list(host_tensors)
            copies = [torch.empty_like(source, device=target) for source in sources]
            if self._staging_pool is not None:
                self._staging_pool.copy_into(sources, copies, stream=stream)
            else:
                with self._h2d_scope(stream):
                    for source, result in zip(sources, copies, strict=True):
                        result.copy_(source)
            return copies if dtype is None else [tensor.to(dtype=dtype) for tensor in copies]

    def _cuda_stream(self, device: Any) -> Any:
        from mirai.core.training.residency.activation_compression import training_cuda_copy_streams

        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = str(device)
        with self._stream_lock:
            stream = self._streams.get(key)
            if stream is None:
                _, stream = training_cuda_copy_streams(device)
                self._streams[key] = stream
            return stream


def _normalize_backend(value: str) -> str:
    normalized = str(value).strip().lower()
    aliases = {"direct_range": "staged", "kvikio": "gds"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"staged", "direct_io", "io_uring", "gds"}:
        raise ValueError("memory.packed_stream_backend must be one of: staged, direct_io, io_uring, gds.")
    return normalized
