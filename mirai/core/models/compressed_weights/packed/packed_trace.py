"""Opt-in packed demand traces and offline two-tier traffic estimates."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field as data_field, replace
from itertools import count
from typing import Any, Iterator, Sequence
from weakref import WeakKeyDictionary


_traffic = ContextVar("packed_traffic", default=None)
_recording_graph = ContextVar("packed_recording_graph", default=False)
_storage = ContextVar("packed_storage", default=None)
_row_observer = ContextVar("packed_row_observer", default=None)
_route_counts = ContextVar("packed_route_counts", default=None)
_request = ContextVar("packed_request", default=None)
_phase = ContextVar("packed_phase", default=("other", -1, -1, None))
_routes = ContextVar("packed_routes", default=None)
_grouped_saves = ContextVar("grouped_saves", default=None)
_route_ids = count(1)


def layer_route_ids():
    """Create a transient module-to-decision map only during traffic capture."""
    if _traffic.get() is None:
        return nullcontext(None)
    return _bind_routes()


@contextmanager
def _bind_routes():
    routes = {}
    token = _routes.set(routes)
    try:
        yield routes
    finally:
        _routes.reset(token)


def new_route_id():
    return next(_route_ids)


@contextmanager
def packed_route(module):
    """Bind one top-k decision across token chunks, transfers and grouped autograd."""
    import torch

    routes = _routes.get()
    decision = routes.get(module) if routes is not None else None
    scope = _traffic.get()
    save_token = _grouped_saves.set(scope if torch.is_grad_enabled() else None)
    token = _phase.set((*_phase.get()[:3], decision if decision is not None else new_route_id()))
    try:
        yield
    finally:
        _phase.reset(token)
        _grouped_saves.reset(save_token)


class PackedTraceOverflow(OverflowError):
    """A diagnostic limit was reached during a packed read."""


@dataclass
class _TraceScope:
    callback: Any
    include_prefetch: bool = False
    decode: Any = None
    saves: Any = None


@contextmanager
def _capture_scope(variable, callback, *, include_prefetch=False):
    scope = _TraceScope(callback, include_prefetch)
    token = variable.set(scope)
    try:
        yield scope
    finally:
        scope.callback = None  # A retained graph must not own the trace or its CUDA events.
        scope.decode = None
        scope.saves = None
        variable.reset(token)


def save_packed_trace(ctx):
    traffic, observer, storage = _traffic.get(), _row_observer.get(), _storage.get()
    if traffic is not None or observer is not None or storage is not None:
        ctx.packed_trace = traffic, observer, _phase.get()[1:], storage


@contextmanager
def backward_trace(traffic, observer, origin, storage=None):
    tokens = []
    try:
        for variable, scope in ((_traffic, traffic), (_row_observer, observer)):
            if scope is not None and scope.callback is not None and variable.get() is None:
                tokens.append((variable, variable.set(scope)))
        if storage is not None and _storage.get() is None:
            tokens.append((_storage, _storage.set(storage)))
        if (traffic is not None and _traffic.get() is traffic) or (
            storage is not None and _storage.get() is storage
        ):
            tokens.append((_phase, _phase.set(("backward", *origin))))
        yield
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


def packed_phase(name: str, layer: int, microbatch: int):
    """Label demand without retaining model inputs or field names."""
    if _traffic.get() is None and _route_counts.get() is None and _storage.get() is None:
        return nullcontext()
    return _set_phase(name, layer, microbatch)


@contextmanager
def _set_phase(name, layer, microbatch):
    if name not in {"forward", "reconstruct", "replay", "backward"}:
        raise ValueError("Invalid packed traffic phase.")
    token = _phase.set((name, int(layer), int(microbatch), None))
    try:
        yield
    finally:
        _phase.reset(token)


@dataclass(frozen=True)
class RouteHistogram:
    layer: int
    module: int
    microbatch: int
    timestep_bin: int
    counts: tuple[tuple[int, ...], ...]


@contextmanager
def capture_route_histograms(*, bins: int, max_cells: int) -> Iterator[list[RouteHistogram]]:
    """Count forward assignments by head and local expert, without retaining token order."""
    if type(bins) is not int or not 1 <= bins <= 64 or type(max_cells) is not int or max_cells < 1:
        raise ValueError("Expected 1 to 64 timestep bins and a positive max_cells.")
    records = []
    remaining = max_cells

    def observe(layer, module, indices, width, timestep):
        nonlocal remaining
        import torch

        cells = indices.shape[0] * width
        if not cells or cells > remaining:
            raise OverflowError("Route histograms exceed max_cells.")
        values = timestep.detach().float().reshape(-1).cpu()
        if values.numel() == 0 or not torch.isfinite(values).all():
            raise ValueError("Expected finite timesteps.")
        buckets = (values.clamp(0, 1) * bins).long().clamp_max_(bins - 1)
        bucket = int(buckets[0]) if torch.all(buckets == buckets[0]) else -1
        counts = torch.zeros((indices.shape[0], width), dtype=torch.long, device="cpu")
        for head, source in enumerate(indices):
            for chunk in source.reshape(-1).split(65536):
                counts[head].add_(torch.bincount(chunk.long(), minlength=width))
        records.append(RouteHistogram(
            layer, module, _phase.get()[2], bucket, tuple(map(tuple, counts.tolist())),
        ))
        remaining -= cells

    token = _route_counts.set(observe)
    try:
        yield records
    finally:
        _route_counts.reset(token)


@dataclass(frozen=True)
class PackedRead:
    shard: int
    offset: int
    payload_bytes: int
    storage_bytes: int
    elapsed_ns: int
    page: bool = False
    replica_lane: int | None = None


@dataclass
class PackedRequest:
    request_id: int
    phase: str
    layer: int
    microbatch: int
    demand: PackedDemand
    started_ns: int
    reads: list[PackedRead] = data_field(default_factory=list)
    h2d_bytes: int = 0
    h2d_ops: int = 0
    submitted_ns: int | None = None
    ready: Any = data_field(default=None, repr=False)
    prefetch: bool = False
    host_warm: bool = False
    gds: bool = False
    cancelled: bool = False
    route_id: int | None = None

    @property
    def storage_bytes(self):
        return sum(read.storage_bytes for read in self.reads)

    @property
    def decoded_bytes(self):
        return sum(read.payload_bytes for read in self.reads if read.page and read.storage_bytes < read.payload_bytes)


@dataclass
class _Capture:
    record: PackedRequest | None
    shards: dict
    budget: Any
    storage_counter: PackedStorageCounter | None = None
    phase: str | None = None

    def read(self, shard, offset, payload, storage, started, *, page=False, replica_lane=None):
        if self.storage_counter is not None:
            phase = self.record.phase if self.record is not None else self.phase
            self.storage_counter.add(storage, phase=phase)
        if self.record is None:
            return
        self.budget(self.record, PackedRead(
            self.shards[shard], offset, payload, storage,
            max(0, int((time.perf_counter() - started) * 1e9)), page, replica_lane,
        ))


class PackedStorageCounter:
    """Aggregate completed storage and H2D bytes per phase without retaining requests or CUDA events."""

    def __init__(self, *, parent: PackedStorageCounter | None = None):
        self._lock = threading.Lock()
        self._parent = parent
        self._bytes = 0
        self._bytes_by_phase: dict[str, int] = defaultdict(int)
        self._h2d_by_phase: dict[str, int] = defaultdict(int)
        self.passes = 0

    @contextmanager
    def measure(self):
        self.passes += 1
        token = _storage.set(self)
        try:
            yield
        finally:
            _storage.reset(token)

    def mean_bytes(self):
        with self._lock:
            return self._bytes // self.passes if self.passes else 0

    def add(self, size: int, *, phase: str | None = None):
        resolved_phase = phase if phase is not None else _phase.get()[0]
        with self._lock:
            self._bytes += size
            self._bytes_by_phase[resolved_phase] += size
        if self._parent is not None:
            self._parent.add(size, phase=resolved_phase)

    def add_h2d(self, size: int, *, phase: str | None = None):
        resolved_phase = phase if phase is not None else _phase.get()[0]
        with self._lock:
            self._h2d_by_phase[resolved_phase] += size
        if self._parent is not None:
            self._parent.add_h2d(size, phase=resolved_phase)

    def phase_bytes(self, phase: str) -> int:
        with self._lock:
            return int(self._bytes_by_phase.get(phase, 0))

    def phase_h2d_bytes(self, phase: str) -> int:
        with self._lock:
            return int(self._h2d_by_phase.get(phase, 0))

    def snapshot_by_phase(self) -> dict[str, dict[str, int]]:
        with self._lock:
            phases = sorted(set(self._bytes_by_phase) | set(self._h2d_by_phase))
            return {
                phase: {
                    "storage_bytes": int(self._bytes_by_phase.get(phase, 0)),
                    "h2d_bytes": int(self._h2d_by_phase.get(phase, 0)),
                }
                for phase in phases
            }

    @contextmanager
    def acquire(self, reader, keys, indices, device, trace, *, origin=None):
        # Preserve the enclosing diagnostic's row/read limits and phase.
        context = trace(reader, keys, indices, device, origin=origin) if trace is not None else nullcontext()
        resolved_phase = origin[0] if origin is not None else _phase.get()[0]
        with context as record:
            parent = _request.get() if trace is not None else None
            shards = parent.shards if parent else {reader._region(key).shard: 0 for key in keys}
            token = _request.set(
                _Capture(record, shards, parent.budget if parent else None, self, phase=resolved_phase)
            )
            try:
                yield record
            finally:
                _request.reset(token)


def _upload(size, ops):
    request = _request.get()
    if request is not None:
        if request.storage_counter is not None:
            phase = request.record.phase if request.record is not None else request.phase
            request.storage_counter.add_h2d(size, phase=phase)
        if request.record is not None:
            request.record.h2d_bytes += size
            request.record.h2d_ops += ops


def _run_read(request, read, *args):
    token = _request.set(request)
    try:
        return read(*args)
    finally:
        _request.reset(token)


def trace_warm_job(job):
    """Pass only the submitting traffic scope and phase to the host worker."""
    scope = _traffic.get()
    if scope is None or not scope.include_prefetch:
        return job
    origin = _phase.get()

    def run():
        traffic = _traffic.set(scope)
        phase = _phase.set(origin)
        try:
            return job()
        finally:
            _phase.reset(phase)
            _traffic.reset(traffic)

    return run


def trace_warm_read(reader, key, rows):
    scope = _traffic.get()
    acquire = scope.callback if scope is not None and scope.include_prefetch else None
    if acquire is None:
        return nullcontext()
    return acquire(reader, (key,), tuple(sorted(rows)), "cpu", origin=_phase.get(), host_warm=True)


def trace_prefetch(reader, key, rows, target, loader, *, cancellation=()):
    """Attribute executed transfers to their submission phase, including unused results."""
    scope = _traffic.get()
    storage = _storage.get()
    if (storage is None and (scope is None or not scope.include_prefetch)) or not hasattr(reader, "_region"):
        return loader
    origin = _phase.get()

    def run(*args):
        acquire = scope.callback if scope is not None and scope.include_prefetch else None
        if acquire is None and storage is None:
            return loader(*args)
        context = (storage.acquire(reader, (key,), rows, target, acquire, origin=origin) if storage is not None
                   else acquire(reader, (key,), rows, target, origin=origin))
        with context as record:
            if record is None:
                return loader(*args)
            try:
                result = loader(*args)
            except cancellation:
                record.cancelled = True
                record.submitted_ns = time.perf_counter_ns()
                raise
            if cancellation and result is None:
                record.cancelled = True
            record.ready = getattr(result, "ready", None)
            return result

    return run


@contextmanager
def capture_packed_traffic(
    *, max_rows: int, max_reads: int | None = None, include_prefetch: bool = False,
    decodes: list[ExpertDecode] | None = None,
    decode_tiles: bool = False,
    saves: list[GroupedSave] | None = None,
) -> Iterator[list[PackedRequest]]:
    """Trace demand and optionally executed prefetches. Drain readers inside the scope for full totals.

    The row budget includes both kinds of request. Only decode_tiles waits for CUDA at exit.
    Pass an empty list for a separate max_rows budget of logical expert decodes.
    An empty saves list enables a separate max_rows budget of grouped autograd
    tensor saves before any compression or offload hooks.
    """
    if type(max_rows) is not int or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    if decode_tiles and decodes is None:
        raise ValueError("decode_tiles requires a decode trace.")
    pending = [] if decode_tiles else None
    remaining = max_rows
    remaining_reads = max_rows if max_reads is None else max_reads
    if type(remaining_reads) is not int or remaining_reads <= 0:
        raise ValueError("max_reads must be a positive integer.")
    lock = threading.Lock()
    overflow = None

    def append_read(record, read):
        nonlocal remaining_reads, overflow
        with lock:
            if not remaining_reads:
                if record.host_warm or (record.gds and record.prefetch):
                    overflow = "max_reads"
                raise PackedTraceOverflow("Packed traffic trace exceeds max_reads.")
            remaining_reads -= 1
            record.reads.append(read)

    records = []
    fields, shards = {}, {}

    def reserve(reader, keys, indices, origin, host_warm):
        nonlocal remaining, overflow

        if len(keys) * len(indices) > remaining:
            if host_warm or (reader._gds is not None and origin is not None):
                overflow = "max_rows"
            raise OverflowError("Packed traffic trace exceeds max_rows.")
        remaining -= len(keys) * len(indices)
        sizes, local, counts = [], {}, []
        for key in keys:
            region = reader._region(key)
            epoch = reader._cache_epoch
            local[region.shard] = shards.setdefault((epoch, region.shard), len(shards))
            sizes.append((fields.setdefault((epoch, key), len(fields)), region.nbytes // max(1, region.shape[0])))
            counts.append(region.shape[0])
        demand = PackedDemand(tuple(sizes), reader._normalize_indices(keys[0], indices), tuple(counts))
        phase, layer, microbatch, route_id = origin or _phase.get()
        record = PackedRequest(
            len(records), phase, layer, microbatch, demand, time.perf_counter_ns(), prefetch=origin is not None,
            gds=reader._gds is not None, route_id=route_id,
        )
        records.append(record)
        return record, local

    @contextmanager
    def acquire(reader, keys, indices, device, *, origin=None, host_warm=False):
        import torch

        with lock:
            record, local = reserve(reader, keys, indices, origin, host_warm)
            record.host_warm = host_warm
        token = _request.set(_Capture(record, local, append_read))
        try:
            yield record
            target = torch.device(device)
            if target.type == "cuda" and not record.prefetch:
                record.ready = torch.cuda.current_stream(target).record_event()
            record.submitted_ns = time.perf_counter_ns()
        finally:
            _request.reset(token)

    with _capture_scope(_traffic, acquire, include_prefetch=include_prefetch) as scope:
        if decodes is not None:
            if decodes:
                raise ValueError("Provide an empty decode trace per capture.")
            scope.decode = _decode_recorder(decodes, max_rows, lock, pending)
        if saves is not None:
            if saves:
                raise ValueError("Provide an empty grouped save trace per capture.")
            scope.saves = _save_recorder(saves, max_rows, lock)
        yield records
    # Speculation absorbs worker failures so demand can retry. A truncated
    # trace must still fail explicitly when the enclosing capture finishes.
    if overflow is not None:
        raise OverflowError(f"Packed traffic trace exceeds {overflow}.")
    if pending:
        _resolve_tiles(decodes, pending)


@dataclass(frozen=True)
class GroupedSave:
    """One explicit save in a grouped MoE operation, with anonymous storage identity."""

    phase: str
    layer: int
    microbatch: int
    route_id: int | None
    operation: str
    role: str
    device: str
    logical_bytes: int
    storage_id: int
    storage_bytes: int


def _save_recorder(records, remaining, lock):
    storages = WeakKeyDictionary()
    ids = count()

    def append(operation, roles, tensors):
        nonlocal remaining
        with lock:
            if len(tensors) > remaining:
                raise PackedTraceOverflow("Grouped save trace exceeds max_rows.")
            remaining -= len(tensors)
            for role, tensor in zip(roles, tensors, strict=True):
                storage = tensor.untyped_storage()
                if storage not in storages:
                    storages[storage] = next(ids)
                records.append(GroupedSave(
                    *_phase.get(), operation, role, str(tensor.device), tensor.numel() * tensor.element_size(),
                    storages[storage], storage.nbytes(),
                ))

    return append


def trace_grouped_save(ctx, operation, roles, *tensors):
    scope = _grouped_saves.get()
    if scope is not None and scope.saves is not None and any(ctx.needs_input_grad):
        scope.saves(operation, roles, tensors)


@dataclass(frozen=True)
class SavedVolume:
    tensors: int
    logical_bytes: int
    storage_bytes: int


def summarize_grouped_saves(records: Sequence[GroupedSave]) -> dict[tuple[str, str, str, str], SavedVolume]:
    """Deduplicate backing storage per phase, operation, role and device.

    This is cumulative volume. Storage shared by different operations appears
    in each group and the sums do not represent peak live memory.
    """
    groups = defaultdict(list)
    for record in records:
        groups[record.phase, record.operation, record.role, record.device].append(record)
    result = {}
    for key, group in groups.items():
        storage = {r.storage_id: r.storage_bytes for r in group}
        result[key] = SavedVolume(len(group), sum(r.logical_bytes for r in group), sum(storage.values()))
    return result


@dataclass(frozen=True)
class ExpertDecode:
    phase: str
    layer: int
    microbatch: int
    route_id: int | None
    store: int
    key: str
    codec: str
    fused: bool
    groups: tuple[int, ...] | None
    count: int
    row_bytes: int
    graph_replay: bool = False
    row_tiles: tuple[int, ...] | None = None


def _snapshot_vector(vector):
    """Keep immutable routing data without a host wait in the projection loop."""
    import torch

    if vector.is_cuda:
        stream = torch.cuda.current_stream(vector.device)
        with torch.cuda.device(vector.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Collect decode tiles at replay outside CUDA graph capture.")
        host = torch.empty(vector.shape, dtype=vector.dtype, device="cpu", pin_memory=True)
        host.copy_(vector.detach(), non_blocking=True)
        vector.record_stream(stream)
        return host, stream.record_event()
    return vector.detach().clone(), None


def _resolve_tiles(records, pending):
    for indices, boundaries, padded, ids in pending:
        groups = tiles = None
        if ids is not None:
            values, ready = ids
            ready.synchronize()
            groups = tuple(values.tolist())
        if boundaries is not None:
            values, ready = boundaries
            if ready is not None:
                ready.synchronize()
            ends = values.tolist()
            if padded is not None:
                ends[-1] = padded
            tiles = tuple((right - left + 15) // 16 for left, right in zip([0, *ends[:-1]], ends, strict=True))
        for index in indices:
            entry = records[index]
            records[index] = replace(entry, groups=entry.groups if groups is None else groups, row_tiles=tiles)


def _decode_recorder(records, remaining, lock, pending):
    stores = WeakKeyDictionary()
    ids = count()

    def append(store, keys, start, stop, group_ids, dtype, fused, ends, padded, graph):
        nonlocal remaining
        with lock:
            n = stop - start
            if n * len(keys) > remaining:
                raise PackedTraceOverflow("Expert decode trace exceeds max_rows.")
            remaining -= n * len(keys)
            if store not in stores:
                stores[store] = next(ids)
            groups = None
            if group_ids is None:
                groups = tuple(range(start, stop))
            elif isinstance(group_ids, (list, range)):
                groups = tuple(group_ids)
            elif group_ids.device.type == "cpu":
                groups = tuple(group_ids[start:stop].tolist())
            if pending is not None:
                selected = _snapshot_vector(group_ids[start:stop]) if groups is None else None
                boundaries = _snapshot_vector(ends) if fused and ends is not None else None
                if selected is not None or boundaries is not None:
                    pending.append((range(len(records), len(records) + len(keys)), boundaries, padded, selected))
            for key in keys:
                _, rows, columns = store.expert_weight_shape(key)
                records.append(ExpertDecode(
                    *_phase.get(), stores[store], key, store.quant_format, fused,
                    groups, n, rows * columns * dtype.itemsize, graph,
                ))

    return append


def tracing_expert_decodes():
    scope = _traffic.get()
    return scope is not None and scope.decode is not None


def recording_packed_graph():
    return _suppress_capture_decodes() if tracing_expert_decodes() else nullcontext()


@contextmanager
def _suppress_capture_decodes():
    token = _recording_graph.set(True)
    try:
        yield
    finally:
        _recording_graph.reset(token)


def trace_expert_decode(store, keys, start, stop, group_ids, dtype, *, fused=False, ends=None):
    scope = _traffic.get()
    if scope is not None and scope.decode is not None and not _recording_graph.get():
        scope.decode(store, keys, start, stop, group_ids, dtype, fused, ends, None, False)


def trace_graph_mlp(store, start, stop, dtype, *, ends=None, bucket=None, fused=True):
    scope = _traffic.get()
    if scope is None or scope.decode is None:
        return
    gate = ("W_gate_up",) if store.has_fused_gate_up else ("W_gate", "W_up")
    down_dtype = store.expert_weight_dtype("W_down")
    if dtype == down_dtype:
        scope.decode(store, (*gate, "W_down"), start, stop, None, dtype, fused, ends, bucket, True)
    else:
        scope.decode(store, gate, start, stop, None, dtype, fused, ends, bucket, True)
        scope.decode(store, ("W_down",), start, stop, None, down_dtype, fused, ends, bucket, True)


@dataclass(frozen=True)
class DecodeTraffic:
    materialized_bytes: int
    fused_bytes: int
    unique_bytes: int | None
    tiled_fused_bytes: int | None = None
    graph_bytes: int = 0
    unique_tiled_bytes: int | None = None

    @property
    def tile_amplification(self):
        if self.unique_tiled_bytes:
            return self.tiled_fused_bytes / self.unique_tiled_bytes
        return None

    @property
    def amplification(self):
        if self.unique_bytes:
            return (self.materialized_bytes + self.fused_bytes) / self.unique_bytes
        return None


def summarize_expert_decodes(records: Sequence[ExpertDecode]) -> dict[str, DecodeTraffic]:
    """Logical matrix volume per call or replay, plus optional Triton row-tile repeats.

    Device-only IDs leave the distinct volume unknown unless decode_tiles resolves them.
    Different decode widths count as separate representations.
    """
    phases = defaultdict(list)
    for record in records:
        phases[record.phase].append(record)
    result = {}
    for phase, entries in phases.items():
        unique = set()
        totals = [0, 0]
        for entry in entries:
            totals[entry.fused] += entry.count * entry.row_bytes
            if entry.groups is not None:
                unique.update((entry.store, entry.key, group, entry.row_bytes) for group in entry.groups)
        known = all(entry.groups is not None for entry in entries)
        fused = [e for e in entries if e.fused]
        tiled = (sum(sum(e.row_tiles) * e.row_bytes for e in fused)
                 if all(e.row_tiles is not None for e in fused) else None)
        graph = sum(e.count * e.row_bytes for e in entries if e.graph_replay)
        distinct_tiles = None
        if tiled is not None and all(e.groups is not None for e in fused):
            active = {
                (e.store, e.key, group, e.row_bytes)
                for e in fused for group, tiles in zip(e.groups, e.row_tiles, strict=True) if tiles
            }
            distinct_tiles = sum(row[-1] for row in active)
        result[phase] = DecodeTraffic(
            *totals, sum(row[-1] for row in unique) if known else None, tiled, graph, distinct_tiles,
        )
    return result


@dataclass(frozen=True)
class DiskReadComparison:
    """System-wide device reads and packed reader bytes over the same interval."""

    device_bytes: dict[str, int]
    reader_bytes: int

    @property
    def difference_bytes(self) -> int:
        return sum(self.device_bytes.values()) - self.reader_bytes


@dataclass
class PackedDiskCapture:
    records: list[PackedRequest]
    comparison: DiskReadComparison | None = None


def sample_disk_reads(disks: Sequence[str]) -> dict[str, int]:
    """Sample explicitly selected system-wide read counters without recording individual requests."""
    import psutil

    if isinstance(disks, str):
        raise ValueError("Provide a sequence of disk names.")
    names = tuple(disks)
    if (not names or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected distinct nonempty disk names.")
    counters = psutil.disk_io_counters(perdisk=True, nowrap=False)
    if not counters or any(name not in counters for name in names):
        raise RuntimeError("Requested disk read counters are unavailable.")
    values = {name: counters[name].read_bytes for name in names}
    if any(value < 0 for value in values.values()):
        raise RuntimeError("Invalid disk read counter.")
    return values


def disk_read_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    if before.keys() != after.keys():
        raise RuntimeError("Disk names changed during capture.")
    delta = {name: after[name] - before[name] for name in before}
    if any(size < 0 for size in delta.values()):
        raise RuntimeError("Disk read counter reset during capture.")
    return delta


@contextmanager
def capture_packed_disk_traffic(
    *, disks: Sequence[str], max_rows: int, max_reads: int | None = None,
) -> Iterator[PackedDiskCapture]:
    """Compare completed packed I/O with explicit OS disks. Drain workers before exiting."""
    names = disks if isinstance(disks, str) else tuple(disks)
    with capture_packed_traffic(max_rows=max_rows, max_reads=max_reads, include_prefetch=True) as records:
        capture = PackedDiskCapture(records)
        before = sample_disk_reads(names)
        yield capture
    after = sample_disk_reads(names)
    delta = disk_read_delta(before, after)
    if any(record.submitted_ns is None for record in records):
        raise ValueError("Cannot compare incomplete packed requests.")
    capture.comparison = DiskReadComparison(delta, sum(record.storage_bytes for record in records))


@dataclass(frozen=True)
class RowLifetime:
    first_request: int
    last_request: int
    requests: int
    adjacent_microbatch_hits: int


def packed_row_lifetimes(records: Sequence[PackedRequest]) -> dict[tuple[int, int], RowLifetime]:
    """Count reuse across consecutive microbatches of the same layer and phase."""
    result = {}
    previous = {}
    for request in records:
        if request.submitted_ns is None:
            raise ValueError("Cannot analyze an incomplete packed request.")
        if request.prefetch:
            continue
        index = request.request_id
        rows = set(request.demand.rows)
        for field_id in dict(request.demand.fields):
            for row in rows:
                key = field_id, row
                context = request.phase, request.layer, key
                last = previous.get(context)
                micro = request.microbatch
                adjacent = int(last is not None and micro > 0 and last == micro - 1)
                previous[context] = micro
                prior = result.get(key, RowLifetime(index, index, 0, 0))
                result[key] = RowLifetime(prior.first_request, index, prior.requests + 1,
                                          prior.adjacent_microbatch_hits + adjacent)
    return result


@dataclass(frozen=True)
class PhaseTraffic:
    requests: int
    unique_bytes: int
    requested_bytes: int
    storage_bytes: int
    h2d_bytes: int
    decoded_bytes: int
    prefetches: int = 0
    prefetched_h2d_bytes: int = 0
    prefetched_storage_bytes: int = 0

    @property
    def amplification(self) -> dict[str, float]:
        """Bytes per distinct logical byte requested within this phase."""
        return {
            lane: getattr(self, lane + "_bytes") / self.unique_bytes if self.unique_bytes else 0.0
            for lane in ("requested", "storage", "h2d", "decoded")
        }


def summarize_packed_traffic(records: Sequence[PackedRequest]) -> dict[str, PhaseTraffic]:
    """Aggregate one trace or a cold/steady slice of it without waiting for CUDA."""
    phases = defaultdict(list)
    for record in records:
        if record.submitted_ns is None:
            raise ValueError("Cannot summarize an incomplete packed request.")
        phases[record.phase].append(record)
    result = {}
    for phase, group in phases.items():
        sizes = {}
        requested = 0
        prefetched = []
        for record in group:
            if record.prefetch:
                prefetched.append(record)
                continue
            for key, size in record.demand.fields:
                requested += size * len(record.demand.rows)
                for row in record.demand.rows:
                    sizes[key, row] = size
        result[phase] = PhaseTraffic(
            len(group) - len(prefetched), sum(sizes.values()), requested,
            sum(r.storage_bytes for r in group), sum(r.h2d_bytes for r in group), sum(r.decoded_bytes for r in group),
            len(prefetched), sum(r.h2d_bytes for r in prefetched), sum(r.storage_bytes for r in prefetched),
        )
    return result


@dataclass(frozen=True)
class PackedDemand:
    """One consumer call, with opaque field IDs and physical group indices."""

    fields: tuple[tuple[int, int], ...]  # (field, bytes per row)
    rows: tuple[int, ...]
    field_rows: tuple[int, ...] = ()


@contextmanager
def capture_unique_packed_bytes(totals: list[int], layer: int):
    """Count distinct logical packed rows during one no-grad forward layer."""
    parent = _row_observer.get()
    seen = defaultdict(set)

    def observe(reader, keys, indices):
        if parent is not None and parent.callback is not None:
            parent.callback(reader, keys, indices)
        rows = reader._normalize_indices(keys[0], indices)
        for key in keys:
            known = seen[reader._cache_epoch, key]
            before = len(known)
            known.update(rows)
            if len(known) != before:
                region = reader._region(key)
                totals[layer] += (len(known) - before) * (region.nbytes // region.shape[0])

    with _capture_scope(_row_observer, observe):
        yield


@contextmanager
def capture_packed_demand(*, max_rows: int) -> Iterator[list[PackedDemand]]:
    """Capture logical borrows, including grouped autograd workers, without tensor contents."""

    if type(max_rows) is not int or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    fields = {}
    records = []
    remaining = max_rows

    lock = threading.Lock()

    def append(reader, keys, indices):
        nonlocal remaining
        remaining -= len(keys) * len(indices)
        if remaining < 0:
            raise OverflowError("Packed demand trace exceeds max_rows.")
        sizes = []
        counts = []
        for key in keys:
            region = reader._region(key)
            field = fields.setdefault((reader._cache_epoch, key), len(fields))
            sizes.append((field, region.nbytes // max(1, region.shape[0])))
            counts.append(region.shape[0])
        records.append(PackedDemand(tuple(sizes), reader._normalize_indices(keys[0], indices), tuple(counts)))

    def observe(reader, keys, indices):
        with lock:
            append(reader, keys, indices)

    with _capture_scope(_row_observer, observe):
        yield records


@dataclass(frozen=True)
class ReplayPlan:
    host_bytes: int
    device_bytes: int
    disk_bytes_per_ms: float
    link_bytes_per_ms: float
    lookahead: int = 0
    policy: str = "lru"
    disk_request_ms: float = 0.0
    segment_bytes: int = 32 << 20
    staging_capacity: int | None = None
    link_batch_ms: float = 0.0
    disk_busy_ms: tuple[tuple[float, float], ...] = ()
    link_busy_ms: tuple[tuple[float, float], ...] = ()
    full_scan: bool = False

    def __post_init__(self):
        for value in (self.host_bytes, self.device_bytes, self.lookahead, self.segment_bytes):
            if type(value) is not int or value < 0:
                raise ValueError("Capacities and lookahead must be non-negative integers.")
        if self.segment_bytes == 0 or self.policy not in {"lru", "next_use", "value"}:
            raise ValueError("Expected positive segment size and lru, next_use or value policy.")
        for rate in (self.disk_bytes_per_ms, self.link_bytes_per_ms):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("Transfer rates must be finite and positive.")
        if self.staging_capacity is not None and (type(self.staging_capacity) is not int or self.staging_capacity < 0):
            raise ValueError("Staging capacity must be a non-negative integer.")
        for cost in (self.disk_request_ms, self.link_batch_ms):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Request cost must be finite and non-negative.")
        if type(self.full_scan) is not bool:
            raise ValueError("full_scan must be a boolean.")
        for intervals in (self.disk_busy_ms, self.link_busy_ms):
            previous = 0.0
            for start, end in intervals:
                if not previous <= start < end or not math.isfinite(end):
                    raise ValueError("Busy intervals must be finite, ordered, nonnegative and disjoint.")
                previous = end


class _ReplayLane:
    """Pause transfer service during measured intervals occupied by other work."""

    def __init__(self, intervals):
        self.intervals = deque(intervals)
        self.end = 0.0
        self.blocked = 0.0

    def submit(self, release, duration):
        start = max(self.end, release)
        self.end = start + duration
        while self.intervals and self.intervals[0][0] < self.end:
            left, right = self.intervals.popleft()
            delay = max(0.0, right - max(left, start))
            self.end += delay
            self.blocked += delay
        return self.end


class _Tier:
    def __init__(self, budget, future, policy, sizes, rate, request_ms=0.0):
        self.free = budget
        self.entries = OrderedDict()
        self.future = future
        self.policy = policy
        self.sizes = sizes
        self.rate = rate
        self.request_ms = request_ms

    def hit(self, key):
        if key not in self.entries:
            return False
        self.entries.move_to_end(key)
        return True

    def eviction_rank(self, key):
        queue = self.future[key]
        if self.policy == "value":
            # Approximate saved service time per retained byte. Ranking uses
            # isolated row costs, while replay bills actual coalesced requests.
            size = self.sizes[key[0]]
            return -len(queue) * (self.request_ms / size + 1 / self.rate)
        return queue[0] if queue else math.inf

    def admit(self, key, size):
        if self.policy != "lru":
            victims = []
            available = self.free
            if size > available:
                for victim in sorted(self.entries, key=self.eviction_rank, reverse=True):
                    if self.eviction_rank(victim) <= self.eviction_rank(key):
                        return
                    victims.append(victim)
                    available += self.entries[victim]
                    if available >= size:
                        break
                if available < size:
                    return
            for victim in victims:
                self.free += self.entries.pop(victim)
        else:
            while size > self.free:
                self.free += self.entries.popitem(last=False)[1]
        self.entries[key] = size
        self.free -= size


@dataclass(frozen=True)
class ReplayEstimate:
    requested_bytes: int
    unique_bytes: int
    disk_bytes: int
    link_bytes: int
    disk_requests: int
    disk_ms: float
    link_ms: float
    exposed_ms: float
    total_ms: float
    max_pause_ms: float
    adjacent_shared_bytes: int
    peak_staging_bytes: int
    peak_live_bytes: int
    on_time_link_bytes: int
    late_link_bytes: int
    staging_delays: int = 0
    link_batches: int = 0
    disk_blocked_ms: float = 0.0
    link_blocked_ms: float = 0.0


class _StagingOverflow(ValueError):
    """A single demand exceeds the modeled staging area."""


def replay_packed_demand(
    trace: Sequence[PackedDemand], compute_ms: Sequence[float], plan: ReplayPlan,
) -> ReplayEstimate:
    """Estimate ideal demand-order staging with serial disk and link lanes.

    Cache payload budgets exclude staging. Up to lookahead future batches can
    be in flight. All rows of a batch are staged before its compute starts.
    A finite staging capacity delays admission until earlier compute releases
    enough space. Each nonempty H2D batch incurs one fixed link setup cost.
    The future-use heuristic sees logical uses, including device hits.
    """
    if len(compute_ms) != len(trace) or any(t < 0 or not math.isfinite(t) for t in compute_ms):
        raise ValueError("Supply a finite non-negative compute duration per request.")
    future = defaultdict(deque)
    sizes = {}
    field_counts = {}
    requested = shared = 0
    previous = set()
    for i, record in enumerate(trace):
        current = set()
        if plan.full_scan:
            if len(record.field_rows) != len(record.fields):
                raise ValueError("Full scans require the physical row count of each field.")
            for (field, _), count in zip(record.fields, record.field_rows, strict=True):
                if (type(count) is not int or count < 0 or field_counts.setdefault(field, count) != count
                        or any(row < 0 or row >= count for row in record.rows)):
                    raise ValueError("Inconsistent physical row count for full scan.")
        for field, size in record.fields:
            if size <= 0 or sizes.setdefault(field, size) != size:
                raise ValueError("Each field must have a fixed positive row size.")
            requested += len(record.rows) * size
            for row in record.rows:
                key = field, row
                if key not in current:
                    current.add(key)
                    future[key].append(i)
        shared += sum(sizes[field] for field, _ in previous & current)
        previous = current

    changes = [0] * (len(trace) + 1)
    for (field, _), uses in future.items():
        changes[uses[0]] += sizes[field]
        changes[uses[-1] + 1] -= sizes[field]
    peak_live = live = 0
    for change in changes:
        live += change
        peak_live = max(live, peak_live)
    staged = deque()
    staging = peak_staging = 0
    staging_delays = link_batches = 0
    host = _Tier(plan.host_bytes, future, plan.policy, sizes, plan.disk_bytes_per_ms, plan.disk_request_ms)
    device = _Tier(plan.device_bytes, future, plan.policy, sizes, plan.link_bytes_per_ms)
    on_time = 0
    disk_bytes = link_bytes = requests = 0
    disk_lane = _ReplayLane(plan.disk_busy_ms)
    link_lane = _ReplayLane(plan.link_busy_ms)
    stalls = worst = 0.0
    ends = [0.0]
    for i, record in enumerate(trace):
        disk = link = count = 0
        for field, size in dict(record.fields).items():
            last = None
            extent = 0
            scanned = False
            for row in sorted(set(record.rows)):
                key = field, row
                future[key].popleft()
                if device.hit(key):
                    continue
                link += size
                if not host.hit(key):
                    if plan.full_scan:
                        if not scanned:
                            volume = size * field_counts[field]
                            disk += volume
                            count += (volume + plan.segment_bytes - 1) // plan.segment_bytes
                            scanned = True
                    else:
                        disk += size
                        if last is None or row != last + 1:
                            extent = 0
                        count += (extent + size + plan.segment_bytes - 1) // plan.segment_bytes - bool(extent)
                        extent = (extent + size) % plan.segment_bytes
                        last = row
                    if size <= plan.host_bytes:
                        host.admit(key, size)
                if size <= plan.device_bytes:
                    device.admit(key, size)
        while len(staged) > plan.lookahead:
            staging -= staged.popleft()
        if plan.staging_capacity is not None:
            if link > plan.staging_capacity:
                raise _StagingOverflow("Single demand exceeds staging capacity.")
            if staging + link > plan.staging_capacity:
                staging_delays += 1
                while staging + link > plan.staging_capacity:
                    staging -= staged.popleft()
        release = ends[i - len(staged)]
        staged.append(link)
        staging += link
        peak_staging = max(peak_staging, staging)
        disk_bytes += disk
        link_bytes += link
        requests += count
        ready = release
        if disk:
            ready = disk_lane.submit(release, disk / plan.disk_bytes_per_ms + count * plan.disk_request_ms)
        if link:
            link_batches += 1
            ready = link_lane.submit(ready, link / plan.link_bytes_per_ms + plan.link_batch_ms)
        pause = max(0.0, ready - ends[-1])
        if not pause:
            on_time += link
        stalls += pause
        worst = max(worst, pause)
        ends.append(ends[-1] + pause + compute_ms[i])
    return ReplayEstimate(
        requested, sum(sizes[field] for field, _ in future), disk_bytes, link_bytes, requests,
        disk_bytes / plan.disk_bytes_per_ms + requests * plan.disk_request_ms,
        link_bytes / plan.link_bytes_per_ms + link_batches * plan.link_batch_ms,
        stalls, ends[-1], worst, shared, peak_staging, peak_live,
        on_time, link_bytes - on_time, staging_delays, link_batches,
        disk_lane.blocked, link_lane.blocked,
    )


@dataclass(frozen=True)
class ReplayComparison:
    demand_only: ReplayEstimate
    configured: ReplayEstimate
    full_scan: ReplayEstimate
    known_addresses: ReplayEstimate
    relaxed_minimum_ms: float


def compare_replay_schedules(
    trace: Sequence[PackedDemand], compute_ms: Sequence[float], plan: ReplayPlan,
) -> ReplayComparison:
    """Compare address and timing controls with a lower bound for any cold schedule.

    Every distinct row in a prefix must have crossed both lanes by the
    corresponding compute start. Allow both lanes to begin at time zero,
    dropping dependencies, request overhead, staging limits and evictions only
    for this bound. No claim is made that a real scheduler can attain it.
    """
    configured = replay_packed_demand(trace, compute_ms, plan)
    demand_only = replay_packed_demand(trace, compute_ms, replace(plan, lookahead=0, full_scan=False))
    scan = replay_packed_demand(trace, compute_ms, replace(plan, full_scan=True))
    known = replay_packed_demand(trace, compute_ms, replace(plan, lookahead=len(trace), full_scan=False))
    disk = _ReplayLane(plan.disk_busy_ms)
    link = _ReplayLane(plan.link_busy_ms)
    seen = set()
    minimum = 0.0
    for record, duration in zip(trace, compute_ms, strict=True):
        extra = 0
        for field, size in record.fields:
            for row in record.rows:
                if (field, row) not in seen:
                    seen.add((field, row))
                    extra += size
        if extra:
            disk.submit(0, extra / plan.disk_bytes_per_ms)
            link.submit(0, extra / plan.link_bytes_per_ms)
        minimum = max(minimum, disk.end, link.end) + duration
    return ReplayComparison(demand_only, configured, scan, known, minimum)


def choose_replay_plan(
    trace: Sequence[PackedDemand], compute_ms: Sequence[float], candidates: Sequence[ReplayPlan],
    *, staging_bytes: int, max_pause_ms: float = math.inf,
) -> tuple[ReplayPlan, ReplayEstimate]:
    """Minimize modeled step time subject to staging and consumer pause limits."""
    best = None
    for plan in candidates:
        try:
            estimate = replay_packed_demand(trace, compute_ms, plan)
        except _StagingOverflow:
            continue
        if estimate.peak_staging_bytes <= staging_bytes and estimate.max_pause_ms <= max_pause_ms:
            score = estimate.total_ms, estimate.peak_staging_bytes, plan.lookahead
            if best is None or score < best[0]:
                best = (score, plan, estimate)
    if best is None:
        raise ValueError("No replay plan fits the staging and pause limits.")
    return best[1], best[2]
