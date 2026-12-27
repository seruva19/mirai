"""Bounded host cache for packed-stream slice and canonical expert-set requests."""

from __future__ import annotations

import heapq
import re
import threading
import time
from bisect import bisect_right
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import chain
from typing import Any


# Occupancy, high-water marks and policy settings describe the current reader.
_GAUGES = frozenset("""
    cache_capacity_bytes cache_resident_bytes cache_peak_bytes cache_entries
    cache_shared_rows cache_reserved_keys cache_active_reservations cache_scoped_device_rows
    cache_hot_scale_rows cache_scheduled_fields cache_pinned_bytes cache_exclusive_vram
    cache_vram_resident_keys cache_scan_resistant cache_ghost_entries cache_s3_small_entries
    cache_s3_main_entries cache_s3_ghost_entries cache_layer_quotas_active cache_tail_protected_keys
    worst_layer_miss_rate worst_layer_miss_bytes cache_churn_rate backward_gpu_pending
    backward_first_gemm_pending backward_first_gemm_ms backward_warm_depth backward_warm_budget_bytes
    prefetch_depth prefetch_inline prefetch_active prefetch_queued prefetch_peak_queued
    prefetch_far_outstanding pinned_in_flight_bytes pinned_peak_bytes noatime_shards random_advice_shards
    page_prefix_reserved_bytes io_uring_fixed_buffer_bytes io_uring_queue_depth io_uring_device_queues
    cuda_staging_arena_bytes cuda_prefetch_dense_arena_bytes cuda_prefetch_packed_arena_bytes
    wave_arena_bytes overlap_stall_ratio overlap_blocks_recorded replica_shards replica_inflight_bytes
    gds_compatibility_mode gds_direct_shards gds_batch_depth gds_alignment_bytes gds_ring_slots
    gds_ring_slot_bytes gds_raw_arena gds_vram_lookahead_slots gds_vram_lookahead_active_slots
""".split())


def snapshot_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Subtract cumulative counters between two snapshots in the same reset interval."""
    result = {
        key: value - before.get(key, 0) if type(value) in (int, float) and key not in _GAUGES else value
        for key, value in after.items()
    }
    if "overlap_stall_ratio" in after and (
        "overlap_exposed_io_wait_ms" in before or "overlap_t_block_compute_ms" in before
    ):
        exposed = result.get("overlap_exposed_io_wait_ms", 0.0)
        total = exposed + result.get("overlap_t_block_compute_ms", 0.0)
        result["overlap_stall_ratio"] = exposed / total if total > 0 else 0.0
    return result


PackedStreamCacheKey = tuple[str, str, tuple[int, ...]]
PackedStreamCacheValue = tuple[Any, ...]


_moe_reconstruction = ContextVar("moe_reconstruction", default=None)


class MoEReconstructionCache:
    """Keep exact grouped results within a single deterministic accumulation window."""

    def __init__(self, budget, anchors):
        self.budget = budget
        self.repeats = [0] * len(anchors)
        for i in range(len(anchors) - 2, -1, -1):
            if anchors[i] == anchors[i + 1]:
                self.repeats[i] = self.repeats[i + 1] + 1
        self.entries = {}
        self.used = self.peak = self.hits = self.mismatches = 0
        self.hit_layers = set()

    @contextmanager
    def bind(self, layer, micro, reads=None):
        if not self.repeats[layer]:
            yield
            return
        token = _moe_reconstruction.set((self, layer, micro, reads))
        try:
            yield
        finally:
            _moe_reconstruction.reset(token)

    def release(self, layer):
        for key in [key for key in self.entries if key[0] == layer]:
            self.used -= self.entries.pop(key)[1]

    def execute(self, layer, micro, reads, backend, module, inputs):
        import torch

        key = (layer, micro, module)
        if reads is None:
            entry = self.entries.get(key)
            if entry is not None:
                _, _, saved, result = entry
                if all(
                    x.device == y.device and x.dtype == y.dtype and x.shape == y.shape
                    and torch.equal(x.contiguous().view(torch.uint8), y.view(torch.uint8))
                    for x, y in zip(inputs, saved, strict=True)
                ):
                    self.hits += 1
                    self.hit_layers.add(layer)
                    return result.clone()
                self.mismatches += 1
            return backend(module, *inputs)

        before = reads.mean_bytes()
        result = backend(module, *inputs)
        size = result.nbytes + sum(x.nbytes for x in inputs)
        benefit = (reads.mean_bytes() - before) * self.repeats[layer]
        if not size or size > self.budget or benefit <= 0 or key in self.entries:
            return result
        score = benefit / size
        if self.used + size > self.budget:
            victims = []
            freed = 0
            for victim in sorted(self.entries, key=lambda k: self.entries[k][0]):
                value, cost = self.entries[victim][:2]
                if value >= score:
                    return result
                victims.append(victim)
                freed += cost
                if self.used + size - freed <= self.budget:
                    break
            for victim in victims:
                del self.entries[victim]
            self.used -= freed
        copies = tuple(x.clone(memory_format=torch.contiguous_format) for x in inputs)
        self.entries[key] = (score, size, copies, result.clone(memory_format=torch.contiguous_format))
        self.used += size
        self.peak = max(self.peak, self.used)
        return result


def _tensors_retained_bytes(tensors: Sequence[Any]) -> int:
    total = 0
    seen_storages: set[int] = set()
    for tensor in tensors:
        untyped = getattr(tensor, "untyped_storage", None)
        if callable(untyped):
            storage = untyped()
            ptr = int(storage.data_ptr())
            if ptr != 0:
                if ptr in seen_storages:
                    continue
                seen_storages.add(ptr)
            total += int(storage.nbytes())
        else:
            total += _tensor_nbytes(tensor)
    return total


class _BackwardWindow:
    """Budget warm reads from demand cadence, read throughput and CUDA readiness."""

    def __init__(self):
        self.transferred = 0
        self.pending = {}
        self.ready = {}
        self.useful = self.late = self.evicted = 0
        self.last = None
        self.interval = self.rate = 0.0
        self.depth = 1
        self.previous = (0, 0, 0)
        self.budget = 0
        self.fields = deque(maxlen=2)
        self.samples = deque()
        self.gpu_timely = self.gpu_late = self.gpu_dropped = 0
        self.gpu_previous = (0, 0)
        self.gpu_lag_ms = 0.0
        self.offers = deque(maxlen=2)
        self.awaiting_dispatch = set()
        self.gemm_events = deque()
        self.gemm_seconds = 0.0
        self.gemm_count = self.gemm_dropped = 0

    def observe_gemm(self, seconds):
        if seconds <= 0:
            return
        if self.gemm_seconds:
            seconds = 0.75 * self.gemm_seconds + 0.25 * min(seconds, 2 * self.gemm_seconds)
        self.gemm_seconds = seconds
        self.gemm_count += 1

    def collect(self):
        # Never synchronize a stream or wait for an earlier unfinished sample.
        for _ in range(len(self.gemm_events)):
            start, end = self.gemm_events.popleft()
            if start.query() and end.query():
                self.observe_gemm(start.elapsed_time(end) / 1000)
            else:
                self.gemm_events.append((start, end))
        for _ in range(len(self.samples)):
            sample = self.samples.popleft()
            demand, ready, size = sample
            if not demand.query() or not ready.query():
                self.samples.append(sample)
                continue
            delta = demand.elapsed_time(ready)
            if delta > 0:
                self.gpu_late += size
                self.gpu_lag_ms += delta
            else:
                self.gpu_timely += size

    def plan(self, now, cap, depth):
        if self.last is not None:
            elapsed = now - self.last
            if elapsed > 0:
                if self.interval:
                    # Do not let an optimizer step expand the steady-state interval.
                    self.interval = 0.75 * self.interval + 0.25 * min(elapsed, 2 * self.interval)
                else:
                    self.interval = elapsed
        self.last = now
        useful, late, evicted = (
            self.useful - self.previous[0], self.late - self.previous[1], self.evicted - self.previous[2],
        )
        self.previous = self.useful, self.late, self.evicted
        self.collect()
        timely = self.gpu_timely - self.gpu_previous[0]
        delayed = self.gpu_late - self.gpu_previous[1]
        self.gpu_previous = self.gpu_timely, self.gpu_late
        if evicted > useful:
            self.depth = max(1, self.depth - 1)
        elif delayed > timely or (not timely and (late > useful or (self.pending and not useful))):
            self.depth = min(depth, self.depth + 1)
        self.depth = min(self.depth, depth)
        self.budget = cap
        if self.rate and self.interval:
            # Only the nearest layer has a measured dispatch deadline. Each
            # additional layer contributes one more offer interval.
            lead = min(self.gemm_seconds, 2 * self.interval) if self.gemm_seconds else self.interval
            horizon = lead + self.interval * (self.depth - 1)
            self.budget = min(cap, max(1, int(self.rate * horizon)))
        return self.depth, self.budget

    def complete(self, size, seconds):
        self.pending.clear()
        if size > 0 and seconds > 0:
            rate = size / seconds
            self.rate = rate if not self.rate else 0.75 * self.rate + 0.25 * rate

    def demand(self, key):
        self.late += self.pending.pop(key, 0)
        self.useful += self.ready.pop(key, 0)

    def discard(self, key):
        self.evicted += self.ready.pop(key, 0)

    def snapshot(self):
        self.collect()
        return {
            "backward_gpu_timely_bytes": self.gpu_timely,
            "backward_gpu_late_bytes": self.gpu_late,
            "backward_gpu_lag_ms": self.gpu_lag_ms,
            "backward_gpu_pending": len(self.samples),
            "backward_gpu_dropped": self.gpu_dropped,
            "backward_first_gemm_ms": self.gemm_seconds * 1000,
            "backward_first_gemm_samples": self.gemm_count,
            "backward_first_gemm_pending": len(self.gemm_events),
            "backward_first_gemm_dropped": self.gemm_dropped,
            "backward_warm_useful_bytes": self.useful,
            "backward_warm_late_bytes": self.late,
            "backward_warm_evicted_bytes": self.evicted,
            "backward_warm_depth": self.depth,
            "backward_warm_budget_bytes": self.budget,
        }


class PackedStreamHostCache:
    """Byte-bounded cache over immutable host tensors returned by range reads."""

    def __init__(
        self,
        capacity_bytes: int = 0,
        *,
        eviction_policy: str = "lru",
        pin_layers: int = 0,
        streamed_fields: Sequence[str] = (),
        pinned_fraction: float = 0.0,
        scan_resistant: bool = False,
        exclusive_vram: bool = False,
        ghost_capacity: int = 4096,
        adaptive_backward: bool = False,
        share_runs: bool = False,
        scale_fields: Sequence[str] = (),
        layer_slot_quotas: Mapping[int, tuple[int, int]] | None = None,
    ) -> None:
        capacity = int(capacity_bytes)
        if capacity < 0:
            raise ValueError("Packed stream cache capacity must be >= 0 bytes.")
        if eviction_policy not in {"lru", "pinned_fraction", "schedule_opt", "scan_resistant", "hot_scales", "s3_fifo", "static_pin"}:
            raise ValueError(f"Unknown packed stream cache eviction policy {eviction_policy!r}.")
        self._pinned_fraction = float(pinned_fraction)
        if not 0 <= self._pinned_fraction <= 1:
            raise ValueError("Packed stream cache pinned fraction must be between 0 and 1.")
        self._eviction_policy = eviction_policy
        self.victim_selector = None
        self._static = eviction_policy == "static_pin"
        self._static_skips = 0
        self._pin_prefixes = None
        if type(pin_layers) is not int or pin_layers < 0 or (pin_layers and not self._static):
            raise ValueError("pin_layers must be nonnegative and requires static_pin when positive.")
        if pin_layers:
            prefixes = dict.fromkeys(field.partition(":")[0] for field in streamed_fields)
            self._pin_prefixes = frozenset(tuple(prefixes)[:pin_layers])
        self._s3_small: OrderedDict[PackedStreamCacheKey, int] = OrderedDict()
        self._s3_small_bytes = 0
        self._s3_main: OrderedDict[PackedStreamCacheKey, None] = OrderedDict()
        self._s3_ghost: OrderedDict[PackedStreamCacheKey, None] = OrderedDict()
        self._s3_freq: dict[PackedStreamCacheKey, int] = {}
        self._layer_slot_quotas: dict[int, tuple[int, int]] = {}
        if layer_slot_quotas is not None:
            for raw_lid, bounds in layer_slot_quotas.items():
                lid = int(raw_lid)
                floor, cap = int(bounds[0]), int(bounds[1])
                if lid < 0 or floor < 0 or cap < floor:
                    raise ValueError(f"Invalid layer slot quota ({lid}: {floor}, {cap}).")
                self._layer_slot_quotas[lid] = (floor, cap)
        self._layer_occupancy: Counter[int] = Counter()
        self._hot = None
        if eviction_policy == "hot_scales":
            if not capacity or not self._pinned_fraction or not scale_fields:
                raise ValueError("hot_scales requires a positive cache, protected fraction and scale fields.")
            self._scale_fields = frozenset(scale_fields)
            self._hot = OrderedDict()
            self._prefetching = ContextVar("packed_scale_prefetch", default=False)
            self._promotions = self._demotions = 0
        self._scan_resistant = bool(scan_resistant) or eviction_policy == "scan_resistant"
        self._exclusive_vram = bool(exclusive_vram)
        self._ghost_capacity = max(64, int(ghost_capacity))
        self._ghost_history: OrderedDict[PackedStreamCacheKey, None] = OrderedDict()
        self._vram_resident_keys: set[PackedStreamCacheKey] = set()
        self._tail_protected_keys: set[PackedStreamCacheKey] = set()
        self._scan_rejections = 0
        self._exclusive_evictions = 0
        self._exclusive_evicted_bytes = 0
        self._exclusive_skips = 0
        self._pinned_keys: set[PackedStreamCacheKey] = set()
        self._pinned_bytes = self._pinned_skips = self._opt_skips = 0
        self._positions: dict[PackedStreamCacheKey, list[int]] = {}
        self._schedule_size = 0
        self._explicit_schedule = False
        self._layer_schedule: dict[str, tuple[int, frozenset[int]]] = {}
        self._cursor = -1
        self._pending_misses: Counter[PackedStreamCacheKey] = Counter()
        self._capacity_bytes = capacity
        self._configured_capacity = capacity
        self._entries: OrderedDict[
            PackedStreamCacheKey, tuple[PackedStreamCacheValue, int]
        ] = OrderedDict()
        self.share_runs = share_runs
        self._run_views: dict[PackedStreamCacheKey, Any] = {}
        self.defer_row_copy = self._static and not share_runs
        self._slabs: dict[PackedStreamCacheKey, tuple[PackedStreamCacheKey, ...]] | None = {} if share_runs else None
        self._shared_bytes = self._compacted_bytes = 0
        self._unpinned: OrderedDict[PackedStreamCacheKey, bool | None] = OrderedDict()
        self._clock = -1
        self._serial = 0
        self._versions: dict[PackedStreamCacheKey, int] = {}
        self._deadlines: list[tuple[int, int, PackedStreamCacheKey]] = []
        self._victims: list[tuple[bool, float, int, PackedStreamCacheKey]] = []
        self._resident_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._misses = 0
        self._hit_bytes = 0
        self._evictions = 0
        self._evicted_bytes = 0
        self._admissions = 0
        self._churn_readmissions = 0
        self._churn_readmitted_bytes = 0
        self._churn_history: OrderedDict[PackedStreamCacheKey, None] = OrderedDict()
        self._churn_history_capacity = max(64, int(ghost_capacity))
        self._oversize_rejections = 0
        self._reservation_skips = 0
        self._active_fields: Counter[str] = Counter()
        self._reservations: dict[int, tuple[PackedStreamCacheKey, ...]] = {}
        self._reserved_counts: dict[PackedStreamCacheKey, int] = {}
        self._next_reservation_token = 1
        self._layer_stats: dict[str, dict[str, int]] = {}
        self._lock = threading.RLock()
        self._loading: dict[PackedStreamCacheKey, Future] = {}
        self._joined_rows = 0
        self._generation = 0
        self._feedback = _BackwardWindow() if adaptive_backward else None
        self._device_copies: dict[PackedStreamCacheKey, set[object]] = {}
        self._displaced: OrderedDict[PackedStreamCacheKey, bool] = OrderedDict()
        self._displaced_bytes = self._reloaded_bytes = 0

    @contextmanager
    def device_copies(self, keys: Sequence[PackedStreamCacheKey]):
        """Prefer displacing duplicates only while independent device storage exists."""
        token = object()
        with self._lock:
            owned = tuple(dict.fromkeys(k for k in keys if self._duplicate_candidate(k)))
            for key in owned:
                self._device_copies.setdefault(key, set()).add(token)
        try:
            yield
        finally:
            with self._lock:
                for key in owned:
                    leases = self._device_copies.get(key)
                    if leases is not None:
                        leases.discard(token)
                        if not leases:
                            del self._device_copies[key]

    def _duplicate_candidate(self, key):
        return (
            key in self._entries and key not in self._pinned_keys
            and (self._hot is None or key not in self._hot)
            and key not in self._tail_protected_keys and not self._reserved_counts.get(key)
            and not self._displaced.get(key) and self._next_use_distance(key) == float("inf")
        )

    def _prefer_device_copies(self, candidates, *, speculative=False):
        if not self._device_copies:
            return candidates

        def ranked():
            first = set()
            for key in self._device_copies:
                if speculative and key[1] in self._active_fields:
                    continue
                if self._duplicate_candidate(key):
                    first.add(key)
                    yield key
            for key in candidates:
                if key not in first:
                    yield key

        return ranked()

    def _record_displacement(self, key, size):
        if self._device_copies.pop(key, None) and self._duplicate_candidate(key):
            self._displaced_bytes += size
            self._displaced[key] = False
            self._displaced.move_to_end(key)
            while len(self._displaced) > self._ghost_capacity:
                self._displaced.popitem(last=False)

    @property
    def adaptive_backward(self) -> bool:
        return self._feedback is not None

    def backward_window(self, cap: int, depth: int, fields=(), *, consumer_device=None) -> tuple[int, int]:
        if self._feedback is None:
            return depth, cap
        start = None
        if consumer_device is not None and consumer_device.type == "cuda":
            import torch

            with torch.cuda.device(consumer_device):
                if not torch.cuda.is_current_stream_capturing():
                    start = torch.cuda.Event(enable_timing=True)
                    start.record()
        with self._lock:
            now = time.perf_counter()
            self._feedback.fields.append(set(fields))
            prefixes = {key.partition(":")[0] + ":" for key in fields if ":" in key}
            self._feedback.offers.append((prefixes, now, start))
            self._feedback.awaiting_dispatch = set().union(*(p for p, _, _ in self._feedback.offers))
            return self._feedback.plan(now, cap, depth)

    def first_gemm(self, prefix, device):
        # Skip the cache lock for later segments of the same projection.
        if prefix not in self._feedback.awaiting_dispatch:
            return
        with self._lock:
            feedback = self._feedback
            feedback.awaiting_dispatch.discard(prefix)
            match = None
            for prefixes, now, start in feedback.offers:
                if prefix in prefixes:
                    prefixes.discard(prefix)
                    match = now, start
            if match is None:
                return
            now, start = match
            if start is None:
                feedback.observe_gemm(time.perf_counter() - now)
                return
            if len(feedback.gemm_events) >= 64 or start.device != device:
                feedback.gemm_dropped += 1
                return
            import torch

            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    feedback.gemm_dropped += 1
                    return
                end = torch.cuda.Event(enable_timing=True)
                end.record()
            feedback.gemm_events.append((start, end))

    def begin_gpu_demand(self, identity):
        key, _, device, _ = identity
        if not device.startswith("cuda"):
            return None
        with self._lock:
            feedback = self._feedback
            if not any(key in fields for fields in feedback.fields):
                return None
            for fields in feedback.fields:
                fields.discard(key)
            if len(feedback.samples) >= 64:
                feedback.gpu_dropped += 1
                return None
        import torch

        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None
            demand = torch.cuda.Event(enable_timing=True)
            demand.record()
        return feedback, demand

    def finish_gpu_demand(self, marker, transfer):
        feedback, demand = marker
        with self._lock:
            if self._feedback is not feedback:
                return
            if len(feedback.samples) >= 64:
                feedback.gpu_dropped += 1
                return
            feedback.samples.append((demand, transfer.ready, transfer.tensor.nbytes))

    @contextmanager
    def track_backward_reads(self, sizes: Mapping[PackedStreamCacheKey, int]):
        with self._lock:
            feedback = self._feedback
            feedback.pending = {
                key: size for key, size in sizes.items() if key not in self._entries and key not in self._loading
            }
            feedback.transferred = 0
        started = time.perf_counter()
        try:
            yield
        finally:
            with self._lock:
                feedback.complete(feedback.transferred, time.perf_counter() - started)

    def mark_demand(self, keys) -> None:
        if self._feedback is not None:
            with self._lock:
                for key in keys:
                    self._feedback.demand(key)

    @property
    def enabled(self) -> bool:
        return self._capacity_bytes > 0

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    @property
    def static_pin(self) -> bool:
        return self._static

    def limit_capacity(self, available: int | None) -> None:
        """Shrink the cache before boundary allocation, or restore its ceiling."""
        with self._lock:
            if self._static or self._eviction_policy == "pinned_fraction" or not self._configured_capacity:
                raise ValueError("Joint host budgeting requires a positive LRU, scan_resistant or schedule_opt cache.")
            limit = self._configured_capacity if available is None else min(
                self._configured_capacity, max(0, int(available))
            )
            deficit = self._resident_bytes - limit
            if deficit > 0:
                victims = []
                ranking = self._candidates(True) if self._versions else nullcontext(iter(self._entries))
                if self._hot is not None:
                    ranking = self._candidates(False)
                with ranking as candidates:
                    for key in self._prefer_device_copies(candidates):
                        if self._reserved_counts.get(key):
                            continue
                        victims.append(key)
                        deficit -= self._entries[key][1]
                        if deficit <= 0:
                            break
                if deficit > 0:
                    raise RuntimeError("Reserved packed weights exceed the available joint host budget.")
                self._compact_slabs(victims)
                for key in victims:
                    self._record_displacement(key, self._entries[key][1])
                    _, size = self._entries.pop(key)
                    self._dec_layer_occupancy(key)
                    self._forget(key)
                    self._resident_bytes -= size
                    self._evicted_bytes += size
                    self._evictions += 1
                if max(len(self._victims), len(self._deadlines)) > 2 * len(self._entries) + 64:
                    self._reindex()
            self._capacity_bytes = limit
            if self._hot is not None:
                self._demote_scales(0)

    @contextmanager
    def protect_active_fields(self, fields: Sequence[str]) -> Iterator[None]:
        """Only speculative insertion respects this soft layer reservation."""
        names = tuple(set(fields))
        with self._lock:
            self._active_fields.update(names)
        try:
            yield
        finally:
            with self._lock:
                for name in names:
                    self._active_fields[name] -= 1
                    if not self._active_fields[name]:
                        del self._active_fields[name]

    def contains(self, key: PackedStreamCacheKey) -> bool:
        with self._lock:
            return key in self._entries

    def reserve(
        self, keys: Sequence[PackedStreamCacheKey], *, deduplicated: bool = False
    ) -> int:
        """Reserve cache keys by reference count without pinning extra memory."""

        unique = tuple(keys) if deduplicated else tuple(dict.fromkeys(keys))
        with self._lock:
            token = self._next_reservation_token
            self._next_reservation_token += 1
            self._reservations[token] = unique
            reserved = self._reserved_counts
            for key in unique:
                reserved[key] = reserved.get(key, 0) + 1
            return token

    def _evict_for_vram_exclusivity_locked(self, key: PackedStreamCacheKey) -> bool:
        if self._static or not self._exclusive_vram or key not in self._vram_resident_keys:
            return False
        if self._reserved_counts.get(key, 0) > 0:
            return False
        if self._slabs and key in self._slabs:
            self._compact_slabs((key,))
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        evicted_bytes = int(entry[1])
        self._dec_layer_occupancy(key)
        self._forget(key)
        self._resident_bytes -= evicted_bytes
        if key in self._pinned_keys:
            self._pinned_keys.discard(key)
            self._pinned_bytes = max(0, self._pinned_bytes - evicted_bytes)
        self._exclusive_evictions += 1
        self._exclusive_evicted_bytes += evicted_bytes
        return True

    def release(self, token: int) -> None:
        with self._lock:
            keys = self._reservations.pop(int(token), None)
            if keys is None:
                raise KeyError(f"Unknown packed stream cache reservation token {token!r}.")
            reserved = self._reserved_counts
            for key in keys:
                remaining = reserved[key] - 1
                if remaining:
                    reserved[key] = remaining
                else:
                    del reserved[key]
            if self._exclusive_vram:
                if self._slabs:
                    self._compact_slabs([key for key in keys if key not in reserved
                                         and key in self._vram_resident_keys])
                for key in keys:
                    self._evict_for_vram_exclusivity_locked(key)

    @contextmanager
    def reservation(
        self, keys: Sequence[PackedStreamCacheKey], *, deduplicated: bool = False
    ) -> Iterator[int]:
        token = self.reserve(keys, deduplicated=deduplicated)
        try:
            yield token
        finally:
            self.release(token)

    def set_access_schedule(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        with self._lock:
            if self._layer_schedule:
                raise RuntimeError("Cannot replace an active layer schedule.")
            self._positions.clear()
            for index, key in enumerate(keys):
                self._positions.setdefault(key, []).append(index)
            self._schedule_size = len(keys)
            self._explicit_schedule = True
            self._cursor = -1
            self._pending_misses.clear()
            self._reindex()

    @property
    def uses_layer_schedule(self) -> bool:
        return self._eviction_policy == "schedule_opt" and not self._explicit_schedule

    def set_layer_schedule(self, fields: Mapping[str, tuple[int, frozenset[int]]]) -> None:
        """Rank active slices by backward layer, independently of speculative reads."""
        with self._lock:
            if not self.uses_layer_schedule:
                raise RuntimeError("Layer scheduling requires schedule_opt without an explicit cyclic trace.")
            self._layer_schedule = dict(fields)
            self._cursor = -1
            self._reindex()

    def finish_layer(self, rank: int) -> None:
        with self._lock:
            if not self._layer_schedule:
                return
            self._cursor = self._clock = int(rank)
            self._expire_deadlines()

    def set_exclusive_vram(self, enabled: bool) -> None:
        """Enable or disable exclusive VRAM/RAM cache residency."""
        with self._lock:
            self._exclusive_vram = bool(enabled)
            if self._exclusive_vram and self._vram_resident_keys:
                if self._slabs:
                    self._compact_slabs(
                        [key for key in self._vram_resident_keys if not self._reserved_counts.get(key)]
                    )
                for key in tuple(self._vram_resident_keys):
                    self._evict_for_vram_exclusivity_locked(key)

    def mark_vram_resident(self, keys: Sequence[PackedStreamCacheKey]) -> int:
        """Mark keys as VRAM-resident and evict duplicate host copies when exclusive."""
        evicted = 0
        with self._lock:
            if self._exclusive_vram and self._slabs:
                self._compact_slabs([key for key in keys if not self._reserved_counts.get(key)])
            for key in keys:
                self._vram_resident_keys.add(key)
                if self._evict_for_vram_exclusivity_locked(key):
                    evicted += 1
        return evicted

    def unmark_vram_resident(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        """Clear VRAM residency marks so demoted weights may enter host RAM again."""
        with self._lock:
            for key in keys:
                self._vram_resident_keys.discard(key)

    def is_vram_resident(self, key: PackedStreamCacheKey) -> bool:
        with self._lock:
            return key in self._vram_resident_keys

    def set_tail_protected_keys(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        """Protect backward LIFO tail keys from eviction ahead of non-tail entries."""
        with self._lock:
            self._tail_protected_keys = set(keys)
            self._reindex()

    def finish_tail_keys(self, keys: Sequence[PackedStreamCacheKey]) -> None:
        with self._lock:
            self._tail_protected_keys.difference_update(keys)
            self._reindex()

    def clear_tail_protected_keys(self) -> None:
        with self._lock:
            self._tail_protected_keys.clear()
            self._reindex()

    def _record_ghost(self, key: PackedStreamCacheKey) -> None:
        self._ghost_history[key] = None
        self._ghost_history.move_to_end(key)
        while len(self._ghost_history) > self._ghost_capacity:
            self._ghost_history.popitem(last=False)

    def _next_use_distance(self, key: PackedStreamCacheKey) -> float:
        if self._layer_schedule:
            field = self._layer_schedule.get(key[1])
            if field is not None and field[0] > self._cursor and key[0] == "slice" and len(key[2]) == 1:
                if key[2][0] in field[1]:
                    return field[0] - self._cursor
            return float("inf")
        positions = self._positions.get(key)
        if not positions:
            return float("inf")
        index = bisect_right(positions, self._cursor)
        if index < len(positions):
            return positions[index] - self._cursor
        return self._schedule_size + positions[0] - self._cursor

    def _forget(self, key: PackedStreamCacheKey) -> None:
        if self._hot is not None:
            self._pinned_bytes -= self._hot.pop(key, 0)
        if self._feedback is not None:
            self._feedback.discard(key)
        self._unpinned.pop(key, None)
        self._versions.pop(key, None)
        removed_small = self._s3_small.pop(key, None)
        if removed_small is not None:
            self._s3_small_bytes = max(0, self._s3_small_bytes - removed_small)
        self._s3_main.pop(key, None)
        self._s3_freq.pop(key, None)

    def _index_deadline(self, key: PackedStreamCacheKey) -> None:
        self._serial += 1
        self._versions[key] = self._serial
        deadline = self._clock + self._next_use_distance(key)
        if deadline != float("inf"):
            heapq.heappush(self._deadlines, (int(deadline), self._serial, key))
        heapq.heappush(self._victims, (
            key in self._tail_protected_keys, -deadline, self._serial, key,
        ))

    def _reindex(self) -> None:
        if self._eviction_policy != "schedule_opt":
            return
        self._versions.clear()
        self._victims.clear()
        self._deadlines.clear()
        self._clock = self._cursor
        if not (self._explicit_schedule or self._layer_schedule):
            return
        for key in self._entries:
            self._index_deadline(key)

    def speculative_loader(self, loader):
        def run():
            token = self._prefetching.set(True)
            try:
                return loader()
            finally:
                self._prefetching.reset(token)
        return run

    def consume_prefetch(self, field, indices):
        if field in self._scale_fields:
            with self._lock:
                for index in dict.fromkeys(indices):
                    key = packed_stream_cache_key(field, (index,), access="slice")
                    if key in self._entries:
                        self._touch(key)

    def _demote_scales(self, incoming):
        budget = int(self._capacity_bytes * self._pinned_fraction)
        while self._hot and self._pinned_bytes + incoming > budget:
            oldest, size = self._hot.popitem(last=False)
            self._pinned_bytes -= size
            self._unpinned[oldest] = True
            self._demotions += 1

    def _touch(self, key: PackedStreamCacheKey, *, demand=True) -> None:
        if self._hot is not None:
            # A speculative fill is not a use. Only a second demand earns protection.
            if key in self._hot:
                self._hot.move_to_end(key)
                return
            seen = self._unpinned.get(key, False)
            size = self._entries[key][1]
            if (seen and demand and key[0] == "slice" and key[1] in self._scale_fields
                    and size <= int(self._capacity_bytes * self._pinned_fraction)):
                self._demote_scales(size)
                del self._unpinned[key]
                self._hot[key] = size
                self._pinned_bytes += size
                self._promotions += 1
            else:
                self._unpinned[key] = seen or demand
                self._unpinned.move_to_end(key)
            return
        if self._eviction_policy == "pinned_fraction":
            if key not in self._pinned_keys:
                self._unpinned[key] = None
                self._unpinned.move_to_end(key)
        elif self._eviction_policy == "schedule_opt" and (self._explicit_schedule or self._layer_schedule):
            self._index_deadline(key)
            if max(len(self._victims), len(self._deadlines)) > 2 * len(self._entries) + 64:
                self._reindex()

    def _advance(self, key: PackedStreamCacheKey) -> None:
        if key not in self._positions:
            return
        self._clock += int(self._next_use_distance(key))
        self._cursor = self._clock % self._schedule_size
        self._expire_deadlines()

    def _expire_deadlines(self) -> None:
        # Absolute deadlines stay ordered across wraps. Refresh only crossed
        # positions, including skipped accesses and repeated schedule entries.
        while self._deadlines and self._deadlines[0][0] <= self._clock:
            _, version, expired = heapq.heappop(self._deadlines)
            if self._versions.get(expired) == version:
                self._index_deadline(expired)
        if len(self._victims) > 2 * len(self._entries) + 64:
            self._reindex()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def pending_or_cached(self, key: PackedStreamCacheKey) -> bool:
        with self._lock:
            return key in self._loading or key in self._entries

    def _compact_slabs(self, victims):
        """Detach only surviving rows before removing any part of a shared allocation."""
        if self._static or not self._slabs:
            return
        removed = set(victims)
        groups = {id(group): group for key in removed if (group := self._slabs.get(key)) is not None}
        # A failed allocation must not leave the original parent charged as a single row.
        survivors = {}
        for group in groups.values():
            for key in group:
                if key not in removed:
                    (row,), size = self._entries[key]
                    survivors[key] = ((row.clone(),), size)
        for group in groups.values():
            for key in group:
                del self._slabs[key]
            self._run_views.pop(group[0], None)
        for key, entry in survivors.items():
            self._entries[key] = entry
            self._compacted_bytes += entry[1]

    def _evict_for_run_locked(
        self, incoming_keys: Sequence[PackedStreamCacheKey], total: int, *, speculative: bool
    ) -> bool:
        """Evict enough entries in one batch so a shared slab fits without per-row cloning."""
        needed = self._resident_bytes + total - self._capacity_bytes
        if needed <= 0:
            return True
        if self._scan_resistant:
            return False
        policy = self._eviction_policy
        is_schedule_opt = policy == "schedule_opt" and (self._explicit_schedule or self._layer_schedule)
        if policy == "pinned_fraction":
            return False

        victims: list[PackedStreamCacheKey] = []
        victim_set: set[PackedStreamCacheKey] = set()
        freed = 0
        reserved = self._reserved_counts
        entries = self._entries
        active_fields = self._active_fields if speculative else None
        tail_protected = self._tail_protected_keys

        if policy == "hot_scales" or is_schedule_opt:
            max_new_dist = max((self._next_use_distance(k) for k in incoming_keys), default=0.0) if is_schedule_opt else 0.0
            with self._candidates(is_schedule_opt, speculative=speculative) as candidates:
                it = iter(self._prefer_device_copies(candidates, speculative=speculative))
                for candidate in it:
                    if candidate in victim_set:
                        continue
                    if active_fields and candidate[1] in active_fields:
                        return False
                    if reserved.get(candidate, 0) > 0:
                        continue
                    if is_schedule_opt and max_new_dist >= self._next_use_distance(candidate) < float("inf"):
                        return False
                    victims.append(candidate)
                    victim_set.add(candidate)
                    freed += int(entries[candidate][1])
                    if freed >= needed:
                        break
            if freed < needed:
                return False
        else:
            def scan(candidates: Iterator[PackedStreamCacheKey], *, skip_tail: bool) -> bool:
                nonlocal freed
                it = iter(candidates)
                for candidate in it:
                    if candidate in victim_set:
                        continue
                    if active_fields and candidate[1] in active_fields:
                        return False
                    if reserved.get(candidate, 0) > 0:
                        continue
                    if skip_tail and candidate in tail_protected:
                        continue
                    victims.append(candidate)
                    victim_set.add(candidate)
                    freed += int(entries[candidate][1])
                    if freed >= needed:
                        return True
                return True

            ok = scan(self._prefer_device_copies(entries, speculative=speculative), skip_tail=True)
            if not ok:
                return False
            if freed < needed and tail_protected and not (speculative and active_fields):
                ok = scan(iter(entries), skip_tail=False)
                if not ok:
                    return False
            if freed < needed:
                if speculative and active_fields:
                    self._reservation_skips += 1
                return False

        if self._slabs and victims:
            self._compact_slabs(victims)
        use_forget = policy in {"hot_scales", "s3_fifo"} or is_schedule_opt
        feedback = self._feedback
        for victim in victims:
            evicted_bytes = int(entries[victim][1])
            self._record_displacement(victim, evicted_bytes)
            entries.pop(victim)
            self._dec_layer_occupancy(victim)
            if use_forget:
                self._forget(victim)
            elif feedback is not None:
                feedback.discard(victim)
            self._resident_bytes -= evicted_bytes
            self._evictions += 1
            self._evicted_bytes += evicted_bytes
        return True

    def can_admit(self, nbytes: int, key: PackedStreamCacheKey | None = None) -> bool:
        """Check static admission under the caller's cache lock before copying a row."""
        return not self._static or (
            self._resident_bytes + nbytes <= self._capacity_bytes
            and (key is None or (
                key not in self._entries
                and not (self._exclusive_vram and key in self._vram_resident_keys)
                and (self._pin_prefixes is None or key[1].partition(":")[0] in self._pin_prefixes)
            ))
        )

    def admit_run(self, keys, rows, *, speculative, generation, fallback: bool = True):
        """Charge exact, complete contiguous runs by row while keeping one CPU allocation."""
        if self._slabs is None or not keys or len(keys) != len(rows) or len(set(keys)) != len(keys):
            raise ValueError("Shared packed reads require one distinct cache key per row.")
        values = rows.unbind(0)
        size = _tensor_nbytes(values[0])
        total = len(keys) * size
        with self._lock:
            if self._generation != generation and not (self._static and generation is None):
                return values if fallback else None
            if self._static and (
                not self.can_admit(total) or not all(self.can_admit(0, key) for key in keys)
            ):
                # A merged read may still admit individual requested rows.
                if not fallback:
                    return None
                self._static_skips += 1
                return values
            can_share = (
                self.enabled
                and (self._static or len(keys) > 1)
                and (self._static or not self._layer_slot_quotas)
                and self._eviction_policy != "s3_fifo"
                and total <= self._capacity_bytes
                and rows.is_contiguous()
                and rows.untyped_storage().nbytes() == total
                and all(
                    key not in self._entries
                    and not (self._exclusive_vram and key in self._vram_resident_keys)
                    for key in keys
                )
            )
            shared = can_share and (
                self._resident_bytes + total <= self._capacity_bytes
                or self._evict_for_run_locked(keys, total, speculative=speculative)
            )
            if shared:
                if (
                    self._eviction_policy == "lru"
                    and self._hot is None
                    and not self._scan_resistant
                    and not self._displaced
                    and self._feedback is None
                ):
                    entries = self._entries
                    slabs = self._slabs
                    for key, row in zip(keys, values, strict=True):
                        slabs[key] = keys
                        entries[key] = ((row,), size)
                    self._resident_bytes += total
                    if self._resident_bytes > self._peak_bytes:
                        self._peak_bytes = self._resident_bytes
                else:
                    for key, row in zip(keys, values, strict=True):
                        self._slabs[key] = keys
                        self._put(key, (row,), size, speculative=speculative, generation=generation)
                first = keys[0]
                if first[0] == "slice" and len(first[2]) == 1 and all(
                    key == ("slice", first[1], (first[2][0] + i,)) for i, key in enumerate(keys)
                ):
                    self._run_views[first] = rows
                self._shared_bytes += total
            elif not fallback:
                return None
            else:
                if len(keys) > 1:
                    values = tuple(row.clone() for row in values)
                for key, row in zip(keys, values, strict=True):
                    self.put(key, (row,), speculative=speculative, generation=generation)
        return values

    def admit_speculative_run(
        self,
        keys: Sequence[PackedStreamCacheKey],
        rows: Any,
        *,
        requested_offsets: Sequence[int],
        generation: int | None = None,
    ) -> bool:
        """Admit a speculative contiguous or merged-overread run under the cache lock."""
        if not self.enabled or not keys or not requested_offsets:
            return False
        if self._slabs is None or len(keys) != len(rows) or len(set(keys)) != len(keys):
            raise ValueError("Shared packed reads require one distinct cache key per row.")
        has_gaps = len(requested_offsets) < len(keys)
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            can_admit_whole = (
                (not has_gaps or (not self._explicit_schedule and not self._scan_resistant))
                and all(
                    key not in self._entries
                    and key not in self._loading
                    and not (self._exclusive_vram and key in self._vram_resident_keys)
                    for key in keys
                )
            )
            if can_admit_whole:
                admitted = self.admit_run(
                    tuple(keys), rows, speculative=True, generation=generation, fallback=False
                )
                if admitted is not None:
                    return True
            any_put = False
            single = len(rows) == 1
            for offset in requested_offsets:
                cache_key = keys[offset]
                if cache_key in self._entries or cache_key in self._loading:
                    continue
                if self._static and not self.can_admit(_tensor_nbytes(rows[offset]), cache_key):
                    self._static_skips += 1
                    continue
                row = rows[offset] if single else rows[offset].clone()
                if self.put(cache_key, (row,), speculative=True, generation=generation):
                    any_put = True
            return any_put

    def cached_slice_runs(
        self, tensor_key: str, runs: Sequence[tuple[int, int]]
    ) -> tuple[Any, ...] | None:
        """Resolve sorted (start, count) spans atomically, retaining logical row hit counts."""
        with self._lock:
            if (
                not self._slabs or not self._run_views or not (self._static or self._eviction_policy == "lru")
                or self._hot is not None or self._feedback is not None or self._scan_resistant
                or self._displaced or self._loading
            ):
                return None
            views = []
            count = hit_bytes = 0
            for start, remaining in runs:
                while remaining > 0:
                    group = self._slabs.get(("slice", tensor_key, (start,)))
                    if not group or (rows := self._run_views.get(group[0])) is None:
                        return None
                    offset = start - group[0][2][0]
                    length = min(remaining, len(group) - offset)
                    view = rows.narrow(0, offset, length)
                    views.append(view)
                    count += length
                    hit_bytes += view.nbytes
                    start += length
                    remaining -= length
            if not self._static:
                for start, length in runs:
                    for idx in range(start, start + length):
                        self._entries.move_to_end(("slice", tensor_key, (idx,)))
            self._record_slice_hits(tensor_key, count, hit_bytes)
            return tuple(views)

    def _record_slice_hits(self, key_str, count, hit_bytes):
        self._hits += count
        self._hit_bytes += hit_bytes
        stats = self._layer_stats.setdefault(
            key_str, {"hits": 0, "misses": 0, "hit_bytes": 0, "miss_bytes": 0}
        )
        stats["hits"] += count
        stats["hit_bytes"] += hit_bytes

    def load_slice_rows(
        self,
        tensor_key: str,
        indices: Sequence[int],
        row_bytes: int,
        read: Callable[[tuple[int, ...]], Iterator[tuple[int, Any]]],
        *,
        mark_demand: bool = False,
    ) -> tuple[Any, ...]:
        """Batch-load single-row slices for one tensor key with a lock-amortized warm fast path."""
        key_str = str(tensor_key)
        if not indices:
            return ()
        with self._lock:
            if (
                self.enabled
                and (self._static or self._eviction_policy == "lru")
                and self._hot is None
                and self._feedback is None
                and not self._scan_resistant
                and not self._displaced
                and not self._loading
            ):
                entries = self._entries
                entries_get = entries.get
                move_to_end = entries.move_to_end
                out: list[Any] = []
                hit_bytes = 0
                all_hit = True
                for idx in indices:
                    entry = entries_get(("slice", key_str, (idx,)))
                    if entry is None:
                        all_hit = False
                        break
                    out.append(entry[0][0])
                    hit_bytes += int(entry[1])
                if all_hit:
                    if not self._static:
                        for idx in indices:
                            move_to_end(("slice", key_str, (idx,)))
                    self._record_slice_hits(key_str, len(indices), hit_bytes)
                    return tuple(out)
        cache_keys = {idx: ("slice", key_str, (idx,)) for idx in indices}
        with self.reservation(tuple(cache_keys.values()), deduplicated=True):
            if mark_demand and self._feedback is not None:
                self.mark_demand(cache_keys.values())
            tensors = self.load_rows(cache_keys, row_bytes, read)
            return tuple(tensors[idx] for idx in indices)

    def load_rows(
        self, keys: Mapping[int, PackedStreamCacheKey], row_bytes: int,
        read: Callable[[tuple[int, ...]], Iterator[tuple[int, Any]]],
    ) -> dict[int, Any]:
        """Claim all misses atomically. Complete owned reads before waiting on any peer."""
        speculative = self._hot is not None and self._prefetching.get()
        ready = {}
        joined = {}
        owned = []
        with self._lock:
            generation = self._generation
            fast_lookup = (
                self.enabled
                and (self._static or self._eviction_policy == "lru")
                and self._hot is None
                and self._feedback is None
                and not self._scan_resistant
                and not self._displaced
            )
            if fast_lookup:
                entries = self._entries
                entries_get = entries.get
                move_to_end = entries.move_to_end
                loading = self._loading
                has_loading = bool(loading)
                miss_step = max(0, int(row_bytes))
                stats_by_field = self._layer_stats
                last_field = None
                stats = None
                total_hits = 0
                total_hit_bytes = 0
                total_misses = 0
                for index, key in keys.items():
                    field = str(key[1])
                    if field != last_field:
                        last_field = field
                        stats = stats_by_field.setdefault(
                            field, {"hits": 0, "misses": 0, "hit_bytes": 0, "miss_bytes": 0}
                        )
                    peer = loading.get(key) if has_loading else None
                    entry = entries_get(key)
                    if entry is not None:
                        if not self._static:
                            move_to_end(key)
                        tensors_val, nbytes = entry
                        ready[index] = tensors_val[0]
                        nbytes_int = int(nbytes)
                        total_hits += 1
                        total_hit_bytes += nbytes_int
                        stats["hits"] += 1
                        stats["hit_bytes"] += nbytes_int
                    else:
                        total_misses += 1
                        stats["misses"] += 1
                        stats["miss_bytes"] += miss_step
                        if peer is not None:
                            joined[index] = peer
                        else:
                            owned.append(index)
                self._hits += total_hits
                self._hit_bytes += total_hit_bytes
                self._misses += total_misses
            else:
                for index, key in keys.items():
                    peer = self._loading.get(key)
                    if self._feedback is not None:
                        self._feedback.demand(key)
                    hit = self.get(key, miss_bytes=row_bytes, shared=peer is not None)
                    if hit is not None:
                        ready[index] = hit[0]
                    elif peer is not None:
                        joined[index] = peer
                    else:
                        owned.append(index)
            self._joined_rows += len(joined)
            if owned:
                flight = Future()
                for index in owned:
                    self._loading[keys[index]] = flight

        if owned:
            try:
                if self.share_runs:
                    runs = deque(read(tuple(owned)))
                    fetched = {}
                    owned_set = set(owned)
                    covered = [
                        start + i
                        for start, rows in runs
                        for i in range(len(rows))
                        if start + i in owned_set
                    ]
                    if covered != owned:
                        raise OSError("Incomplete packed expert row read.")
                else:
                    fetched = dict(read(tuple(owned)))
                    if fetched.keys() != set(owned):
                        raise OSError("Incomplete packed expert row read.")
                with self._lock:
                    if generation != self._generation:
                        raise RuntimeError("Packed cache invalidated during row read.")
                    if self.share_runs:
                        tensor_key = str(keys[owned[0]][1])
                        while runs:
                            start, rows = runs.popleft()
                            count = len(rows)
                            indices = range(start, start + count)
                            if all(index in owned_set for index in indices):
                                group = tuple(keys[index] for index in indices)
                                values = self.admit_run(
                                    group, rows, speculative=speculative, generation=generation
                                )
                                fetched.update(zip(indices, values, strict=True))
                            else:
                                full_group = tuple(
                                    keys[index] if index in owned_set else ("slice", tensor_key, (index,))
                                    for index in indices
                                )
                                can_admit_whole = (
                                    not self._explicit_schedule
                                    and not self._scan_resistant
                                    and count * row_bytes <= self._capacity_bytes
                                    and all(
                                        k not in self._entries
                                        and k not in self._loading
                                        and not (self._exclusive_vram and k in self._vram_resident_keys)
                                        for index, k in zip(indices, full_group, strict=True)
                                        if index not in owned_set
                                    )
                                )
                                values = (
                                    self.admit_run(
                                        full_group, rows, speculative=speculative, generation=generation, fallback=False
                                    )
                                    if can_admit_whole
                                    else None
                                )
                                if values is not None:
                                    for offset, index in enumerate(indices):
                                        if index in owned_set:
                                            fetched[index] = values[offset]
                                else:
                                    for offset, index in enumerate(indices):
                                        if index in owned_set:
                                            if self._static and not self.can_admit(row_bytes, keys[index]):
                                                self._static_skips += 1
                                                fetched[index] = rows[offset]
                                                continue
                                            row = rows[offset].clone()
                                            self.put(
                                                keys[index], (row,), speculative=speculative, generation=generation
                                            )
                                            fetched[index] = row
                    else:
                        for index, tensor in fetched.items():
                            self.put_read_row(keys[index], tensor, speculative=speculative)
                    flight.set_result(fetched)
                ready.update(fetched)
            except BaseException as exc:
                with self._lock:
                    if not flight.done():
                        flight.set_exception(exc)
                    if generation == self._generation and self._explicit_schedule:
                        for index in owned:
                            self._pending_misses.pop(keys[index], None)
                raise
            finally:
                with self._lock:
                    for index in owned:
                        if self._loading.get(keys[index]) is flight:
                            del self._loading[keys[index]]
        for index, peer in joined.items():
            ready[index] = peer.result()[index]
        with self._lock:
            if generation != self._generation:
                raise RuntimeError("Packed cache invalidated during row read.")
        return ready

    def get(
        self, key: PackedStreamCacheKey, *, miss_bytes: int = 0, shared: bool = False
    ) -> PackedStreamCacheValue | None:
        if not self.enabled:
            return None
        with self._lock:
            tensor_key = str(key[1])
            stats = self._layer_stats.setdefault(
                tensor_key, {"hits": 0, "misses": 0, "hit_bytes": 0, "miss_bytes": 0}
            )
            entry = self._entries.get(key)
            if self._eviction_policy == "schedule_opt" and self._explicit_schedule:
                self._advance(key)
                if entry is None and not shared:
                    self._pending_misses[key] += 1
            if entry is None:
                self._misses += 1
                stats["misses"] += 1
                stats["miss_bytes"] += max(0, int(miss_bytes))
                return None
            if not self._static:
                self._entries.move_to_end(key)
            if self._eviction_policy == "s3_fifo":
                self._s3_freq[key] = min(3, self._s3_freq.get(key, 0) + 1)
            if self._hot is None or not self._prefetching.get():
                self._touch(key)
            tensors, nbytes = entry
            self._hits += 1
            self._hit_bytes += int(nbytes)
            stats["hits"] += 1
            stats["hit_bytes"] += int(nbytes)
            return tensors

    def put_read_row(self, key, row, *, speculative, generation=None) -> bool:
        """Detach a non-shared read only if the cache will retain it."""
        if self.defer_row_copy:
            with self._lock:
                if generation is not None and generation != self._generation:
                    return False
                size = _tensor_nbytes(row)
                if not self.can_admit(size, key):
                    self._static_skips += 1
                    return False
                if row.untyped_storage().nbytes() != size:
                    row = row.clone()
                return self.put(key, (row,), speculative=speculative, generation=generation)
        return self.put(key, (row,), speculative=speculative, generation=generation)

    def put(
        self,
        key: PackedStreamCacheKey,
        tensors: Sequence[Any],
        *,
        speculative: bool = False,
        generation: int | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        value = tuple(tensors)
        nbytes = _tensors_retained_bytes(value)
        return self._put(key, value, nbytes, speculative=speculative, generation=generation)

    def _put(self, key, value, nbytes, *, speculative, generation):
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            if self._displaced and self._displaced.get(key) is False:
                # Count the first return even if admission fails. Keep the row out
                # of the preferred victim set until its bounded history expires.
                self._reloaded_bytes += nbytes
                self._displaced[key] = True
            if speculative and self._feedback is not None:
                self._feedback.transferred += nbytes
            if self._static:
                if not self.can_admit(nbytes, key):
                    self._static_skips += 1
                    return False
                self._entries[key] = (value, nbytes)
                self._track_admission(key, speculative, nbytes)
                self._resident_bytes += nbytes
                self._pinned_bytes = self._resident_bytes
                self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
                return True
            if speculative and key in self._entries:
                return False
            if not speculative and self._eviction_policy == "schedule_opt" and self._explicit_schedule:
                pending = self._pending_misses.get(key, 0)
                if pending > 0:
                    if pending == 1:
                        del self._pending_misses[key]
                    else:
                        self._pending_misses[key] = pending - 1
                elif nbytes <= self._capacity_bytes:
                    self._advance(key)
            if nbytes > self._capacity_bytes:
                self._oversize_rejections += 1
                return False
            if self._exclusive_vram and key in self._vram_resident_keys:
                self._exclusive_skips += 1
                return False
            if (
                self._scan_resistant
                and key not in self._entries
                and key not in self._tail_protected_keys
                and self._resident_bytes + nbytes > self._capacity_bytes
            ):
                if speculative:
                    self._scan_rejections += 1
                    return False
                if key not in self._ghost_history:
                    self._record_ghost(key)
                    self._scan_rejections += 1
                    return False
                del self._ghost_history[key]
            if self._eviction_policy == "s3_fifo":
                return self._put_s3_fifo_complete(key, value, nbytes, speculative=speculative)
            if self._eviction_policy in {"pinned_fraction", "hot_scales"} or (
                self._eviction_policy == "schedule_opt" and (self._explicit_schedule or self._layer_schedule)
            ):
                admitted = self._put_with_policy(key, value, nbytes, speculative=speculative)
                if admitted:
                    self._track_admission(key, speculative, nbytes)
                return admitted
            if speculative and self._active_fields and self._resident_bytes + nbytes > self._capacity_bytes:
                # Stop at an active victim instead of scanning the whole layer on every offer.
                needed = self._resident_bytes + nbytes - self._capacity_bytes
                for candidate, (_, size) in self._entries.items():
                    if candidate[1] in self._active_fields:
                        break
                    if self._reserved_counts.get(candidate) or candidate in self._tail_protected_keys:
                        continue
                    needed -= size
                    if needed <= 0:
                        break
                if needed > 0:
                    self._reservation_skips += 1
                    return False
            if self._slabs and key in self._entries and key in self._slabs:
                self._compact_slabs((key,))
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._resident_bytes -= int(previous[1])
                self._dec_layer_occupancy(key)
            incoming_layer = self._infer_layer_id(key) if self._layer_slot_quotas else None
            incoming_cap = (
                self._layer_slot_quotas[incoming_layer][1]
                if incoming_layer is not None and incoming_layer in self._layer_slot_quotas
                else None
            )
            if previous is None and incoming_cap == 0:
                self._reservation_skips += 1
                return False
            if self._layer_slot_quotas and not self._preflight_quota_admission_locked(
                key,
                is_replacement=previous is not None,
                incoming_layer=incoming_layer,
                incoming_cap=incoming_cap,
                speculative=speculative,
                needed_bytes=max(0, self._resident_bytes + nbytes - self._capacity_bytes),
            ):
                if previous is not None:
                    self._entries[key] = previous
                    self._resident_bytes += int(previous[1])
                    self._inc_layer_occupancy(key)
                self._reservation_skips += 1
                return False
            incoming_credit_available = previous is None
            lru_evicted_backup: list[tuple[PackedStreamCacheKey, tuple[PackedStreamCacheValue, int]]] = []
            # Enforce incoming layer soft_cap before touching unrelated layers for byte eviction.
            if incoming_cap is not None and incoming_layer is not None:
                while self._layer_occupancy.get(incoming_layer, 0) >= incoming_cap:
                    cap_victim = self._pick_quota_aware_victim(
                        (
                            c
                            for c in self._prefer_device_copies(self._entries, speculative=speculative)
                            if self._infer_layer_id(c) == incoming_layer
                        ),
                        incoming_layer=incoming_layer,
                        speculative=speculative,
                        allow_incoming_credit=incoming_credit_available,
                    )
                    if cap_victim is None:
                        for bkey, bentry in reversed(lru_evicted_backup):
                            self._entries[bkey] = bentry
                            self._resident_bytes += int(bentry[1])
                            self._inc_layer_occupancy(bkey)
                        if previous is not None:
                            self._entries[key] = previous
                            self._resident_bytes += int(previous[1])
                            self._inc_layer_occupancy(key)
                        self._reservation_skips += 1
                        return False
                    if incoming_credit_available and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]:
                        incoming_credit_available = False
                    if self._slabs and cap_victim in self._slabs:
                        self._compact_slabs((cap_victim,))
                    entry_backup = self._entries[cap_victim]
                    if self._layer_slot_quotas:
                        lru_evicted_backup.append((cap_victim, entry_backup))
                    self._record_displacement(cap_victim, entry_backup[1])
                    evicted_bytes = int(self._entries.pop(cap_victim)[1])
                    self._dec_layer_occupancy(cap_victim)
                    if self._feedback is not None:
                        self._feedback.discard(cap_victim)
                    self._resident_bytes -= evicted_bytes
                    self._evictions += 1
                    self._evicted_bytes += evicted_bytes
                    self._record_churn_eviction(cap_victim)
                    if self._scan_resistant:
                        self._record_ghost(cap_victim)
            while self._resident_bytes + nbytes > self._capacity_bytes:
                if self._layer_slot_quotas:
                    victim = self._pick_quota_aware_victim(
                        self._prefer_device_copies(self._entries, speculative=speculative),
                        incoming_layer=incoming_layer,
                        speculative=speculative,
                        allow_incoming_credit=incoming_credit_available,
                    )
                    if (
                        victim is not None
                        and incoming_credit_available
                        and incoming_layer is not None
                        and incoming_layer in self._layer_slot_quotas
                        and self._infer_layer_id(victim) == incoming_layer
                        and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                    ):
                        incoming_credit_available = False
                elif self.victim_selector is not None:
                    victim = self.victim_selector(
                        self._prefer_device_copies(self._entries, speculative=speculative),
                        self._reserved_counts, self._tail_protected_keys,
                    )
                    if victim is None and self._tail_protected_keys:
                        victim = self.victim_selector(self._entries, self._reserved_counts, ())
                else:
                    victim = next(
                        (
                            candidate
                            for candidate in self._prefer_device_copies(self._entries, speculative=speculative)
                            if self._reserved_counts.get(candidate, 0) == 0
                            and candidate not in self._tail_protected_keys
                        ),
                        None,
                    )
                    if victim is None:
                        victim = next(
                            (
                                candidate
                                for candidate in self._entries
                                if self._reserved_counts.get(candidate, 0) == 0
                            ),
                            None,
                        )
                if victim is None:
                    for bkey, bentry in reversed(lru_evicted_backup):
                        self._entries[bkey] = bentry
                        self._resident_bytes += int(bentry[1])
                        self._inc_layer_occupancy(bkey)
                    if previous is not None:
                        self._entries[key] = previous
                        self._resident_bytes += int(previous[1])
                        self._inc_layer_occupancy(key)
                    self._reservation_skips += 1
                    return False
                if self._slabs and victim in self._slabs:
                    self._compact_slabs((victim,))
                entry_backup = self._entries[victim]
                if self._layer_slot_quotas:
                    lru_evicted_backup.append((victim, entry_backup))
                self._record_displacement(victim, entry_backup[1])
                evicted_bytes = int(self._entries.pop(victim)[1])
                self._dec_layer_occupancy(victim)
                if self._feedback is not None:
                    self._feedback.discard(victim)
                self._resident_bytes -= evicted_bytes
                self._evictions += 1
                self._evicted_bytes += evicted_bytes
                self._record_churn_eviction(victim)
                if self._scan_resistant:
                    self._record_ghost(victim)
            self._entries[key] = (value, nbytes)
            self._inc_layer_occupancy(key)
            self._track_admission(key, speculative, nbytes)
            self._resident_bytes += nbytes
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return True

    def _record_churn_eviction(self, key: PackedStreamCacheKey) -> None:
        if key in self._churn_history:
            self._churn_history.move_to_end(key)
        else:
            self._churn_history[key] = None
            while len(self._churn_history) > self._churn_history_capacity:
                self._churn_history.popitem(last=False)

    def _track_admission(self, key, speculative, nbytes: int = 0):
        self._admissions += 1
        if key in self._churn_history:
            del self._churn_history[key]
            self._churn_readmissions += 1
            self._churn_readmitted_bytes += int(nbytes)
        if self._feedback is not None and speculative:
            size = self._feedback.pending.pop(key, 0)
            if size:
                self._feedback.ready[key] = size

    def _put_with_policy(
        self, key: PackedStreamCacheKey, value: PackedStreamCacheValue, nbytes: int, *, speculative: bool
    ) -> bool:
        previous = self._entries.get(key)
        previous_bytes = previous[1] if previous is not None else 0
        budget = int(self._capacity_bytes * self._pinned_fraction)
        pinned = key in self._pinned_keys
        if pinned and self._pinned_bytes - previous_bytes + nbytes > budget:
            self._pinned_skips += 1
            return False
        needed = self._resident_bytes - previous_bytes + nbytes - self._capacity_bytes
        victims: list[PackedStreamCacheKey] = []
        if needed > 0:
            optimize = self._eviction_policy == "schedule_opt"
            new_distance = self._next_use_distance(key) if optimize else 0
            with self._candidates(optimize, speculative=speculative) as candidates:
                for victim in self._prefer_device_copies(candidates, speculative=speculative):
                    if speculative and victim[1] in self._active_fields:
                        self._reservation_skips += 1
                        return False
                    if victim == key or self._reserved_counts.get(victim):
                        continue
                    if optimize and new_distance >= self._next_use_distance(victim) < float("inf"):
                        self._opt_skips += 1
                        return False
                    victims.append(victim)
                    needed -= self._entries[victim][1]
                    if needed <= 0:
                        break
            if needed > 0:
                if optimize:
                    self._reservation_skips += 1
                else:
                    self._pinned_skips += 1
                return False
        if self._slabs and (victims or previous is not None):
            self._compact_slabs([*victims, key] if previous is not None else victims)
        for victim in victims:
            self._record_displacement(victim, self._entries[victim][1])
            evicted_bytes = self._entries.pop(victim)[1]
            self._dec_layer_occupancy(victim)
            self._forget(victim)
            self._resident_bytes -= evicted_bytes
            self._evictions += 1
            self._evicted_bytes += evicted_bytes
            self._record_churn_eviction(victim)
            if self._scan_resistant:
                self._record_ghost(victim)
        if self._hot is not None and key in self._hot:
            self._pinned_bytes -= self._hot.pop(key)
            self._unpinned[key] = True
        if pinned:
            self._pinned_bytes += nbytes - previous_bytes
        elif (
            previous is None and self._eviction_policy == "pinned_fraction"
            and self._pinned_bytes + nbytes <= budget
        ):
            self._pinned_keys.add(key)
            self._pinned_bytes += nbytes
        if previous is None:
            self._inc_layer_occupancy(key)
        self._entries[key] = (value, nbytes)
        self._entries.move_to_end(key)
        self._touch(key, demand=not speculative)
        self._resident_bytes += nbytes - previous_bytes
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return True

    @contextmanager
    def _candidates(self, optimize: bool, *, speculative=False) -> Iterator[Iterator[PackedStreamCacheKey]]:
        if not optimize:
            if self._hot is not None:
                protected = () if speculative else self._hot
                if not self._tail_protected_keys:
                    yield chain(self._unpinned, protected)
                else:
                    yield (key for tail in (False, True) for key in chain(self._unpinned, protected)
                           if (key in self._tail_protected_keys) == tail)
                return
            if not self._tail_protected_keys:
                yield iter(self._unpinned)
            else:
                yield (key for tail in (False, True) for key in self._unpinned
                       if (key in self._tail_protected_keys) == tail)
            return
        held = []

        def ordered() -> Iterator[PackedStreamCacheKey]:
            while self._victims:
                entry = heapq.heappop(self._victims)
                _, _, version, key = entry
                if self._versions.get(key) == version:
                    held.append(entry)
                    yield key

        try:
            yield ordered()
        finally:
            # A rejected multi-entry admission must leave every victim eligible.
            for entry in held:
                heapq.heappush(self._victims, entry)

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            if self._feedback is not None:
                self._feedback = _BackwardWindow()
                if hasattr(self, "_telemetry_start"):
                    self._telemetry_start.update(self._feedback.snapshot())
            for flight in set(self._loading.values()):
                if not flight.done():
                    flight.set_exception(RuntimeError("Packed cache invalidated during row read."))
            self._loading.clear()
            self._entries.clear()
            self._s3_small.clear()
            self._s3_small_bytes = 0
            self._s3_main.clear()
            self._s3_ghost.clear()
            self._s3_freq.clear()
            self._layer_occupancy.clear()
            if self._slabs:
                self._slabs.clear()
            self._run_views.clear()
            self._unpinned.clear()
            if self._hot is not None:
                self._hot.clear()
            self._resident_bytes = 0
            self._pinned_keys.clear()
            self._pinned_bytes = 0
            self._ghost_history.clear()
            self._vram_resident_keys.clear()
            self._device_copies.clear()
            self._displaced.clear()
            self._tail_protected_keys.clear()
            self._cursor = -1
            self._layer_schedule.clear()
            self._reindex()
            self._pending_misses.clear()
            if not self._explicit_schedule:
                self._positions.clear()
                self._schedule_size = 0

    def layer_snapshot(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            return {
                tensor_key: {
                    **stats,
                    "miss_rate": (
                        float(stats["misses"]) / float(stats["hits"] + stats["misses"])
                        if stats["hits"] + stats["misses"]
                        else 0.0
                    ),
                }
                for tensor_key, stats in sorted(self._layer_stats.items())
            }

    def _worst_layer(self) -> tuple[str, float, int]:
        worst_key = ""
        worst_rate = 0.0
        worst_bytes = 0
        for tensor_key, stats in sorted(self._layer_stats.items()):
            accesses = stats["hits"] + stats["misses"]
            rate = float(stats["misses"]) / float(accesses) if accesses else 0.0
            miss_bytes = int(stats["miss_bytes"])
            if (
                rate > worst_rate
                or (rate == worst_rate and miss_bytes > worst_bytes)
                or (rate == worst_rate and miss_bytes == worst_bytes and not worst_key and tensor_key)
            ):
                worst_key = tensor_key
                worst_rate = rate
                worst_bytes = miss_bytes
        return worst_key, worst_rate, worst_bytes

    def reset_telemetry(self) -> None:
        with self._lock:
            self._layer_stats.clear()
            # Preserve the adaptive policy's history and outstanding samples.
            self._telemetry_start = self._raw_snapshot()

    def snapshot(self) -> dict[str, int | float | str]:
        with self._lock:
            stats = snapshot_delta(getattr(self, "_telemetry_start", {}), self._raw_snapshot())
            admissions = stats["cache_admissions"]
            stats["cache_churn_rate"] = stats["cache_churn_readmissions"] / admissions if admissions else 0.0
            return stats

    def _raw_snapshot(self) -> dict[str, int | float | str]:
        with self._lock:
            worst_key, worst_rate, worst_bytes = self._worst_layer()
            stats: dict[str, int | float | str] = {
                "cache_capacity_bytes": int(self._capacity_bytes),
                "cache_resident_bytes": int(self._resident_bytes),
                "cache_peak_bytes": int(self._peak_bytes),
                "cache_entries": len(self._entries),
                **({
                    # Admissions are cumulative. Only the slab inventory tracks live rows.
                    "cache_shared_run_bytes": self._shared_bytes,
                    "cache_compacted_bytes": self._compacted_bytes,
                    "cache_shared_rows": len(self._slabs),
                } if self.share_runs else {}),
                "cache_static_skips": self._static_skips,
                "cache_hits": int(self._hits),
                "cache_misses": int(self._misses),
                "cache_hit_bytes": int(self._hit_bytes),
                "cache_evictions": int(self._evictions),
                "cache_evicted_bytes": int(self._evicted_bytes),
                "cache_admissions": int(self._admissions),
                "cache_churn_readmissions": int(self._churn_readmissions),
                "cache_churn_readmitted_bytes": int(self._churn_readmitted_bytes),
                "cache_oversize_rejections": int(self._oversize_rejections),
                "cache_reserved_keys": len(self._reserved_counts),
                "cache_active_reservations": len(self._reservations),
                "cache_reservation_skips": int(self._reservation_skips),
                "worst_layer_key": worst_key,
                "worst_layer_miss_rate": float(worst_rate),
                "worst_layer_miss_bytes": int(worst_bytes),
            }
            if self._joined_rows:
                stats["cache_joined_rows"] = self._joined_rows
            if self._device_copies or self._displaced_bytes:
                stats.update(
                    cache_scoped_device_rows=len(self._device_copies),
                    cache_displaced_host_bytes=self._displaced_bytes,
                    cache_displaced_reload_bytes=self._reloaded_bytes,
                )
            if self._feedback is not None:
                stats.update(self._feedback.snapshot())
            if self._eviction_policy != "lru":
                if self._hot is not None:
                    stats.update(cache_hot_scale_rows=len(self._hot), cache_scale_promotions=self._promotions,
                                 cache_scale_demotions=self._demotions)
                if self._layer_schedule:
                    stats["cache_scheduled_fields"] = len(self._layer_schedule)
                stats.update(
                    cache_eviction_policy=self._eviction_policy,
                    cache_pinned_bytes=self._pinned_bytes,
                    cache_pinned_skips=self._pinned_skips,
                    cache_opt_skips=self._opt_skips,
                )
            if self._exclusive_vram or self._exclusive_evictions or self._exclusive_skips:
                stats.update(
                    cache_exclusive_vram=int(self._exclusive_vram),
                    cache_vram_resident_keys=len(self._vram_resident_keys),
                    cache_exclusive_evictions=int(self._exclusive_evictions),
                    cache_exclusive_evicted_bytes=int(self._exclusive_evicted_bytes),
                    cache_exclusive_skips=int(self._exclusive_skips),
                )
            if self._scan_resistant:
                stats.update(
                    cache_scan_resistant=1,
                    cache_scan_rejections=int(self._scan_rejections),
                    cache_ghost_entries=len(self._ghost_history),
                )
            if self._eviction_policy == "s3_fifo":
                stats.update(
                    cache_s3_small_entries=len(self._s3_small),
                    cache_s3_main_entries=len(self._s3_main),
                    cache_s3_ghost_entries=len(self._s3_ghost),
                )
            if self._layer_slot_quotas:
                stats["cache_layer_quotas_active"] = len(self._layer_slot_quotas)
            if self._tail_protected_keys:
                stats["cache_tail_protected_keys"] = len(self._tail_protected_keys)
            return stats

    _LAYER_KEY_RE = re.compile(r"(?:^|[._/])(?:layers|blocks|layer|block)[._/]?(\d+)(?:$|[._/])")

    @classmethod
    def _infer_layer_id(cls, key: PackedStreamCacheKey) -> int | None:
        match = cls._LAYER_KEY_RE.search(str(key[1]))
        if match is None:
            return None
        return int(match.group(1))

    def _inc_layer_occupancy(self, key: PackedStreamCacheKey) -> None:
        if not self._layer_slot_quotas:
            return
        lid = self._infer_layer_id(key)
        if lid is not None:
            self._layer_occupancy[lid] += 1

    def _dec_layer_occupancy(self, key: PackedStreamCacheKey) -> None:
        if not self._layer_slot_quotas:
            return
        lid = self._infer_layer_id(key)
        if lid is None:
            return
        remaining = self._layer_occupancy.get(lid, 0) - 1
        if remaining > 0:
            self._layer_occupancy[lid] = remaining
        else:
            self._layer_occupancy.pop(lid, None)

    def _pick_quota_aware_victim(
        self,
        candidates: Iterable[PackedStreamCacheKey],
        *,
        incoming_layer: int | None = None,
        speculative: bool = False,
        allow_incoming_credit: bool = True,
    ) -> PackedStreamCacheKey | None:
        over_cap_victim: PackedStreamCacheKey | None = None
        normal_victim: PackedStreamCacheKey | None = None
        same_layer_victim: PackedStreamCacheKey | None = None
        protected_fallback: PackedStreamCacheKey | None = None
        for candidate in candidates:
            if self._reserved_counts.get(candidate, 0) > 0:
                continue
            if speculative and self._active_fields and candidate[1] in self._active_fields:
                continue
            lid = self._infer_layer_id(candidate)
            at_floor = False
            over_cap = False
            if lid is not None and lid in self._layer_slot_quotas:
                floor, cap = self._layer_slot_quotas[lid]
                occ = self._layer_occupancy.get(lid, 0)
                over_cap = occ > cap
                at_floor = occ <= floor
            if at_floor:
                if (
                    allow_incoming_credit
                    and candidate not in self._tail_protected_keys
                    and incoming_layer is not None
                    and lid == incoming_layer
                    and same_layer_victim is None
                ):
                    same_layer_victim = candidate
                continue
            if candidate in self._tail_protected_keys:
                if protected_fallback is None:
                    protected_fallback = candidate
                continue
            if over_cap and over_cap_victim is None:
                over_cap_victim = candidate
            if normal_victim is None:
                normal_victim = candidate
        if over_cap_victim is not None:
            return over_cap_victim
        if normal_victim is not None:
            return normal_victim
        if same_layer_victim is not None:
            return same_layer_victim
        return protected_fallback

    def _s3_fifo_admit_and_evict_locked(
        self,
        key: PackedStreamCacheKey,
        nbytes: int,
        *,
        speculative: bool = False,
    ) -> bool:
        previous = self._entries.get(key)
        previous_bytes = int(previous[1]) if previous is not None else 0
        needed = self._resident_bytes - previous_bytes + nbytes - self._capacity_bytes
        incoming_layer = self._infer_layer_id(key) if self._layer_slot_quotas else None
        incoming_cap = (
            self._layer_slot_quotas[incoming_layer][1]
            if incoming_layer is not None and incoming_layer in self._layer_slot_quotas
            else None
        )
        if needed <= 0 and (previous is not None or incoming_cap is None or self._layer_occupancy.get(incoming_layer, 0) < incoming_cap):
            return True

        small_budget = max(1, int(self._capacity_bytes * 0.1))

        s3_evicted_backup: list[tuple[PackedStreamCacheKey, tuple[PackedStreamCacheValue, int], bool, int]] = []

        def _evict_one(victim: PackedStreamCacheKey) -> int:
            if self._slabs and victim in self._slabs:
                self._compact_slabs((victim,))
            entry = self._entries.pop(victim)
            if self._layer_slot_quotas:
                s3_evicted_backup.append(
                    (victim, entry, victim in self._s3_small, int(self._s3_freq.get(victim, 0)))
                )
            evicted_bytes = int(entry[1])
            self._dec_layer_occupancy(victim)
            self._record_displacement(victim, evicted_bytes)
            self._forget(victim)
            self._resident_bytes -= evicted_bytes
            self._evictions += 1
            self._evicted_bytes += evicted_bytes
            self._record_churn_eviction(victim)
            if self._scan_resistant:
                self._record_ghost(victim)
            return evicted_bytes

        def _restore_s3_evictions() -> None:
            for bkey, bentry, was_small, old_freq in reversed(s3_evicted_backup):
                self._entries[bkey] = bentry
                bsize = int(bentry[1])
                self._resident_bytes += bsize
                self._inc_layer_occupancy(bkey)
                self._s3_freq[bkey] = old_freq
                if was_small:
                    prev_s = self._s3_small.get(bkey)
                    if prev_s is not None:
                        self._s3_small_bytes = max(0, self._s3_small_bytes - prev_s)
                    self._s3_small[bkey] = bsize
                    self._s3_small_bytes += bsize
                else:
                    self._s3_main[bkey] = None

        # Preflight quota & byte admissibility before mutating any cache or layer state.
        if self._layer_slot_quotas and not self._preflight_quota_admission_locked(
            key,
            is_replacement=previous is not None,
            incoming_layer=incoming_layer,
            incoming_cap=incoming_cap,
            speculative=speculative,
            needed_bytes=max(0, needed),
        ):
            self._reservation_skips += 1
            return False

        # Enforce incoming layer's soft_cap even when byte capacity has headroom.
        incoming_credit_available = previous is None
        if previous is None and incoming_cap is not None and incoming_layer is not None:
            if incoming_cap == 0:
                self._reservation_skips += 1
                return False
            while self._layer_occupancy.get(incoming_layer, 0) >= incoming_cap:
                cap_victim = self._pick_quota_aware_victim(
                    (k for k in self._entries if k != key and self._infer_layer_id(k) == incoming_layer),
                    incoming_layer=incoming_layer,
                    speculative=speculative,
                    allow_incoming_credit=incoming_credit_available,
                )
                if cap_victim is None:
                    _restore_s3_evictions()
                    self._reservation_skips += 1
                    return False
                if (
                    incoming_credit_available
                    and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                ):
                    incoming_credit_available = False
                freed = _evict_one(cap_victim)
                needed -= freed
            if needed <= 0:
                return True

        def _record_s3_ghost(victim: PackedStreamCacheKey) -> None:
            self._s3_ghost[victim] = None
            self._s3_ghost.move_to_end(victim)
            while len(self._s3_ghost) > self._ghost_capacity:
                self._s3_ghost.popitem(last=False)

        def _quota_blocks(victim: PackedStreamCacheKey) -> bool:
            if not self._layer_slot_quotas:
                return False
            lid = self._infer_layer_id(victim)
            if lid is None or lid not in self._layer_slot_quotas:
                return False
            floor, _cap = self._layer_slot_quotas[lid]
            if self._layer_occupancy.get(lid, 0) <= floor:
                return not (incoming_credit_available and lid == incoming_layer)
            return False

        # First pass: if any layer exceeds its slot cap, shed it immediately.
        if self._layer_slot_quotas and needed > 0:
            for candidate in list(self._entries):
                if needed <= 0:
                    break
                if candidate == key or self._reserved_counts.get(candidate, 0) > 0:
                    continue
                if speculative and self._active_fields and candidate[1] in self._active_fields:
                    continue
                lid = self._infer_layer_id(candidate)
                if lid is None or lid not in self._layer_slot_quotas:
                    continue
                _floor, cap = self._layer_slot_quotas[lid]
                if self._layer_occupancy.get(lid, 0) > cap:
                    freed = _evict_one(candidate)
                    needed -= freed

        max_scans = max(16, (len(self._s3_small) + len(self._s3_main) + len(self._entries)) * 4 + 8)
        scans = 0
        while needed > 0 and scans < max_scans:
            scans += 1
            if self._s3_small and (self._s3_small_bytes >= small_budget or not self._s3_main):
                cand, cand_bytes = self._s3_small.popitem(last=False)
                self._s3_small_bytes = max(0, self._s3_small_bytes - cand_bytes)
                if cand not in self._entries:
                    self._s3_freq.pop(cand, None)
                    continue
                if cand == key or self._reserved_counts.get(cand, 0) > 0 or (
                    speculative and cand[1] in self._active_fields
                ):
                    self._s3_small[cand] = cand_bytes
                    self._s3_small_bytes += cand_bytes
                    continue
                if _quota_blocks(cand):
                    self._s3_small[cand] = cand_bytes
                    self._s3_small_bytes += cand_bytes
                    continue
                freq = self._s3_freq.get(cand, 0)
                if freq > 1:
                    self._s3_freq[cand] = 0
                    self._s3_main[cand] = None
                    continue
                if (
                    incoming_credit_available
                    and incoming_layer is not None
                    and incoming_layer in self._layer_slot_quotas
                    and self._infer_layer_id(cand) == incoming_layer
                    and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                ):
                    incoming_credit_available = False
                freed = _evict_one(cand)
                _record_s3_ghost(cand)
                needed -= freed
            elif self._s3_main:
                cand, _ = self._s3_main.popitem(last=False)
                if cand not in self._entries:
                    self._s3_freq.pop(cand, None)
                    continue
                if cand == key or self._reserved_counts.get(cand, 0) > 0 or (
                    speculative and cand[1] in self._active_fields
                ):
                    self._s3_main[cand] = None
                    continue
                if _quota_blocks(cand):
                    self._s3_main[cand] = None
                    continue
                freq = self._s3_freq.get(cand, 0)
                if freq > 0:
                    self._s3_freq[cand] = freq - 1
                    self._s3_main[cand] = None
                    continue
                if (
                    incoming_credit_available
                    and incoming_layer is not None
                    and incoming_layer in self._layer_slot_quotas
                    and self._infer_layer_id(cand) == incoming_layer
                    and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                ):
                    incoming_credit_available = False
                freed = _evict_one(cand)
                needed -= freed
            else:
                victim = self._pick_quota_aware_victim(
                    self._entries,
                    incoming_layer=incoming_layer,
                    speculative=speculative,
                    allow_incoming_credit=incoming_credit_available,
                )
                if victim is None or victim == key:
                    break
                if (
                    incoming_credit_available
                    and incoming_layer is not None
                    and incoming_layer in self._layer_slot_quotas
                    and self._infer_layer_id(victim) == incoming_layer
                    and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                ):
                    incoming_credit_available = False
                freed = _evict_one(victim)
                needed -= freed

        if needed > 0:
            victim = self._pick_quota_aware_victim(
                (k for k in self._entries if k != key),
                incoming_layer=incoming_layer,
                speculative=speculative,
                allow_incoming_credit=incoming_credit_available,
            )
            while needed > 0 and victim is not None:
                if (
                    incoming_credit_available
                    and incoming_layer is not None
                    and incoming_layer in self._layer_slot_quotas
                    and self._infer_layer_id(victim) == incoming_layer
                    and self._layer_occupancy.get(incoming_layer, 0) <= self._layer_slot_quotas[incoming_layer][0]
                ):
                    incoming_credit_available = False
                freed = _evict_one(victim)
                needed -= freed
                if needed > 0:
                    victim = self._pick_quota_aware_victim(
                        (k for k in self._entries if k != key),
                        incoming_layer=incoming_layer,
                        speculative=speculative,
                        allow_incoming_credit=incoming_credit_available,
                    )
        if needed > 0:
            _restore_s3_evictions()
            self._reservation_skips += 1
            return False
        return True

    def _preflight_quota_admission_locked(
        self,
        key: PackedStreamCacheKey,
        *,
        is_replacement: bool,
        incoming_layer: int | None,
        incoming_cap: int | None,
        speculative: bool,
        needed_bytes: int,
    ) -> bool:
        """Check whether quota floors, incoming cap, and byte budget can all be satisfied."""
        if not is_replacement and incoming_cap is not None and incoming_cap == 0:
            return False
        sizes_by_layer: dict[int | None, list[int]] = {}
        for cand, entry in self._entries.items():
            if cand == key or self._reserved_counts.get(cand, 0) > 0:
                continue
            if speculative and self._active_fields and cand[1] in self._active_fields:
                continue
            lid = self._infer_layer_id(cand)
            sizes_by_layer.setdefault(lid, []).append(int(entry[1]))
        max_evict_by_layer: dict[int | None, int] = {}
        for lid, sizes in sizes_by_layer.items():
            if lid is None or lid not in self._layer_slot_quotas:
                max_evict_by_layer[lid] = len(sizes)
                continue
            floor, _cap = self._layer_slot_quotas[lid]
            if floor <= 0:
                max_evict_by_layer[lid] = len(sizes)
                continue
            occ = self._layer_occupancy.get(lid, 0)
            above_floor = max(0, occ - floor)
            credit = 1 if (not is_replacement and lid == incoming_layer) else 0
            max_evict_by_layer[lid] = min(len(sizes), above_floor + credit)
        if not is_replacement and incoming_cap is not None and incoming_layer is not None:
            need_cap = max(0, self._layer_occupancy.get(incoming_layer, 0) - (incoming_cap - 1))
            if need_cap > 0 and max_evict_by_layer.get(incoming_layer, 0) < need_cap:
                return False
        if needed_bytes > 0:
            evictable_bytes = 0
            for lid, sizes in sizes_by_layer.items():
                limit = max_evict_by_layer.get(lid, 0)
                if limit <= 0:
                    continue
                if limit >= len(sizes):
                    evictable_bytes += sum(sizes)
                else:
                    evictable_bytes += sum(sorted(sizes, reverse=True)[:limit])
            if evictable_bytes < needed_bytes:
                return False
        return True

    def _put_s3_fifo_complete(
        self,
        key: PackedStreamCacheKey,
        value: PackedStreamCacheValue,
        nbytes: int,
        *,
        speculative: bool = False,
    ) -> bool:
        if not self._s3_fifo_admit_and_evict_locked(key, nbytes, speculative=speculative):
            return False
        if self._slabs and key in self._entries and key in self._slabs:
            self._compact_slabs((key,))
        previous = self._entries.get(key)
        previous_bytes = int(previous[1]) if previous is not None else 0
        if previous is not None:
            self._entries[key] = (value, nbytes)
            self._entries.move_to_end(key)
            if key in self._s3_small:
                self._s3_small_bytes = max(0, self._s3_small_bytes - self._s3_small[key]) + nbytes
                self._s3_small[key] = nbytes
            self._s3_freq[key] = min(3, self._s3_freq.get(key, 0) + 1)
            self._resident_bytes += nbytes - previous_bytes
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
            return True

        in_ghost = key in self._s3_ghost
        if in_ghost:
            del self._s3_ghost[key]
            self._s3_main[key] = None
        else:
            prev_s = self._s3_small.get(key)
            if prev_s is not None:
                self._s3_small_bytes = max(0, self._s3_small_bytes - prev_s)
            self._s3_small[key] = nbytes
            self._s3_small_bytes += nbytes
        self._s3_freq[key] = 0
        self._entries[key] = (value, nbytes)
        self._entries.move_to_end(key)
        self._inc_layer_occupancy(key)
        self._track_admission(key, speculative, nbytes)
        self._resident_bytes += nbytes
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return True


def packed_stream_cache_key(
    tensor_key: str,
    indices: Sequence[int],
    *,
    access: str = "batch",
) -> PackedStreamCacheKey:
    if len(indices) == 1:
        idx = indices[0]
        return str(access), str(tensor_key), (idx if type(idx) is int else int(idx),)
    return str(access), str(tensor_key), tuple(i if type(i) is int else int(i) for i in indices)


def _tensor_nbytes(tensor: Any) -> int:
    return int(tensor.numel()) * int(tensor.element_size())
