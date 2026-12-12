"""Opt-in packed demand traces and offline two-tier traffic estimates."""

from __future__ import annotations

import math
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

from .packed_stream import _row_observer


@dataclass(frozen=True)
class PackedDemand:
    """One consumer call, with opaque field IDs and physical group indices."""

    fields: tuple[tuple[int, int], ...]  # (field, bytes per row)
    rows: tuple[int, ...]


@contextmanager
def capture_packed_demand(*, max_rows: int) -> Iterator[list[PackedDemand]]:
    """Capture logical borrows in this context only. Never copy tensor contents."""
    if type(max_rows) is not int or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    fields = {}
    records = []
    remaining = max_rows

    def observe(reader, keys, indices):
        nonlocal remaining
        remaining -= len(keys) * len(indices)
        if remaining < 0:
            raise OverflowError("Packed demand trace exceeds max_rows.")
        sizes = []
        for key in keys:
            region = reader._region(key)
            field = fields.setdefault((reader._cache_epoch, key), len(fields))
            sizes.append((field, region.nbytes // max(1, region.shape[0])))
        records.append(PackedDemand(tuple(sizes), reader._normalize_indices(keys[0], indices)))

    token = _row_observer.set(observe)
    try:
        yield records
    finally:
        _row_observer.reset(token)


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

    def __post_init__(self):
        for value in (self.host_bytes, self.device_bytes, self.lookahead, self.segment_bytes):
            if type(value) is not int or value < 0:
                raise ValueError("Capacities and lookahead must be non-negative integers.")
        if self.segment_bytes == 0 or self.policy not in {"lru", "next_use", "value"}:
            raise ValueError("Expected positive segment size and lru, next_use or value policy.")
        for rate in (self.disk_bytes_per_ms, self.link_bytes_per_ms):
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("Transfer rates must be finite and positive.")
        if not math.isfinite(self.disk_request_ms) or self.disk_request_ms < 0:
            raise ValueError("Request cost must be finite and non-negative.")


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


def replay_packed_demand(
    trace: Sequence[PackedDemand], compute_ms: Sequence[float], plan: ReplayPlan,
) -> ReplayEstimate:
    """Estimate ideal demand-order staging with serial disk and link lanes.

    Cache payload budgets exclude staging. Up to lookahead future batches can
    be in flight. All rows of a batch are staged before its compute starts.
    The future-use heuristic sees logical uses, including device hits.
    """
    if len(compute_ms) != len(trace) or any(t < 0 or not math.isfinite(t) for t in compute_ms):
        raise ValueError("Supply a finite non-negative compute duration per request.")
    future = defaultdict(deque)
    sizes = {}
    requested = shared = 0
    previous = set()
    for i, record in enumerate(trace):
        current = set()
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
    host = _Tier(plan.host_bytes, future, plan.policy, sizes, plan.disk_bytes_per_ms, plan.disk_request_ms)
    device = _Tier(plan.device_bytes, future, plan.policy, sizes, plan.link_bytes_per_ms)
    on_time = 0
    disk_bytes = link_bytes = requests = 0
    disk_end = link_end = stalls = worst = 0.0
    ends = [0.0]
    for i, record in enumerate(trace):
        release = ends[max(0, i - plan.lookahead)]
        disk = link = count = 0
        for field, size in dict(record.fields).items():
            last = None
            extent = 0
            for row in sorted(set(record.rows)):
                key = field, row
                future[key].popleft()
                if device.hit(key):
                    continue
                link += size
                if not host.hit(key):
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
        staged.append(link)
        staging += link
        if len(staged) > plan.lookahead + 1:
            staging -= staged.popleft()
        peak_staging = max(peak_staging, staging)
        disk_bytes += disk
        link_bytes += link
        requests += count
        ready = release
        if disk:
            disk_end = max(disk_end, release) + disk / plan.disk_bytes_per_ms + count * plan.disk_request_ms
            ready = disk_end
        if link:
            link_end = max(link_end, ready) + link / plan.link_bytes_per_ms
            ready = link_end
        pause = max(0.0, ready - ends[-1])
        if not pause:
            on_time += link
        stalls += pause
        worst = max(worst, pause)
        ends.append(ends[-1] + pause + compute_ms[i])
    return ReplayEstimate(
        requested, sum(sizes[field] for field, _ in future), disk_bytes, link_bytes, requests,
        disk_bytes / plan.disk_bytes_per_ms + requests * plan.disk_request_ms,
        link_bytes / plan.link_bytes_per_ms, stalls, ends[-1], worst, shared, peak_staging, peak_live,
        on_time, link_bytes - on_time,
    )


def choose_replay_plan(
    trace: Sequence[PackedDemand], compute_ms: Sequence[float], candidates: Sequence[ReplayPlan],
    *, staging_bytes: int, max_pause_ms: float = math.inf,
) -> tuple[ReplayPlan, ReplayEstimate]:
    """Minimize modeled step time subject to staging and consumer pause limits."""
    best = None
    for plan in candidates:
        estimate = replay_packed_demand(trace, compute_ms, plan)
        if estimate.peak_staging_bytes <= staging_bytes and estimate.max_pause_ms <= max_pause_ms:
            score = estimate.total_ms, estimate.peak_staging_bytes, plan.lookahead
            if best is None or score < best[0]:
                best = (score, plan, estimate)
    if best is None:
        raise ValueError("No replay plan fits the staging and pause limits.")
    return best[1], best[2]
