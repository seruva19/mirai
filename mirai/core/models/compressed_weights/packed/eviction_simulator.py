"""Offline cache eviction simulator (Belady OPT, LRU, S3-FIFO) and per-layer slot quota optimizer."""

from __future__ import annotations

import array
import heapq
import json
import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


QUOTA_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class PolicyReport:
    """Offline simulation metrics for one eviction policy."""

    policy: str
    capacity_slots: int
    slot_bytes: int
    accesses: int
    hits: int
    misses: int
    miss_rate: float
    ssd_bytes_read: int
    opt_gap: float = 0.0


def encode_trace_keys(
    layer_ids: Sequence[int],
    expert_ids: Sequence[int],
) -> tuple[array.array, array.array]:
    """Validate and store (layer_id, expert_id) as unsigned 32-bit arrays (never uint8)."""
    if len(layer_ids) != len(expert_ids):
        raise ValueError("layer_ids and expert_ids must have identical length.")
    layers_arr = array.array("I")
    experts_arr = array.array("I")
    for lid, eid in zip(layer_ids, expert_ids, strict=True):
        if type(lid) is not int or type(eid) is not int or lid < 0 or eid < 0:
            raise ValueError("Trace layer_id and expert_id must be non-negative integers.")
        if lid > 0xFFFFFFFF or eid > 0xFFFFFFFF:
            raise ValueError("Trace identifier exceeds uint32 range.")
        layers_arr.append(lid)
        experts_arr.append(eid)
    return layers_arr, experts_arr


def _normalize_trace(trace: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in trace:
        if len(item) != 2:
            raise ValueError("Each trace entry must be a (layer_id, expert_id) pair.")
        lid, eid = int(item[0]), int(item[1])
        if lid < 0 or eid < 0 or lid > 0xFFFFFFFF or eid > 0xFFFFFFFF:
            raise ValueError("Trace identifiers must fit in uint32 (>= 0).")
        out.append((lid, eid))
    return out


def _validate_sim_args(
    capacity_slots: int,
    slot_bytes: int,
    item_sizes: Sequence[int] | None = None,
) -> None:
    if type(capacity_slots) is not int or capacity_slots < 0:
        raise ValueError("capacity_slots must be a non-negative integer.")
    if type(slot_bytes) is not int or slot_bytes <= 0:
        raise ValueError("slot_bytes must be a positive integer.")
    if item_sizes is not None and any(int(s) != slot_bytes for s in item_sizes):
        raise ValueError("Exact Belady OPT requires equal-sized slots matching slot_bytes.")


def simulate_belady_opt(
    trace: Sequence[tuple[int, int]],
    capacity_slots: int,
    *,
    slot_bytes: int = 1,
    item_sizes: Sequence[int] | None = None,
) -> PolicyReport:
    """Exact Belady OPT oracle for equal-sized slots via reverse next-use index."""
    _validate_sim_args(capacity_slots, slot_bytes, item_sizes)
    seq = _normalize_trace(trace)
    n = len(seq)
    if n == 0 or capacity_slots == 0:
        return PolicyReport(
            policy="belady_opt",
            capacity_slots=capacity_slots,
            slot_bytes=slot_bytes,
            accesses=n,
            hits=0,
            misses=n,
            miss_rate=1.0 if n else 0.0,
            ssd_bytes_read=n * slot_bytes,
            opt_gap=0.0,
        )
    next_pos: list[int] = [n + 1] * n
    last_seen: dict[tuple[int, int], int] = {}
    for i in range(n - 1, -1, -1):
        key = seq[i]
        if key in last_seen:
            next_pos[i] = last_seen[key]
        last_seen[key] = i

    resident: set[tuple[int, int]] = set()
    heap: list[tuple[int, tuple[int, int]]] = []
    current_next: dict[tuple[int, int], int] = {}
    hits = 0
    misses = 0

    for i, key in enumerate(seq):
        nxt = next_pos[i]
        if key in resident:
            hits += 1
            current_next[key] = nxt
            heapq.heappush(heap, (-nxt, key))
            continue
        misses += 1
        if len(resident) >= capacity_slots:
            while heap:
                neg_use, cand = heapq.heappop(heap)
                if cand in resident and current_next.get(cand) == -neg_use:
                    resident.remove(cand)
                    current_next.pop(cand, None)
                    break
        resident.add(key)
        current_next[key] = nxt
        heapq.heappush(heap, (-nxt, key))

    return PolicyReport(
        policy="belady_opt",
        capacity_slots=capacity_slots,
        slot_bytes=slot_bytes,
        accesses=n,
        hits=hits,
        misses=misses,
        miss_rate=misses / n,
        ssd_bytes_read=misses * slot_bytes,
        opt_gap=0.0,
    )


def simulate_lru(
    trace: Sequence[tuple[int, int]],
    capacity_slots: int,
    *,
    slot_bytes: int = 1,
) -> PolicyReport:
    """Standard LRU simulation over equal-sized slots."""
    _validate_sim_args(capacity_slots, slot_bytes)
    seq = _normalize_trace(trace)
    n = len(seq)
    if n == 0 or capacity_slots == 0:
        return PolicyReport("lru", capacity_slots, slot_bytes, n, 0, n, 1.0 if n else 0.0, n * slot_bytes)
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    hits = 0
    misses = 0
    for key in seq:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
            continue
        misses += 1
        if len(cache) >= capacity_slots:
            cache.popitem(last=False)
        cache[key] = None
    return PolicyReport("lru", capacity_slots, slot_bytes, n, hits, misses, misses / n, misses * slot_bytes)


def simulate_scan_resistant(
    trace: Sequence[tuple[int, int]],
    capacity_slots: int,
    *,
    slot_bytes: int = 1,
) -> PolicyReport:
    """Two-hit admission scan-resistant LRU using a bounded ghost history."""
    _validate_sim_args(capacity_slots, slot_bytes)
    seq = _normalize_trace(trace)
    n = len(seq)
    if n == 0 or capacity_slots == 0:
        return PolicyReport("scan_resistant", capacity_slots, slot_bytes, n, 0, n, 1.0 if n else 0.0, n * slot_bytes)
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    ghost: OrderedDict[tuple[int, int], None] = OrderedDict()
    ghost_cap = max(capacity_slots, 64)
    hits = 0
    misses = 0
    for key in seq:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
            continue
        misses += 1
        if len(cache) < capacity_slots:
            cache[key] = None
        elif key in ghost:
            del ghost[key]
            evicted, _ = cache.popitem(last=False)
            ghost[evicted] = None
            if len(ghost) > ghost_cap:
                ghost.popitem(last=False)
            cache[key] = None
        else:
            ghost[key] = None
            if len(ghost) > ghost_cap:
                ghost.popitem(last=False)
    return PolicyReport("scan_resistant", capacity_slots, slot_bytes, n, hits, misses, misses / n, misses * slot_bytes)


def simulate_s3_fifo(
    trace: Sequence[tuple[int, int]],
    capacity_slots: int,
    *,
    slot_bytes: int = 1,
) -> PolicyReport:
    """Amortized O(1) S3-FIFO simulation (small 10%, main 90%, bounded ghost, 2-bit freq 0..3)."""
    _validate_sim_args(capacity_slots, slot_bytes)
    seq = _normalize_trace(trace)
    n = len(seq)
    if n == 0 or capacity_slots == 0:
        return PolicyReport("s3_fifo", capacity_slots, slot_bytes, n, 0, n, 1.0 if n else 0.0, n * slot_bytes)
    if capacity_slots == 1:
        rep = simulate_lru(seq, 1, slot_bytes=slot_bytes)
        return PolicyReport(
            policy="s3_fifo",
            capacity_slots=rep.capacity_slots,
            slot_bytes=rep.slot_bytes,
            accesses=rep.accesses,
            hits=rep.hits,
            misses=rep.misses,
            miss_rate=rep.miss_rate,
            ssd_bytes_read=rep.ssd_bytes_read,
        )

    small_cap = max(1, capacity_slots // 10)
    main_cap = max(1, capacity_slots - small_cap)
    ghost_cap = capacity_slots
    small: deque[tuple[int, int]] = deque()
    main: deque[tuple[int, int]] = deque()
    ghost: OrderedDict[tuple[int, int], None] = OrderedDict()
    small_set: set[tuple[int, int]] = set()
    main_set: set[tuple[int, int]] = set()
    freq: dict[tuple[int, int], int] = {}
    hits = 0
    misses = 0

    def evict_main() -> None:
        while main:
            tail = main.popleft()
            f = freq.get(tail, 0)
            if f > 0:
                freq[tail] = f - 1
                main.append(tail)
            else:
                main_set.discard(tail)
                freq.pop(tail, None)
                return

    def evict_small() -> None:
        while small:
            tail = small.popleft()
            f = freq.get(tail, 0)
            small_set.discard(tail)
            if f > 1:
                evicted_from_main = len(main_set) >= main_cap
                if evicted_from_main:
                    evict_main()
                main_set.add(tail)
                main.append(tail)
                freq[tail] = 0
                if evicted_from_main:
                    return
            else:
                freq.pop(tail, None)
                ghost[tail] = None
                if len(ghost) > ghost_cap:
                    ghost.popitem(last=False)
                return

    for key in seq:
        if key in small_set or key in main_set:
            hits += 1
            freq[key] = min(3, freq.get(key, 0) + 1)
            continue
        misses += 1
        if key in ghost:
            del ghost[key]
            while len(main_set) >= main_cap:
                evict_main()
            if len(small_set) + len(main_set) >= capacity_slots:
                if small_set:
                    evict_small()
                else:
                    evict_main()
            main_set.add(key)
            main.append(key)
            freq[key] = 0
        else:
            if len(small_set) + len(main_set) >= capacity_slots:
                if len(small_set) >= small_cap or not main_set:
                    evict_small()
                else:
                    evict_main()
            small_set.add(key)
            small.append(key)
            freq[key] = 0

    return PolicyReport("s3_fifo", capacity_slots, slot_bytes, n, hits, misses, misses / n, misses * slot_bytes)


def compare_eviction_policies(
    trace: Sequence[tuple[int, int]],
    capacity_slots: int,
    *,
    slot_bytes: int = 1,
) -> dict[str, PolicyReport]:
    """Compare LRU, scan_resistant, S3-FIFO, and exact Belady OPT on the same trace."""
    opt = simulate_belady_opt(trace, capacity_slots, slot_bytes=slot_bytes)
    results = {"belady_opt": opt}
    for fn in (simulate_lru, simulate_scan_resistant, simulate_s3_fifo):
        rep = fn(trace, capacity_slots, slot_bytes=slot_bytes)
        results[rep.policy] = PolicyReport(
            policy=rep.policy,
            capacity_slots=rep.capacity_slots,
            slot_bytes=rep.slot_bytes,
            accesses=rep.accesses,
            hits=rep.hits,
            misses=rep.misses,
            miss_rate=rep.miss_rate,
            ssd_bytes_read=rep.ssd_bytes_read,
            opt_gap=max(0.0, rep.miss_rate - opt.miss_rate),
        )
    return results


def compute_layer_miss_curves(
    trace: Sequence[tuple[int, int]],
    *,
    max_slots_per_layer: int,
    policy: str = "lru",
) -> dict[int, list[int]]:
    """Compute per-layer miss counts for capacities 0..max_slots_per_layer."""
    if type(max_slots_per_layer) is not int or max_slots_per_layer < 1:
        raise ValueError("max_slots_per_layer must be a positive integer.")
    sim_fn = {
        "lru": simulate_lru,
        "s3_fifo": simulate_s3_fifo,
        "scan_resistant": simulate_scan_resistant,
        "belady_opt": simulate_belady_opt,
    }.get(str(policy).strip().lower())
    if sim_fn is None:
        raise ValueError(f"Unsupported miss-curve policy {policy!r}.")
    seq = _normalize_trace(trace)
    by_layer: dict[int, list[tuple[int, int]]] = {}
    for lid, eid in seq:
        by_layer.setdefault(lid, []).append((lid, eid))
    curves: dict[int, list[int]] = {}
    for lid in sorted(by_layer):
        layer_seq = by_layer[lid]
        curves[lid] = [sim_fn(layer_seq, cap).misses for cap in range(max_slots_per_layer + 1)]
    return curves


def optimize_per_layer_slots(
    miss_curves: Mapping[int, Sequence[int]],
    *,
    total_slots: int,
    slot_bytes: int = 1,
    min_slots_per_layer: int = 1,
) -> dict[str, object]:
    """Allocate integer soft_floor/soft_cap layer quotas by marginal miss reduction."""
    if not miss_curves:
        raise ValueError("miss_curves must be non-empty.")
    if type(total_slots) is not int or total_slots < 0:
        raise ValueError("total_slots must be a non-negative integer.")
    if type(slot_bytes) is not int or slot_bytes <= 0:
        raise ValueError("slot_bytes must be a positive integer.")
    if type(min_slots_per_layer) is not int or min_slots_per_layer < 0:
        raise ValueError("min_slots_per_layer must be a non-negative integer.")
    layer_ids = sorted(int(lid) for lid in miss_curves)
    if min_slots_per_layer * len(layer_ids) > total_slots:
        raise ValueError("sum(soft_floor) exceeds total_slots.")
    alloc: dict[int, int] = {lid: min_slots_per_layer for lid in layer_ids}
    remaining = total_slots - sum(alloc.values())
    while remaining > 0:
        best_lid: int | None = None
        best_gain = -math.inf
        for lid in layer_ids:
            curve = miss_curves[lid]
            cur = alloc[lid]
            if cur + 1 >= len(curve):
                continue
            gain = float(curve[cur] - curve[cur + 1])
            if gain > best_gain or (gain == best_gain and (best_lid is None or lid < best_lid)):
                best_gain = gain
                best_lid = lid
        if best_lid is None or best_gain <= 0.0:
            break
        alloc[best_lid] += 1
        remaining -= 1
    layers_payload = {
        str(lid): {
            "soft_floor": min(alloc[lid], min_slots_per_layer),
            "soft_cap": int(alloc[lid]),
        }
        for lid in layer_ids
    }
    return {
        "schema_version": QUOTA_SCHEMA_VERSION,
        "total_slots": total_slots,
        "slot_bytes": slot_bytes,
        "allocated_slots": sum(alloc.values()),
        "layers": layers_payload,
    }


def save_per_layer_quotas(manifest: Mapping[str, object], path: str | Path) -> Path:
    validate_per_layer_quotas(manifest)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def validate_per_layer_quotas(manifest: Mapping[str, object]) -> dict[int, tuple[int, int]]:
    """Validate versioned per-layer quota JSON and return {layer_id: (soft_floor, soft_cap)}."""
    if int(manifest.get("schema_version", 0)) != QUOTA_SCHEMA_VERSION:
        raise ValueError(f"Unsupported per-layer quota schema_version: {manifest.get('schema_version')!r}.")
    total_slots = int(manifest.get("total_slots", -1))
    slot_bytes = int(manifest.get("slot_bytes", 0))
    if total_slots < 0 or slot_bytes <= 0:
        raise ValueError("Quota manifest requires total_slots >= 0 and slot_bytes > 0.")
    raw_layers = manifest.get("layers")
    if not isinstance(raw_layers, Mapping) or not raw_layers:
        raise ValueError("Quota manifest requires a non-empty layers mapping.")
    parsed: dict[int, tuple[int, int]] = {}
    floor_sum = 0
    for key, bounds in raw_layers.items():
        lid = int(key)
        if lid < 0 or not isinstance(bounds, Mapping):
            raise ValueError(f"Invalid layer quota entry for {key!r}.")
        floor = int(bounds.get("soft_floor", -1))
        cap = int(bounds.get("soft_cap", -1))
        if floor < 0 or cap < floor:
            raise ValueError(f"Invalid soft_floor/soft_cap for layer {lid}: ({floor}, {cap}).")
        parsed[lid] = (floor, cap)
        floor_sum += floor
    if floor_sum > total_slots:
        raise ValueError(f"Sum of soft_floor ({floor_sum}) exceeds total_slots ({total_slots}).")
    return parsed


def load_per_layer_quotas(path: str | Path) -> dict[int, tuple[int, int]]:
    return validate_per_layer_quotas(json.loads(Path(path).read_text(encoding="utf-8")))
