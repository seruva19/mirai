"""Phase-aware block-residency planning (pure logic over BlockSwapManager).

The planner decides, for a fixed ``(total_blocks, blocks_to_swap)`` split:

* which blocks stay VRAM-resident vs stream (``resident_blocks`` / ``swap_blocks``),
* which swap blocks to keep resident across the two phase turns so they are not
  evicted and immediately re-fetched (``forward_to_backward_pins`` /
  ``backward_to_forward_pins``), and
* the async prefetch depth (how many swap blocks may be in flight at once).

It is deliberately free of torch/CUDA so it can be unit-tested exhaustively.
Residency placement never changes the compute graph, so any plan preserves the
loss/gradient contract bit-for-bit; only *where* frozen weights live and *when*
they cross PCIe changes.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Sequence

BLOCK_RESIDENCY_PLANNERS = ("uniform", "phase_aware")
BLOCK_RESIDENCY_PRIORITIES = ("index", "routing_hot")
MIN_BLOCK_SWAP_PREFETCH_DEPTH = 1
MAX_BLOCK_SWAP_PREFETCH_DEPTH = 4


def normalize_block_residency_planner(value: str | None) -> str:
    text = str(value if value is not None else "uniform").strip().lower()
    aliases = {"": "uniform", "none": "uniform", "off": "uniform"}
    normalized = aliases.get(text, text)
    if normalized not in BLOCK_RESIDENCY_PLANNERS:
        raise ValueError(
            "memory.block_residency_planner must be one of: "
            + ", ".join(BLOCK_RESIDENCY_PLANNERS)
            + "."
        )
    return normalized


def normalize_block_residency_priority(value: str | None) -> str:
    text = str(value if value is not None else "index").strip().lower()
    aliases = {"": "index", "none": "index"}
    normalized = aliases.get(text, text)
    if normalized not in BLOCK_RESIDENCY_PRIORITIES:
        raise ValueError(
            "memory.block_residency_priority must be one of: "
            + ", ".join(BLOCK_RESIDENCY_PRIORITIES)
            + "."
        )
    return normalized


def normalize_block_swap_prefetch_depth(value: int | None) -> int:
    depth = int(value) if value is not None else MIN_BLOCK_SWAP_PREFETCH_DEPTH
    if depth < MIN_BLOCK_SWAP_PREFETCH_DEPTH or depth > MAX_BLOCK_SWAP_PREFETCH_DEPTH:
        raise ValueError(
            "memory.block_swap_prefetch_depth must be in "
            f"[{MIN_BLOCK_SWAP_PREFETCH_DEPTH}, {MAX_BLOCK_SWAP_PREFETCH_DEPTH}]."
        )
    return depth


def block_scores_from_router_loads(
    loads: Mapping[str, Sequence[float]],
) -> dict[int, float] | None:
    """Derive per-block hot-mass scores from accumulated router assignment counts.

    ``loads`` maps a router module name (``...blocks.<i>.ffn.router``) to its
    per-expert assignment-count vector. The score is the routing concentration
    (Herfindahl index of the normalized counts): a block whose tokens pile onto
    a few experts scores higher than one with flat routing. Returns ``None`` when
    no block index can be parsed / no mass is present, so the caller falls back
    to index-ordered residency. Pure: no torch, counts are plain numbers.
    """
    import re

    scores: dict[int, float] = {}
    pattern = re.compile(r"blocks\.(\d+)\.")
    for name, counts in loads.items():
        match = pattern.search(str(name))
        if match is None:
            continue
        values = [max(0.0, float(v)) for v in counts]
        total = sum(values)
        if total <= 0.0:
            continue
        herfindahl = sum((v / total) ** 2 for v in values)
        idx = int(match.group(1))
        scores[idx] = max(scores.get(idx, 0.0), herfindahl)
    return scores or None


@dataclass(frozen=True)
class ResidencyPlan:
    """Immutable residency plan consumed by BlockSwapManager."""

    total_blocks: int
    resident_blocks: tuple[int, ...]
    swap_blocks: tuple[int, ...]
    planner: str
    priority: str
    prefetch_depth: int
    forward_to_backward_pins: tuple[int, ...]
    backward_to_forward_pins: tuple[int, ...]
    host_budget_bytes: int = 0
    device_budget_bytes: int = 0
    staging_budget_bytes: int = 0
    joint_host_budget_bytes: int = 0
    exclusive_vram_ram: bool = False
    scan_resistant: bool = False

    @property
    def resident_set(self) -> frozenset[int]:
        return frozenset(self.resident_blocks)

    @property
    def swap_set(self) -> frozenset[int]:
        return frozenset(self.swap_blocks)

    @property
    def forward_pin_set(self) -> frozenset[int]:
        return frozenset(self.forward_to_backward_pins)

    @property
    def backward_pin_set(self) -> frozenset[int]:
        return frozenset(self.backward_to_forward_pins)

    @property
    def total_budget_bytes(self) -> int:
        return int(self.host_budget_bytes) + int(self.device_budget_bytes) + int(self.staging_budget_bytes)

    @property
    def effective_host_cache_bytes(self) -> int:
        if self.joint_host_budget_bytes > 0:
            return max(0, int(self.joint_host_budget_bytes) - int(self.staging_budget_bytes))
        return max(0, int(self.host_budget_bytes))

    def block_in_ram_cache(self, block_idx: int) -> bool:
        """Return whether a block may also occupy host RAM cache under exclusivity rules."""
        if self.exclusive_vram_ram and int(block_idx) in self.resident_set:
            return False
        return True


class EvictionChurnTracker:
    """Pure-Python unified host/device/staging occupancy and eviction-churn tracker."""

    def __init__(self, *, history_capacity: int = 4096) -> None:
        self._history_capacity = max(16, int(history_capacity))
        self._recently_evicted: OrderedDict[object, int] = OrderedDict()
        self.admissions: int = 0
        self.evictions: int = 0
        self.evicted_bytes: int = 0
        self.re_admissions: int = 0
        self.re_admitted_bytes: int = 0
        self.exclusive_evictions: int = 0
        self.exclusive_evicted_bytes: int = 0
        self.host_bytes: int = 0
        self.device_bytes: int = 0
        self.staging_bytes: int = 0

    def record_eviction(self, key: object, nbytes: int, *, exclusive: bool = False) -> None:
        size = max(0, int(nbytes))
        if exclusive:
            self.exclusive_evictions += 1
            self.exclusive_evicted_bytes += size
            return
        self.evictions += 1
        self.evicted_bytes += size
        if key in self._recently_evicted:
            self._recently_evicted.move_to_end(key)
        self._recently_evicted[key] = size
        while len(self._recently_evicted) > self._history_capacity:
            self._recently_evicted.popitem(last=False)

    def record_admission(self, key: object, nbytes: int) -> bool:
        size = max(0, int(nbytes))
        self.admissions += 1
        if key in self._recently_evicted:
            del self._recently_evicted[key]
            self.re_admissions += 1
            self.re_admitted_bytes += size
            return True
        return False

    def update_occupancy(
        self, *, host_bytes: int | None = None, device_bytes: int | None = None, staging_bytes: int | None = None
    ) -> None:
        if host_bytes is not None:
            self.host_bytes = max(0, int(host_bytes))
        if device_bytes is not None:
            self.device_bytes = max(0, int(device_bytes))
        if staging_bytes is not None:
            self.staging_bytes = max(0, int(staging_bytes))

    @property
    def churn_rate(self) -> float:
        return float(self.re_admissions) / float(max(1, self.admissions))

    @property
    def eviction_ratio(self) -> float:
        return float(self.evictions) / float(max(1, self.admissions))

    def snapshot(self) -> dict[str, int | float]:
        return {
            "host_bytes": int(self.host_bytes),
            "device_bytes": int(self.device_bytes),
            "staging_bytes": int(self.staging_bytes),
            "total_residency_bytes": int(self.host_bytes + self.device_bytes + self.staging_bytes),
            "admissions": int(self.admissions),
            "evictions": int(self.evictions),
            "evicted_bytes": int(self.evicted_bytes),
            "re_admissions": int(self.re_admissions),
            "re_admitted_bytes": int(self.re_admitted_bytes),
            "exclusive_evictions": int(self.exclusive_evictions),
            "exclusive_evicted_bytes": int(self.exclusive_evicted_bytes),
            "churn_rate": float(self.churn_rate),
            "eviction_ratio": float(self.eviction_ratio),
        }


def compute_adaptive_blocks_to_swap(
    *,
    total_blocks: int,
    current_blocks_to_swap: int,
    vram_free_bytes: int,
    vram_target_free_bytes: int,
    avg_block_bytes: int,
    min_blocks_to_swap: int = 0,
    max_blocks_to_swap: int | None = None,
    churn_rate: float = 0.0,
    max_step_delta: int = 1,
) -> int:
    """Compute hysteresis-damped adaptive blocks_to_swap from VRAM headroom and churn."""
    total = max(0, int(total_blocks))
    lower = max(0, min(int(min_blocks_to_swap), total))
    upper = total if max_blocks_to_swap is None else max(lower, min(int(max_blocks_to_swap), total))
    current = max(lower, min(int(current_blocks_to_swap), upper))
    step = max(1, int(max_step_delta))
    block_size = max(1, int(avg_block_bytes))
    target = max(0, int(vram_target_free_bytes))
    free = max(0, int(vram_free_bytes))
    if free < target:
        deficit = target - free
        delta = min(step, max(1, (deficit + block_size - 1) // block_size))
        return min(upper, current + delta)
    # Require a hysteresis band before pulling blocks back onto GPU to avoid oscillation.
    reclaim_margin = block_size if float(churn_rate) >= 0.15 else (2 * block_size)
    if free >= target + reclaim_margin and current > lower:
        surplus = free - target - reclaim_margin
        delta = min(step, max(1, 1 + surplus // block_size))
        return max(lower, current - delta)
    return current


def _select_resident(
    *,
    total_blocks: int,
    gpu_count: int,
    priority: str,
    block_scores: Mapping[int, float] | Sequence[float] | None,
) -> tuple[int, ...]:
    if gpu_count <= 0:
        return ()
    if gpu_count >= total_blocks:
        return tuple(range(total_blocks))
    if priority == "routing_hot" and block_scores is not None:
        scores = _coerce_scores(block_scores, total_blocks)
        if scores is not None:
            # Highest hot-mass first; ties resolved by ascending block index so
            # the choice is deterministic and reproducible.
            ranked = sorted(
                range(total_blocks),
                key=lambda idx: (-scores[idx], idx),
            )
            return tuple(sorted(ranked[:gpu_count]))
    # The index policy keeps the first ``gpu_count`` blocks resident.
    return tuple(range(gpu_count))


def _coerce_scores(
    block_scores: Mapping[int, float] | Sequence[float],
    total_blocks: int,
) -> list[float] | None:
    scores = [0.0] * total_blocks
    saw_any = False
    if isinstance(block_scores, Mapping):
        for key, value in block_scores.items():
            idx = int(key)
            if 0 <= idx < total_blocks:
                scores[idx] = float(value)
                saw_any = True
    else:
        for idx, value in enumerate(block_scores):
            if idx >= total_blocks:
                break
            scores[idx] = float(value)
            saw_any = True
    return scores if saw_any else None


def build_residency_plan(
    *,
    total_blocks: int,
    blocks_to_swap: int,
    planner: str = "uniform",
    prefetch_depth: int = 1,
    priority: str = "index",
    block_scores: Mapping[int, float] | Sequence[float] | None = None,
    host_budget_bytes: int = 0,
    device_budget_bytes: int = 0,
    staging_budget_bytes: int = 0,
    joint_host_budget_bytes: int = 0,
    exclusive_vram_ram: bool = False,
    scan_resistant: bool = False,
) -> ResidencyPlan:
    total = max(0, int(total_blocks))
    swap_count = max(0, min(int(blocks_to_swap), total))
    gpu_count = total - swap_count
    planner = normalize_block_residency_planner(planner)
    priority = normalize_block_residency_priority(priority)
    depth = normalize_block_swap_prefetch_depth(prefetch_depth)

    resident = _select_resident(
        total_blocks=total,
        gpu_count=gpu_count,
        priority=priority,
        block_scores=block_scores,
    )
    resident_set = set(resident)
    # Swap blocks execute in ascending index order in the forward pass and in
    # descending order in the backward pass, regardless of which blocks were
    # chosen resident. Phase pins are keyed on that execution order.
    swap_blocks = tuple(idx for idx in range(total) if idx not in resident_set)

    if planner == "phase_aware" and swap_blocks:
        window = min(depth, len(swap_blocks))
        # Last `window` swap blocks (executed last in forward) are needed first
        # in backward -> keep resident through the fwd->bwd turn.
        forward_pins = tuple(swap_blocks[-window:])
        # First `window` swap blocks (executed last in backward) are needed
        # first in the next forward -> keep resident through the bwd->fwd turn.
        backward_pins = tuple(swap_blocks[:window])
    else:
        forward_pins = ()
        backward_pins = ()

    return ResidencyPlan(
        total_blocks=total,
        resident_blocks=resident,
        swap_blocks=swap_blocks,
        planner=planner,
        priority=priority,
        prefetch_depth=depth,
        forward_to_backward_pins=forward_pins,
        backward_to_forward_pins=backward_pins,
        host_budget_bytes=max(0, int(host_budget_bytes)),
        device_budget_bytes=max(0, int(device_budget_bytes)),
        staging_budget_bytes=max(0, int(staging_budget_bytes)),
        joint_host_budget_bytes=max(0, int(joint_host_budget_bytes)),
        exclusive_vram_ram=bool(exclusive_vram_ram),
        scan_resistant=bool(scan_resistant),
    )
