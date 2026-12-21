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
import math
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
class ModelPayloadEstimate:
    """Itemized raw payload and host overhead estimate for residency planning."""

    raw_payload_bytes: int
    metadata_bytes: int
    scales_bytes: int
    padding_bytes: int
    staging_bytes: int
    os_headroom_bytes: int
    bits_per_weight: float

    @property
    def host_required_bytes(self) -> int:
        return (
            self.raw_payload_bytes
            + self.metadata_bytes
            + self.scales_bytes
            + self.padding_bytes
            + self.staging_bytes
            + self.os_headroom_bytes
        )


def estimate_model_payload_bytes(
    *,
    num_parameters: int,
    bits_per_weight: float,
    metadata_bytes: int = 0,
    scales_bytes: int = 0,
    padding_bytes: int = 0,
    staging_bytes: int = 0,
    os_headroom_bytes: int = 0,
) -> ModelPayloadEstimate:
    """Estimate ideal raw payload bytes separately from host memory overhead."""
    if type(num_parameters) is not int or num_parameters <= 0:
        raise ValueError("num_parameters must be a positive integer.")
    if not isinstance(bits_per_weight, (int, float)) or not math.isfinite(float(bits_per_weight)) or float(bits_per_weight) <= 0.0:
        raise ValueError("bits_per_weight must be finite and positive.")
    for name, value in (
        ("metadata_bytes", metadata_bytes),
        ("scales_bytes", scales_bytes),
        ("padding_bytes", padding_bytes),
        ("staging_bytes", staging_bytes),
        ("os_headroom_bytes", os_headroom_bytes),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    raw_payload_bytes = math.ceil((num_parameters * float(bits_per_weight)) / 8.0)
    return ModelPayloadEstimate(
        raw_payload_bytes=int(raw_payload_bytes),
        metadata_bytes=metadata_bytes,
        scales_bytes=scales_bytes,
        padding_bytes=padding_bytes,
        staging_bytes=staging_bytes,
        os_headroom_bytes=os_headroom_bytes,
        bits_per_weight=float(bits_per_weight),
    )


def validate_host_ram_budget(
    estimate: ModelPayloadEstimate,
    *,
    available_host_ram_bytes: int,
    packed_state_preload: str,
    require_disk_streaming_budget: bool = False,
) -> dict[str, int | str | bool]:
    """Validate host RAM fit independently of VRAM; never silently enable disk streaming."""
    if not isinstance(estimate, ModelPayloadEstimate):
        raise ValueError("estimate must be a ModelPayloadEstimate.")
    if type(available_host_ram_bytes) is not int or available_host_ram_bytes < 0:
        raise ValueError("available_host_ram_bytes must be a non-negative integer.")
    preload = str(packed_state_preload).strip().lower()
    fits_host_ram = estimate.host_required_bytes <= available_host_ram_bytes
    if require_disk_streaming_budget and preload in {"ram", "pinned"} and not fits_host_ram:
        deficit = estimate.host_required_bytes - available_host_ram_bytes
        raise ValueError(
            f"Host RAM preload exceeds available host RAM independently of VRAM "
            f"(required={estimate.host_required_bytes} B, available={available_host_ram_bytes} B, "
            f"deficit={deficit} B). Explicit disk streaming is required."
        )
    return {
        "raw_payload_bytes": estimate.raw_payload_bytes,
        "host_required_bytes": estimate.host_required_bytes,
        "available_host_ram_bytes": available_host_ram_bytes,
        "packed_state_preload": preload,
        "fits_host_ram": fits_host_ram,
        "requires_disk_streaming": not fits_host_ram,
    }


@dataclass(frozen=True)
class UnifiedHostBudget:
    """Single-source host RAM breakdown with each reservation deducted exactly once."""

    total_host_budget_bytes: int
    staging_budget_bytes: int = 0
    io_reserved_bytes: int = 0
    warm_reserved_bytes: int = 0
    dataset_resident_bytes: int = 0
    pending_snapshot_bytes: int = 0
    input_host_bytes: int = 0
    replay_host_bytes: int = 0
    dma_double_buffer_bytes: int = 0
    available_bytes: int = 0

    @property
    def total_reserved_bytes(self) -> int:
        return (
            self.staging_budget_bytes
            + self.io_reserved_bytes
            + self.warm_reserved_bytes
            + self.dataset_resident_bytes
            + self.pending_snapshot_bytes
            + self.input_host_bytes
            + self.replay_host_bytes
            + self.dma_double_buffer_bytes
        )


def resolve_unified_host_budget(
    *,
    total_host_budget_bytes: int,
    staging_budget_bytes: int = 0,
    io_reserved_bytes: int = 0,
    warm_reserved_bytes: int = 0,
    dataset_resident_bytes: int = 0,
    pending_snapshot_bytes: int = 0,
    input_host_bytes: int = 0,
    replay_host_bytes: int = 0,
    dma_double_buffer_bytes: int = 0,
    mandatory_first_anchor_bytes: int = 0,
) -> UnifiedHostBudget:
    """Compute available host RAM for boundary + weight residency without double-counting."""
    values = {
        "total_host_budget_bytes": total_host_budget_bytes,
        "staging_budget_bytes": staging_budget_bytes,
        "io_reserved_bytes": io_reserved_bytes,
        "warm_reserved_bytes": warm_reserved_bytes,
        "dataset_resident_bytes": dataset_resident_bytes,
        "pending_snapshot_bytes": pending_snapshot_bytes,
        "input_host_bytes": input_host_bytes,
        "replay_host_bytes": replay_host_bytes,
        "dma_double_buffer_bytes": dma_double_buffer_bytes,
        "mandatory_first_anchor_bytes": mandatory_first_anchor_bytes,
    }
    for name, raw in values.items():
        if type(raw) is not int or raw < 0:
            raise ValueError(f"{name} must be a non-negative integer.")
    reserved = (
        staging_budget_bytes
        + io_reserved_bytes
        + warm_reserved_bytes
        + dataset_resident_bytes
        + pending_snapshot_bytes
        + input_host_bytes
        + replay_host_bytes
        + dma_double_buffer_bytes
    )
    if reserved > total_host_budget_bytes:
        raise ValueError(
            f"Unified host RAM reservations ({reserved} B) exceed total budget ({total_host_budget_bytes} B)."
        )
    available = total_host_budget_bytes - reserved
    if mandatory_first_anchor_bytes > available:
        raise ValueError(
            f"Unified host RAM budget ({available} B available) cannot fit the mandatory first boundary anchor "
            f"({mandatory_first_anchor_bytes} B)."
        )
    return UnifiedHostBudget(
        total_host_budget_bytes=total_host_budget_bytes,
        staging_budget_bytes=staging_budget_bytes,
        io_reserved_bytes=io_reserved_bytes,
        warm_reserved_bytes=warm_reserved_bytes,
        dataset_resident_bytes=dataset_resident_bytes,
        pending_snapshot_bytes=pending_snapshot_bytes,
        input_host_bytes=input_host_bytes,
        replay_host_bytes=replay_host_bytes,
        dma_double_buffer_bytes=dma_double_buffer_bytes,
        available_bytes=available,
    )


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
    unified_boundary_budget: bool = False
    boundary_reserved_bytes: int = 0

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
            deduct = int(self.staging_budget_bytes)
            if self.unified_boundary_budget:
                deduct += int(self.boundary_reserved_bytes)
            return max(0, int(self.joint_host_budget_bytes) - deduct)
        return max(0, int(self.host_budget_bytes))

    def available_host_budget_bytes(
        self,
        *,
        io_reserved_bytes: int = 0,
        warm_reserved_bytes: int = 0,
        dataset_resident_bytes: int = 0,
        pending_snapshot_bytes: int = 0,
        input_host_bytes: int = 0,
        replay_host_bytes: int = 0,
        dma_double_buffer_bytes: int = 0,
        mandatory_first_anchor_bytes: int = 0,
    ) -> UnifiedHostBudget:
        total = int(self.joint_host_budget_bytes) if self.joint_host_budget_bytes > 0 else int(self.host_budget_bytes)
        return resolve_unified_host_budget(
            total_host_budget_bytes=total,
            staging_budget_bytes=int(self.staging_budget_bytes),
            io_reserved_bytes=io_reserved_bytes,
            warm_reserved_bytes=warm_reserved_bytes,
            dataset_resident_bytes=dataset_resident_bytes,
            pending_snapshot_bytes=pending_snapshot_bytes,
            input_host_bytes=input_host_bytes,
            replay_host_bytes=replay_host_bytes,
            dma_double_buffer_bytes=dma_double_buffer_bytes,
            mandatory_first_anchor_bytes=mandatory_first_anchor_bytes,
        )

    def block_in_ram_cache(self, block_idx: int) -> bool:
        """Return whether a block may also occupy host RAM cache under exclusivity rules."""
        if self.exclusive_vram_ram and int(block_idx) in self.resident_set:
            return False
        return True


class EvictionChurnTracker:
    """Pure-Python unified host/device/staging occupancy and per-layer eviction-churn tracker."""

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
        self._layer_admissions: dict[int, int] = {}
        self._layer_evictions: dict[int, int] = {}
        self._layer_evicted_bytes: dict[int, int] = {}
        self._layer_re_admissions: dict[int, int] = {}
        self._layer_re_admitted_bytes: dict[int, int] = {}

    @staticmethod
    def _infer_layer_idx(key: object, layer_idx: int | None) -> int | None:
        if layer_idx is not None:
            return int(layer_idx)
        if isinstance(key, tuple) and key and type(key[0]) is int and key[0] >= 0:
            return key[0]
        return None

    def record_eviction(
        self,
        key: object,
        nbytes: int,
        *,
        exclusive: bool = False,
        layer_idx: int | None = None,
    ) -> None:
        size = max(0, int(nbytes))
        if exclusive:
            self.exclusive_evictions += 1
            self.exclusive_evicted_bytes += size
            return
        self.evictions += 1
        self.evicted_bytes += size
        resolved_layer = self._infer_layer_idx(key, layer_idx)
        if resolved_layer is not None:
            self._layer_evictions[resolved_layer] = self._layer_evictions.get(resolved_layer, 0) + 1
            self._layer_evicted_bytes[resolved_layer] = self._layer_evicted_bytes.get(resolved_layer, 0) + size
        if key in self._recently_evicted:
            self._recently_evicted.move_to_end(key)
        self._recently_evicted[key] = size
        while len(self._recently_evicted) > self._history_capacity:
            self._recently_evicted.popitem(last=False)

    def record_admission(
        self,
        key: object,
        nbytes: int,
        *,
        layer_idx: int | None = None,
    ) -> bool:
        size = max(0, int(nbytes))
        self.admissions += 1
        resolved_layer = self._infer_layer_idx(key, layer_idx)
        if resolved_layer is not None:
            self._layer_admissions[resolved_layer] = self._layer_admissions.get(resolved_layer, 0) + 1
        if key in self._recently_evicted:
            del self._recently_evicted[key]
            self.re_admissions += 1
            self.re_admitted_bytes += size
            if resolved_layer is not None:
                self._layer_re_admissions[resolved_layer] = self._layer_re_admissions.get(resolved_layer, 0) + 1
                self._layer_re_admitted_bytes[resolved_layer] = (
                    self._layer_re_admitted_bytes.get(resolved_layer, 0) + size
                )
            return True
        return False

    def layer_churn_score(self, layer_idx: int, *, min_admissions: int = 2) -> float:
        """Return per-layer re-admission churn rate with cold-start damping."""
        idx = int(layer_idx)
        admits = self._layer_admissions.get(idx, 0)
        if admits < max(1, int(min_admissions)):
            return 0.0
        return float(self._layer_re_admissions.get(idx, 0)) / float(admits)

    def layer_traffic_penalties(
        self,
        num_layers: int,
        *,
        previous_penalties: Sequence[float] | None = None,
        hysteresis_ratio: float = 0.15,
        min_admissions: int = 2,
        ms_per_mib: float = 1.0,
    ) -> tuple[float, ...]:
        """Compute per-layer replay cost penalties from eviction churn with cold-start & hysteresis."""
        layers_count = max(0, int(num_layers))
        if layers_count == 0:
            return ()
        hyst = max(0.0, float(hysteresis_ratio))
        scale = max(0.0, float(ms_per_mib))
        prev = tuple(float(v) for v in previous_penalties) if previous_penalties else (0.0,) * layers_count
        if len(prev) != layers_count:
            prev = (0.0,) * layers_count
        out: list[float] = []
        for idx in range(layers_count):
            admits = self._layer_admissions.get(idx, 0)
            if admits < max(1, int(min_admissions)):
                out.append(prev[idx])
                continue
            readmitted_mib = float(self._layer_re_admitted_bytes.get(idx, 0)) / float(1 << 20)
            raw = readmitted_mib * scale
            old = prev[idx]
            if old > 0.0:
                rel_delta = abs(raw - old) / old
                out.append(raw if rel_delta >= hyst else old)
            else:
                out.append(raw if raw > 0.0 else 0.0)
        return tuple(out)

    def reset(self) -> None:
        """Deterministically clear all tracked counters and per-layer attribution state."""
        self._recently_evicted.clear()
        self.admissions = 0
        self.evictions = 0
        self.evicted_bytes = 0
        self.re_admissions = 0
        self.re_admitted_bytes = 0
        self.exclusive_evictions = 0
        self.exclusive_evicted_bytes = 0
        self.host_bytes = 0
        self.device_bytes = 0
        self.staging_bytes = 0
        self._layer_admissions.clear()
        self._layer_evictions.clear()
        self._layer_evicted_bytes.clear()
        self._layer_re_admissions.clear()
        self._layer_re_admitted_bytes.clear()

    def state_dict(self) -> dict[str, object]:
        return {
            "admissions": int(self.admissions),
            "evictions": int(self.evictions),
            "evicted_bytes": int(self.evicted_bytes),
            "re_admissions": int(self.re_admissions),
            "re_admitted_bytes": int(self.re_admitted_bytes),
            "exclusive_evictions": int(self.exclusive_evictions),
            "exclusive_evicted_bytes": int(self.exclusive_evicted_bytes),
            "host_bytes": int(self.host_bytes),
            "device_bytes": int(self.device_bytes),
            "staging_bytes": int(self.staging_bytes),
            "history_capacity": int(self._history_capacity),
            "recently_evicted": list(self._recently_evicted.keys()),
            "layer_admissions": {int(k): int(v) for k, v in sorted(self._layer_admissions.items())},
            "layer_evictions": {int(k): int(v) for k, v in sorted(self._layer_evictions.items())},
            "layer_evicted_bytes": {int(k): int(v) for k, v in sorted(self._layer_evicted_bytes.items())},
            "layer_re_admissions": {int(k): int(v) for k, v in sorted(self._layer_re_admissions.items())},
            "layer_re_admitted_bytes": {int(k): int(v) for k, v in sorted(self._layer_re_admitted_bytes.items())},
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.reset()
        self.admissions = max(0, int(state.get("admissions", 0)))
        self.evictions = max(0, int(state.get("evictions", 0)))
        self.evicted_bytes = max(0, int(state.get("evicted_bytes", 0)))
        self.re_admissions = max(0, int(state.get("re_admissions", 0)))
        self.re_admitted_bytes = max(0, int(state.get("re_admitted_bytes", 0)))
        self.exclusive_evictions = max(0, int(state.get("exclusive_evictions", 0)))
        self.exclusive_evicted_bytes = max(0, int(state.get("exclusive_evicted_bytes", 0)))
        self.host_bytes = max(0, int(state.get("host_bytes", 0)))
        self.device_bytes = max(0, int(state.get("device_bytes", 0)))
        self.staging_bytes = max(0, int(state.get("staging_bytes", 0)))
        if "history_capacity" in state:
            self._history_capacity = max(1, int(state["history_capacity"]))
        raw_recent = state.get("recently_evicted", ())
        if isinstance(raw_recent, (list, tuple)):
            for key in raw_recent[-self._history_capacity:]:
                self._recently_evicted[key] = None
        for attr, key in (
            ("_layer_admissions", "layer_admissions"),
            ("_layer_evictions", "layer_evictions"),
            ("_layer_evicted_bytes", "layer_evicted_bytes"),
            ("_layer_re_admissions", "layer_re_admissions"),
            ("_layer_re_admitted_bytes", "layer_re_admitted_bytes"),
        ):
            raw = state.get(key, {})
            if isinstance(raw, Mapping):
                setattr(self, attr, {int(k): max(0, int(v)) for k, v in raw.items()})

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

    def snapshot(self) -> dict[str, object]:
        layers = sorted(
            set(self._layer_admissions) | set(self._layer_evictions) | set(self._layer_re_admissions)
        )
        per_layer = {
            idx: {
                "admissions": int(self._layer_admissions.get(idx, 0)),
                "evictions": int(self._layer_evictions.get(idx, 0)),
                "evicted_bytes": int(self._layer_evicted_bytes.get(idx, 0)),
                "re_admissions": int(self._layer_re_admissions.get(idx, 0)),
                "re_admitted_bytes": int(self._layer_re_admitted_bytes.get(idx, 0)),
                "churn_rate": float(self._layer_re_admissions.get(idx, 0))
                / float(max(1, self._layer_admissions.get(idx, 0))),
            }
            for idx in layers
        }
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
            "per_layer_churn": per_layer,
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
    unified_boundary_budget: bool = False,
    boundary_reserved_bytes: int = 0,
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
        unified_boundary_budget=bool(unified_boundary_budget),
        boundary_reserved_bytes=max(0, int(boundary_reserved_bytes)),
    )
