"""Per-branch temporal expert reuse and previous-visit residency planning.

Mechanisms: https://arxiv.org/abs/2611.36634 and
https://arxiv.org/abs/2609.33385.  CUDA reuse requires a native executor
that consumes a fixed-size device mask and skips the masked expert rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

from mirai.core.models.compressed_weights.execution.expert_device_cache import (
    ExpertDeviceCache,
    ExpertDeviceCacheKey,
    ExpertDeviceCacheValue,
)
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


@dataclass(frozen=True)
class TemporalExpertLineage:
    """Identity of one clip, layer, CFG trajectory, weight and routed layout."""

    clip: str
    model: str
    layer: str
    branch: str
    device: str
    weight_version: str
    route_identity: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.clip, self.model, self.layer, self.device, self.weight_version, self.route_identity
        )):
            raise ValueError("Temporal cache lineage fields must be non-empty strings.")
        if self.branch not in {"cond", "uncond"}:
            raise ValueError("Temporal cache requires a sequential cond or uncond branch.")


class TemporalRouteHistory:
    """Bounded host-known route counts, isolated by lineage and clip."""

    def __init__(self, *, max_layers: int, max_experts: int) -> None:
        if type(max_layers) is not int or type(max_experts) is not int or max_layers < 1 or max_experts < 1:
            raise ValueError("Temporal route history bounds must be positive.")
        self.max_layers = int(max_layers)
        self.max_experts = int(max_experts)
        self._clip = ""
        self._visits: dict[TemporalExpertLineage, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}

    def begin_clip(self, clip: str) -> None:
        if not str(clip).strip():
            raise ValueError("A non-empty clip identity is required.")
        self._clip = str(clip)
        self._visits.clear()

    def observe(self, lineage: TemporalExpertLineage, step: int, counts: tuple[int, ...]) -> None:
        if lineage.clip != self._clip:
            raise ValueError("Temporal route history clip lineage does not match.")
        if not isinstance(counts, tuple) or not counts or len(counts) > self.max_experts:
            raise ValueError("Route counts must be a bounded host tuple.")
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("Route counts must be non-negative host integers.")
        if type(step) is not int or step < 0:
            raise ValueError("Temporal step must be a non-negative integer.")
        previous = self._visits.get(lineage)
        if previous is None and len(self._visits) >= self.max_layers:
            raise MemoryError("Temporal route history exceeds its configured lineage bound.")
        if previous is not None and step <= previous[0]:
            raise ValueError("Temporal route visits must advance strictly by step.")
        older = previous[1] if previous is not None and previous[0] == step - 1 else ()
        self._visits[lineage] = (step, counts, older)

    def predict(self, *, step: int, branch: str) -> dict[TemporalExpertLineage, tuple[tuple[int, int], ...]]:
        """Predict demand from the immediately preceding visit of each layer."""
        if branch not in {"cond", "uncond"} or type(step) is not int or step < 0:
            raise ValueError("Invalid temporal prediction step or CFG branch.")
        result = {}
        for lineage, (last_step, counts, older) in self._visits.items():
            if lineage.branch != branch or last_step != step - 1:
                continue
            scores = tuple(
                (expert, count * (2 if expert < len(older) and older[expert] else 1))
                for expert, count in enumerate(counts) if count
            )
            result[lineage] = tuple(sorted(scores, key=lambda item: (-item[1], item[0])))
        return result


class TemporalWeightPrefetcher:
    """Schedule bounded, deduplicated H2D transfers through the shared cache."""

    def __init__(self, cache: ExpertDeviceCache, planner: DeviceResidencyPlanner, *,
                 reservation: str = "expert_device_cache", max_prefetch: int) -> None:
        if type(max_prefetch) is not int or max_prefetch < 1:
            raise ValueError("Temporal prefetch bound must be positive.")
        if not cache.enabled or cache.snapshot()["admission_policy"] != "oled_temporal":
            raise ValueError("Temporal prefetch requires an enabled oled_temporal expert cache.")
        self.cache = cache
        self.max_prefetch = int(max_prefetch)
        self._clip = ""
        self._weight_lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]] = {}
        planner.replace(reservation, int(cache.snapshot()["capacity_bytes"]))

    def begin_clip(self, clip: str) -> None:
        if not str(clip).strip():
            raise ValueError("A non-empty clip identity is required.")
        self.cache.clear()
        self._weight_lineage.clear()
        self._clip = str(clip)

    def schedule(
        self,
        predictions: dict[TemporalExpertLineage, tuple[tuple[int, int], ...]],
        *,
        projections: tuple[str, ...],
        key_for: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheKey],
        source: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheValue],
        stream: object,
    ) -> int:
        """Use the owning cache's physical keys so CFG branches share weights."""
        if not projections or any(not name for name in projections):
            raise ValueError("Temporal prefetch needs explicit projection identities.")
        if not self._clip or any(lineage.clip != self._clip for lineage in predictions):
            raise ValueError("Temporal prefetch clip lineage does not match.")
        self._weight_lineage = {
            key: value for key, value in self._weight_lineage.items() if self.cache.contains(key)
        }
        candidates: dict[ExpertDeviceCacheKey, tuple[int, TemporalExpertLineage, int, str]] = {}
        candidate_lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]] = {}
        for lineage, experts in predictions.items():
            for expert, score in experts:
                for projection in projections:
                    key = key_for(lineage, expert, projection)
                    identity = (lineage.model, lineage.layer, lineage.weight_version, projection)
                    known = candidate_lineage.get(key, self._weight_lineage.get(key, identity))
                    if key[1] != expert or key[2] != lineage.device or known != identity:
                        raise ValueError("Temporal prefetch physical key has incompatible weight lineage.")
                    candidate_lineage[key] = identity
                    prior = candidates.get(key)
                    if prior is None or score > prior[0]:
                        candidates[key] = (score, lineage, expert, projection)
        self.cache.set_temporal_demand({key: value[0] for key, value in candidates.items()})
        for key in candidates:
            if self.cache.contains(key):
                self._weight_lineage[key] = candidate_lineage[key]
        queued = 0
        for key, (_score, lineage, expert, projection) in sorted(
            candidates.items(), key=lambda item: -item[1][0]
        ):
            if queued >= self.max_prefetch:
                break
            if self.cache.prefetch(key, partial(source, lineage, expert, projection),
                                   device=lineage.device, stream=stream):
                queued += 1
            if self.cache.contains(key):
                self._weight_lineage[key] = candidate_lineage[key]
        return queued


__all__ = ["TemporalExpertLineage", "TemporalRouteHistory", "TemporalWeightPrefetcher"]
