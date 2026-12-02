"""Measured physical expert costs for bounded HOT/STAGE admission.

The two-tier residency policy adapts https://arxiv.org/abs/2609.38090;
per-byte savings ordering is motivated by https://arxiv.org/abs/2611.31869.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCacheKey


@dataclass(frozen=True)
class ExpertTierTensorLayout:
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    bytes: int

    @classmethod
    def from_tensor(cls, tensor: Any) -> ExpertTierTensorLayout:
        if not tensor.is_contiguous():
            raise ValueError("HOT/STAGE requires contiguous physical expert rows.")
        return cls(tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype),
                   int(tensor.numel()) * int(tensor.element_size()))

    def mapping(self) -> dict[str, Any]:
        return {"shape": list(self.shape), "stride": list(self.stride),
                "dtype": self.dtype, "bytes": self.bytes}

    def matches(self, value: Any) -> bool:
        return (isinstance(value, dict) and set(value) == {"shape", "stride", "dtype", "bytes"}
                and isinstance(value["shape"], list) and isinstance(value["stride"], list)
                and all(type(item) is int for item in (*value["shape"], *value["stride"]))
                and isinstance(value["dtype"], str) and type(value["bytes"]) is int
                and value == self.mapping())


@dataclass(frozen=True)
class ExpertTierMeasuredCost:
    bytes: int
    resident_seconds: float
    transfer_seconds: float


@dataclass(frozen=True)
class ExpertTierCostProfile:
    """H2D and resident timings bound to a concrete device and complete layout."""

    costs: dict[ExpertDeviceCacheKey, ExpertTierMeasuredCost]

    @classmethod
    def load(cls, path: str | Path, *, device: str, device_name: str,
             capability: tuple[int, int],
             layout: dict[ExpertDeviceCacheKey, tuple[ExpertTierTensorLayout, ExpertTierTensorLayout]],
             ) -> ExpertTierCostProfile:
        source = Path(path)
        if source.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("HOT/STAGE profile exceeds its metadata bound.")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or set(payload) != {"schema", "device_name", "capability", "entries"}
                or payload["schema"] != "mirai.expert_tier_cost.v1"
                or payload["device_name"] != device_name
                or not isinstance(payload["capability"], list)
                or any(type(value) is not int for value in payload["capability"])
                or payload["capability"] != list(capability)):
            raise ValueError("HOT/STAGE profile schema or device does not match.")
        entries = payload["entries"]
        if not isinstance(entries, list) or not layout or len(entries) != len(layout) or len(entries) > 65536:
            raise ValueError("HOT/STAGE profile must cover the complete bounded physical layout.")
        costs: dict[ExpertDeviceCacheKey, ExpertTierMeasuredCost] = {}
        for row in entries:
            if not isinstance(row, dict) or set(row) != {
                "namespace", "expert", "tensors", "resident_seconds", "transfer_seconds"
            }:
                raise ValueError("Invalid HOT/STAGE profile entry.")
            if not isinstance(row["namespace"], str) or type(row["expert"]) is not int:
                raise ValueError("Invalid HOT/STAGE physical key.")
            key = (row["namespace"], row["expert"], device)
            expected = layout.get(key)
            tensors = row["tensors"]
            if (key in costs or expected is None or not isinstance(tensors, list) or len(tensors) != 2
                    or not all(item.matches(value) for item, value in zip(expected, tensors))):
                raise ValueError("HOT/STAGE profile physical layout does not match loaded weights.")
            timings = (row["resident_seconds"], row["transfer_seconds"])
            if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in timings):
                raise ValueError("HOT/STAGE timings must be finite measured nonnegative seconds.")
            costs[key] = ExpertTierMeasuredCost(sum(item.bytes for item in expected),
                                                float(timings[0]), float(timings[1]))
        if set(costs) != set(layout):
            raise ValueError("HOT/STAGE profile is missing physical expert rows.")
        return cls(costs)

    def savings(self, demand: dict[ExpertDeviceCacheKey, int]) -> dict[ExpertDeviceCacheKey, float]:
        if any(key not in self.costs or type(count) is not int or count < 0 for key, count in demand.items()):
            raise ValueError("HOT/STAGE demand does not match the measured layout.")
        return {key: count * self.costs[key].transfer_seconds / self.costs[key].bytes
                for key, count in demand.items()}


__all__ = ["ExpertTierCostProfile", "ExpertTierMeasuredCost", "ExpertTierTensorLayout"]
