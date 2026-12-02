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
             representations: dict[ExpertDeviceCacheKey, str] | None = None,
             ) -> ExpertTierCostProfile:
        source = Path(path)
        if source.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("HOT/STAGE profile exceeds its metadata bound.")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if (not isinstance(payload, dict)
                or set(payload) not in ({"schema", "device_name", "capability", "entries"},
                                        {"schema", "device_name", "capability", "entries", "measurement"})
                or payload["schema"] not in {"mirai.expert_tier_cost.v1", "mirai.expert_tier_cost.v2"}
                or payload["device_name"] != device_name
                or not isinstance(payload["capability"], list)
                or any(type(value) is not int for value in payload["capability"])
                or payload["capability"] != list(capability)):
            raise ValueError("HOT/STAGE profile schema or device does not match.")
        version = payload["schema"]
        if version == "mirai.expert_tier_cost.v1" and "measurement" in payload:
            raise ValueError("Invalid HOT/STAGE v1 measurement metadata.")
        if version == "mirai.expert_tier_cost.v2":
            measurement = payload.get("measurement")
            if (not isinstance(measurement, dict)
                    or set(measurement) != {"activation_dtype", "rows", "warmup", "repeats"}
                    or measurement["activation_dtype"] != "torch.bfloat16"
                    or type(measurement["rows"]) is not int or not 1 <= measurement["rows"] <= 8192
                    or type(measurement["warmup"]) is not int or not 0 <= measurement["warmup"] <= 100
                    or type(measurement["repeats"]) is not int or not 1 <= measurement["repeats"] <= 1000):
                raise ValueError("Invalid HOT/STAGE v2 measurement metadata.")
        if representations is not None and (set(representations) != set(layout)
                or any(not isinstance(value, str) or not value for value in representations.values())):
            raise ValueError("HOT/STAGE representation identities must cover the physical layout.")
        if (version == "mirai.expert_tier_cost.v1") != (representations is None):
            raise ValueError("HOT/STAGE profile representation schema does not match loaded weights.")
        entries = payload["entries"]
        if not isinstance(entries, list) or not layout or len(entries) != len(layout) or len(entries) > 65536:
            raise ValueError("HOT/STAGE profile must cover the complete bounded physical layout.")
        costs: dict[ExpertDeviceCacheKey, ExpertTierMeasuredCost] = {}
        for row in entries:
            expected_fields = {
                "namespace", "expert", "tensors", "resident_seconds", "transfer_seconds"
            }
            if version == "mirai.expert_tier_cost.v2":
                expected_fields.add("representation")
            if not isinstance(row, dict) or set(row) != expected_fields:
                raise ValueError("Invalid HOT/STAGE profile entry.")
            if not isinstance(row["namespace"], str) or type(row["expert"]) is not int:
                raise ValueError("Invalid HOT/STAGE physical key.")
            key = (row["namespace"], row["expert"], device)
            expected = layout.get(key)
            if representations is not None and row["representation"] != representations.get(key):
                raise ValueError("HOT/STAGE profile physical representation does not match loaded weights.")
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


def measure_svd_tier_profile(layers: tuple[Any, ...], *, device: Any, rows: int,
                             warmup: int, repeats: int, max_sample_bytes: int) -> dict[str, Any]:
    """Measure pinned H2D and resident factor math for already bound expert hosts."""
    import torch

    from mirai.core.moe.storage.physical_weights import PhysicalExpertPairSource

    target = torch.device(device)
    if target.type != "cuda" or target.index is None:
        raise ValueError("Expert SVD profiling requires a concrete CUDA device.")
    if (type(rows) is not int or not 1 <= rows <= 8192 or type(warmup) is not int or not 0 <= warmup <= 100
            or type(repeats) is not int or not 1 <= repeats <= 1000
            or type(max_sample_bytes) is not int or max_sample_bytes < 1 or not layers):
        raise ValueError("Expert SVD profiling requires bounded rows, iterations and sample bytes.")
    entry_count = sum(int(layer.owner.num_experts) * len(layer.owner.expert_mlp_spec.tensor_names) for layer in layers)
    if not 0 < entry_count <= 65536:
        raise ValueError("Expert SVD profile exceeds its physical entry bound.")
    entries, seen, signatures = [], set(), []
    stream = torch.cuda.current_stream(target)
    for layer in layers:
        owner = layer.owner
        provider = owner._physical_weight_provider
        if not isinstance(provider, PhysicalExpertPairSource) or provider.representation != "svd_u_vt.v1":
            raise ValueError("Expert SVD profiling requires bound SVD physical sources.")
        namespace = owner._expert_device_cache_namespace
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("Expert SVD profiling requires bound physical cache namespaces.")
        for projection in owner.expert_mlp_spec.tensor_names:
            base = provider.physical_tensors(projection)
            if any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or not t.is_pinned() for t in base):
                raise ValueError("Expert SVD profiling requires preloaded pinned CPU factors.")
            signature = tuple((id(t), t._version, t.data_ptr()) for t in base)
            signatures.append((owner, provider, projection, signature))
            for expert in range(int(owner.num_experts)):
                key = (f"{namespace}:{projection}", expert)
                if key in seen:
                    raise ValueError("Expert SVD profiling requires unique physical cache keys.")
                seen.add(key)
                host = provider.physical_pair(projection, expert)
                layout = tuple(ExpertTierTensorLayout.from_tensor(t) for t in host)
                u, vt = host
                sample_bytes = (sum(item.bytes for item in layout) + 2 * (u.numel() + vt.numel())
                                + 2 * rows * (vt.shape[1] + vt.shape[0] + u.shape[0]))
                if sample_bytes > max_sample_bytes:
                    raise MemoryError("Expert SVD profiling sample exceeds its explicit byte bound.")
                transfer_times, resident_times = [], []
                for iteration in range(warmup + repeats):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record(stream)
                    resident = tuple(t.to(device=target, non_blocking=True) for t in host)
                    end.record(stream)
                    end.synchronize()
                    if iteration >= warmup:
                        transfer_times.append(begin.elapsed_time(end) / 1000.0)
                    del resident
                resident = tuple(t.to(device=target, non_blocking=True) for t in host)
                x = torch.zeros((rows, vt.shape[1]), device=target, dtype=torch.bfloat16)
                for iteration in range(warmup + repeats):
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record(stream)
                    with torch.autocast(device_type="cuda", enabled=False):
                        result = (x @ resident[1].to(dtype=x.dtype).T) @ resident[0].to(dtype=x.dtype).T
                    end.record(stream)
                    end.synchronize()
                    if iteration >= warmup:
                        resident_times.append(begin.elapsed_time(end) / 1000.0)
                    del result
                entries.append({"namespace": key[0], "expert": expert, "representation": provider.representation,
                                "tensors": [item.mapping() for item in layout],
                                "resident_seconds": sum(resident_times) / repeats,
                                "transfer_seconds": sum(transfer_times) / repeats})
                del resident, x
    for owner, provider, projection, signature in signatures:
        current = provider.physical_tensors(projection)
        if owner._physical_weight_provider is not provider or tuple(
            (id(t), t._version, t.data_ptr()) for t in current
        ) != signature:
            raise RuntimeError("Expert SVD source changed during profile measurement.")
    if len(entries) > 65536:
        raise ValueError("Expert SVD profile exceeds its physical entry bound.")
    return {"schema": "mirai.expert_tier_cost.v2", "device_name": torch.cuda.get_device_name(target),
            "capability": list(torch.cuda.get_device_capability(target)), "entries": entries,
            "measurement": {"activation_dtype": "torch.bfloat16", "rows": rows,
                            "warmup": warmup, "repeats": repeats}}


__all__ = ["ExpertTierCostProfile", "ExpertTierMeasuredCost", "ExpertTierTensorLayout", "measure_svd_tier_profile"]
