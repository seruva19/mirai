"""Bounded host-side scheduling of concurrent CPU and GPU expert work.

The fused CPU roofline and transfer-prefix search follow
https://arxiv.org/abs/2611.40668. Canonical accumulation alone does not make
different CPU and GPU expert arithmetic bit-identical:
https://arxiv.org/abs/2611.27604.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


_SCHEMA = "mirai.hetero_expert_profile.v1"
_TRAINING_SCHEMA = "mirai.hetero_expert_profile.v2"
_MAX_CURVE_POINTS = 32
_MAX_EXPERTS = 65536


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}.")
    return result


def _curve(name: str, value: Any) -> tuple[tuple[int, float], ...]:
    if not isinstance(value, (list, tuple)) or not 2 <= len(value) <= _MAX_CURVE_POINTS:
        raise ValueError(f"{name} must contain 2 to {_MAX_CURVE_POINTS} points.")
    result = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or type(pair[0]) is not int:
            raise ValueError(f"{name} points must contain an integer count and a time.")
        result.append((pair[0], _number(name, pair[1])))
    if result[0] != (0, 0.0) or any(
        a[0] >= b[0] or a[1] > b[1] for a, b in zip(result, result[1:])
    ):
        raise ValueError(f"{name} must start at zero and have increasing counts and nondecreasing times.")
    return tuple(result)


def _interpolate(curve: tuple[tuple[int, float], ...], count: int) -> float:
    index = min(max(1, bisect_right(curve, (count, math.inf))), len(curve) - 1)
    x0, y0 = curve[index - 1]
    x1, y1 = curve[index]
    return y0 + (y1 - y0) * (count - x0) / (x1 - x0)


@dataclass(frozen=True)
class HeteroExpertProfile:
    """One fixed-shape calibration; seconds and bytes use SI units.

    CPU points estimate fused compute time by aggregate routed rows, excluding
    memory traffic. GPU points estimate one expert's kernel time by row count.
    Measurements should cover the intended row range; values outside it are
    linearly extrapolated. The profile is loaded once, not fitted per layer.
    """

    gpu_name: str
    cpu_name: str
    expert_format: str
    cpu_backend: str
    cpu_threads: int
    projection_shapes: tuple[tuple[int, int], ...]
    expert_bytes: int
    h2d_bytes_per_second: float
    cpu_read_bytes_per_second: float
    cpu_curve: tuple[tuple[int, float], ...]
    gpu_curve: tuple[tuple[int, float], ...]
    cpu_overhead_seconds: float
    gpu_overhead_seconds: float
    transfer_cpu_fraction: float
    protocol: str
    schema: str = _SCHEMA

    def __post_init__(self) -> None:
        if self.schema != type(self).schema:
            raise ValueError("Unsupported heterogeneous expert profile schema.")
        for name in ("gpu_name", "cpu_name", "expert_format", "protocol"):
            if (not isinstance(getattr(self, name), str) or not getattr(self, name).strip()
                    or len(getattr(self, name)) > 4096):
                raise ValueError(f"{name} must be a non-empty, bounded string.")
        if type(self.expert_bytes) is not int or self.expert_bytes <= 0:
            raise ValueError("expert_bytes must be a positive integer.")
        if self.cpu_backend not in {"torch_bf16", "avx512_fp8"}:
            raise ValueError("cpu_backend must be torch_bf16 or avx512_fp8.")
        if type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 256:
            raise ValueError("cpu_threads must be an integer in [1, 256].")
        if not isinstance(self.projection_shapes, (list, tuple)) or any(
            not isinstance(shape, (list, tuple)) for shape in self.projection_shapes
        ):
            raise ValueError("projection_shapes must contain three positive matrix shapes.")
        shapes = tuple(tuple(shape) for shape in self.projection_shapes)
        if len(shapes) != 3 or any(len(shape) != 2 or any(type(v) is not int or v <= 0 for v in shape)
                                   for shape in shapes):
            raise ValueError("projection_shapes must contain three positive matrix shapes.")
        object.__setattr__(self, "projection_shapes", shapes)
        for name in ("h2d_bytes_per_second", "cpu_read_bytes_per_second"):
            object.__setattr__(self, name, _number(name, getattr(self, name), positive=True))
        for name in ("cpu_overhead_seconds", "gpu_overhead_seconds", "transfer_cpu_fraction"):
            object.__setattr__(self, name, _number(name, getattr(self, name)))
        if self.transfer_cpu_fraction > 1:
            raise ValueError("transfer_cpu_fraction must not exceed one.")
        object.__setattr__(self, "cpu_curve", _curve("cpu_curve", self.cpu_curve))
        object.__setattr__(self, "gpu_curve", _curve("gpu_curve", self.gpu_curve))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> HeteroExpertProfile:
        if cls is HeteroExpertProfile and value.get("schema") == _TRAINING_SCHEMA:
            return TrainingExpertProfile.from_dict(value)
        fields = set(cls.__dataclass_fields__)
        if set(value) != fields:
            raise ValueError(f"Profile fields differ: missing={sorted(fields - set(value))}, "
                             f"unknown={sorted(set(value) - fields)}.")
        return cls(**dict(value))


@dataclass(frozen=True, kw_only=True)
class TrainingExpertProfile(HeteroExpertProfile):
    """Paired wall times for the complete single-expert training path."""

    schema: str = _TRAINING_SCHEMA
    training_lora_rank: int
    training_seconds: tuple[tuple[int, float, float], ...]

    def __post_init__(self):
        super().__post_init__()
        if self.cpu_backend != "torch_bf16" or self.expert_format != "fp8":
            raise ValueError("Training profiles require torch_bf16 and FP8 experts.")
        if type(self.training_lora_rank) is not int or not 0 <= self.training_lora_rank <= 256:
            raise ValueError("training_lora_rank must be an integer in [0, 256].")
        points = self.training_seconds
        if not isinstance(points, (tuple, list)) or not 1 <= len(points) <= _MAX_CURVE_POINTS:
            raise ValueError("training_seconds requires 1 to 32 paired measurements.")
        result = []
        previous = 0
        for item in points:
            if (not isinstance(item, (list, tuple)) or len(item) != 3 or type(item[0]) is not int
                    or not previous < item[0] <= 512):
                raise ValueError("training_seconds requires increasing row counts in [1, 512] and two times.")
            previous = item[0]
            result.append((previous, _number("CPU seconds", item[1], positive=True),
                           _number("GPU seconds", item[2], positive=True)))
        object.__setattr__(self, "training_seconds", tuple(result))

    def winning_rows(self):
        return {rows for rows, cpu, gpu in self.training_seconds if cpu < gpu}


def load_hetero_expert_profile(path: str | Path) -> HeteroExpertProfile:
    try:
        source = Path(path)
        if source.stat().st_size > 65536:
            raise ValueError("Heterogeneous expert profile exceeds 64 KiB.")
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load heterogeneous expert profile: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Heterogeneous expert profile must be a JSON object.")
    return HeteroExpertProfile.from_dict(payload)


@dataclass(frozen=True)
class HeteroCheckpointSource:
    layer: str
    physical_group: int
    manifest_sha256: str
    group_payload_sha256: str


def hetero_checkpoint_source(protocol: str) -> HeteroCheckpointSource | None:
    """Extract a strict checkpoint claim while retaining legacy free-text protocols."""
    claim_keys = {"physical_group", "manifest_sha256", "group_payload_sha256"}

    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate protocol key '{key}'.")
            result[key] = value
        return result

    def has_claim(value):
        if isinstance(value, dict):
            return bool(claim_keys & value.keys()) or any(has_claim(item) for item in value.values())
        if isinstance(value, list):
            return any(has_claim(item) for item in value)
        return isinstance(value, str) and "packed_checkpoint_group" in value

    stripped = protocol.strip()
    markers = {"packed_checkpoint_group", *claim_keys}
    if not stripped.startswith(("{", "[")) and not any(marker in stripped for marker in markers):
        return None
    try:
        payload = json.loads(stripped, object_pairs_hook=reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        if any(marker in stripped for marker in markers) or '"source' in stripped:
            raise ValueError("Invalid heterogeneous profile JSON protocol.") from exc
        return None
    if not isinstance(payload, dict):
        if has_claim(payload):
            raise ValueError("Checkpoint profile source must be a protocol object.")
        return None
    if claim_keys & payload.keys():
        raise ValueError("Checkpoint profile source fields must appear inside source.")
    if "source" not in payload:
        if has_claim(payload):
            raise ValueError("Checkpoint profile source is missing or ambiguous.")
        return None
    source = payload["source"]
    if not isinstance(source, dict) or not isinstance(source.get("kind"), str):
        raise ValueError("Heterogeneous profile source must declare its kind.")
    if source["kind"] == "synthetic":
        if has_claim(source) or has_claim({key: value for key, value in payload.items() if key != "source"}):
            raise ValueError("Synthetic profile contains an ambiguous checkpoint claim.")
        return None
    if source["kind"] != "packed_checkpoint_group":
        raise ValueError("Unsupported heterogeneous profile source kind.")
    if (set(source) != {"kind", "layer", *claim_keys}
            or has_claim({key: value for key, value in payload.items() if key != "source"})):
        raise ValueError("Checkpoint profile source is incomplete or ambiguous.")
    layer, group = source["layer"], source["physical_group"]
    if not isinstance(layer, str) or not layer or len(layer) > 512 or type(group) is not int or group < 0:
        raise ValueError("Checkpoint profile requires a bounded layer and nonnegative physical group.")
    for key in ("manifest_sha256", "group_payload_sha256"):
        value = source[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError(f"Checkpoint profile {key} must be a lowercase SHA-256 digest.")
    return HeteroCheckpointSource(layer, group, source["manifest_sha256"], source["group_payload_sha256"])


@dataclass(frozen=True)
class HeteroPlacement:
    cpu: tuple[int, ...]
    cached_gpu: tuple[int, ...]
    transferred_gpu: tuple[int, ...]
    predicted_seconds: float


def plan_hetero_experts(
    counts: tuple[int, ...], cached: tuple[bool, ...], profile: HeteroExpertProfile,
    *, host_ready: frozenset[int] = frozenset(),
) -> HeteroPlacement:
    """Choose a hottest-first transfer prefix in O(E log E) time and O(E) space.

    Only active resident experts are forced onto the GPU. The caller supplies
    actual device residency, not a host-cache membership approximation.
    """
    if (not isinstance(counts, tuple) or not isinstance(cached, tuple) or not counts
            or len(counts) != len(cached) or len(counts) > _MAX_EXPERTS
            or any(type(count) is not int or not 0 <= count <= (1 << 31) - 1 for count in counts)
            or any(type(value) is not bool for value in cached)):
        raise ValueError("Counts and cache state must be bounded host tuples of integers and booleans.")
    resident = tuple(i for i, count in enumerate(counts) if count and cached[i])
    pending = sorted((i for i, count in enumerate(counts) if count and not cached[i]),
                     key=lambda i: (-counts[i], i))
    forced = 0
    if isinstance(profile, TrainingExpertProfile):
        winning = profile.winning_rows()
        eligible = {i for i in pending if i in host_ready and counts[i] in winning}
        pending.sort(key=eligible.__contains__)
        forced = len(pending) - len(eligible)
    remaining = sum(counts[i] for i in pending)
    gpu_kernels = sum(_interpolate(profile.gpu_curve, counts[i]) for i in resident)
    read_time = profile.expert_bytes / profile.cpu_read_bytes_per_second
    transfer_time = profile.expert_bytes / profile.h2d_bytes_per_second
    best = math.inf
    best_prefix = 0
    for prefix in range(len(pending) + 1):
        cpu_groups = len(pending) - prefix
        cpu = 0.0 if not cpu_groups else profile.cpu_overhead_seconds + max(
            read_time * (cpu_groups + profile.transfer_cpu_fraction * prefix),
            _interpolate(profile.cpu_curve, remaining),
        )
        last_kernel = _interpolate(profile.gpu_curve, counts[pending[prefix - 1]]) if prefix else 0.0
        gpu = (profile.gpu_overhead_seconds + max(transfer_time * prefix + last_kernel, gpu_kernels)
               if resident or prefix else 0.0)
        cost = max(cpu, gpu)
        if prefix >= forced and cost < best:
            best, best_prefix = cost, prefix
        if prefix < len(pending):
            count = counts[pending[prefix]]
            remaining -= count
            gpu_kernels += _interpolate(profile.gpu_curve, count)
    return HeteroPlacement(tuple(pending[best_prefix:]), resident,
                           tuple(pending[:best_prefix]), best)


def canonical_slot_reduce(features: Any, scores: Any) -> Any:
    """Reduce [..., top-k, width] in FP32, in the original slot order."""
    import torch

    if features.ndim != scores.ndim + 1 or features.shape[:-1] != scores.shape:
        raise ValueError("Feature and score dimensions do not describe the same routed slots.")
    result = features.new_zeros((*scores.shape[:-1], features.shape[-1]), dtype=torch.float32)
    for slot in range(scores.shape[-1]):
        result = result + features[..., slot, :].float() * scores[..., slot, None].float()
    return result.to(features.dtype)
