"""Versioned hardware calibration for routed-expert transfer scheduling."""

from __future__ import annotations

import json
import hashlib
import math
import os
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "mirai.expert_transfer_profile.v1"
CHECKED_SCHEMA = "mirai.expert_transfer_profile.v2"


def _packed_layout(path: Path) -> str:
    """Hash the manifest, index or safetensors header without reading tensor data."""
    manifest = path / "manifest.json" if path.is_dir() else path
    size = manifest.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with manifest.open("rb") as stream:
        remaining = size
        if manifest.suffix != ".json":
            prefix = stream.read(8)
            remaining = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or remaining > size - 8:
                raise ValueError("Invalid packed safetensors header length.")
        if not 0 < remaining <= 100_000_000:
            raise ValueError("Invalid packed transfer metadata size.")
        while remaining:
            block = stream.read(min(remaining, 1024**2))
            if not block:
                raise ValueError("Truncated packed transfer metadata.")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _hardware_digest(device, volume_path: str | Path | None) -> str:
    import torch

    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if not uuid:
        raise ValueError("Checked expert transfer profiles require a CUDA device UUID.")
    try:
        drivers = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot verify the NVIDIA driver for the expert transfer profile.") from exc
    versions = {line.strip() for line in drivers.splitlines() if line.strip()}
    if len(versions) != 1:
        raise ValueError("Cannot determine a unique NVIDIA driver version.")
    volume = None
    if volume_path:
        path = Path(volume_path).expanduser().resolve(strict=True)
        volume = [path.stat().st_dev, getattr(os.statvfs(path), "f_fsid", None) if hasattr(os, "statvfs") else None]
        volume.append(_packed_layout(path))
    identity = [str(uuid), versions.pop(), torch.__version__, torch.version.cuda, volume]
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def _probe_h2d(device) -> float:
    """Median of five fixed-size copies, independent of the configured expert size."""
    import torch

    size = 4 * 1024**2
    with torch.cuda.device(device):
        source = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        dest = torch.empty_like(source, device=torch.device("cuda", torch.cuda.current_device()))
        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        dest.copy_(source, non_blocking=True)
        events[0].record()
        for event in events[1:]:
            dest.copy_(source, non_blocking=True)
            event.record()
        events[-1].synchronize()
        ms = statistics.median(a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True))
    return size * 1000 / (1024**3 * _finite_positive("probe latency", ms))


def _finite_positive(name: str, value: Any) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.")
    return result


@dataclass(frozen=True)
class ExpertTransferProfile:
    """Measured transfer characteristics and bounded runtime recommendations."""

    gpu_name: str
    compute_capability: str
    expert_format: str
    expert_bytes: int
    h2d_gib_per_second: float
    routed_compute_gib_per_second: float
    recommended_device_cache_gib: float
    recommended_prefetch_depth: int
    benchmark_fingerprint: str
    schema: str = SCHEMA
    hardware_digest: str = ""
    bind_volume: bool = False
    probe_gib_per_second: float = 0.0
    minimum_probe_ratio: float = 0.0

    def __post_init__(self) -> None:
        if self.schema not in (SCHEMA, CHECKED_SCHEMA):
            raise ValueError(f"Unsupported expert transfer profile schema: {self.schema!r}.")
        if self.schema == CHECKED_SCHEMA:
            if type(self.bind_volume) is not bool or not isinstance(self.hardware_digest, str) or (
                len(self.hardware_digest) != 64 or set(self.hardware_digest) - set("0123456789abcdef")
            ):
                raise ValueError("Invalid hardware_digest or bind_volume.")
            if type(self.minimum_probe_ratio) not in (int, float) or not 0 < self.minimum_probe_ratio <= 1:
                raise ValueError("minimum_probe_ratio must be in (0, 1].")
            if type(self.probe_gib_per_second) not in (int, float):
                raise ValueError("Invalid probe_gib_per_second.")
            _finite_positive("probe_gib_per_second", self.probe_gib_per_second)
        elif self.hardware_digest or self.bind_volume or self.probe_gib_per_second or self.minimum_probe_ratio:
            raise ValueError("Hardware checks require a v2 profile.")
        for name in ("gpu_name", "compute_capability", "expert_format", "benchmark_fingerprint"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must be non-empty.")
        if int(self.expert_bytes) <= 0:
            raise ValueError("expert_bytes must be > 0.")
        _finite_positive("h2d_gib_per_second", self.h2d_gib_per_second)
        _finite_positive("routed_compute_gib_per_second", self.routed_compute_gib_per_second)
        cache = float(self.recommended_device_cache_gib)
        if not math.isfinite(cache) or cache < 0.0:
            raise ValueError("recommended_device_cache_gib must be finite and >= 0.")
        depth = int(self.recommended_prefetch_depth)
        if depth < 0 or depth > 16:
            raise ValueError("recommended_prefetch_depth must be between 0 and 16.")

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self._fields(self.schema)}

    @classmethod
    def _fields(cls, schema):
        fields = set(cls.__dataclass_fields__)
        if schema != CHECKED_SCHEMA:
            fields -= {"hardware_digest", "bind_volume", "probe_gib_per_second", "minimum_probe_ratio"}
        return fields

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExpertTransferProfile":
        allowed = cls._fields(payload.get("schema"))
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown expert transfer profile fields: {sorted(unknown)}.")
        missing = allowed - set(payload)
        if missing:
            raise ValueError(f"Missing expert transfer profile fields: {sorted(missing)}.")
        return cls(**{key: payload[key] for key in allowed})


def recommend_transfer_policy(
    *, h2d_gib_per_second: float, routed_compute_gib_per_second: float,
    expert_bytes: int, working_set_experts: int, cache_budget_gib: float,
) -> tuple[float, int]:
    """Return cache allocation and lookahead sufficient to hide one transfer."""

    h2d = _finite_positive("h2d_gib_per_second", h2d_gib_per_second)
    compute = _finite_positive("routed_compute_gib_per_second", routed_compute_gib_per_second)
    size, count, budget = int(expert_bytes), int(working_set_experts), float(cache_budget_gib)
    if size <= 0 or count <= 0:
        raise ValueError("expert_bytes and working_set_experts must be > 0.")
    if not math.isfinite(budget) or budget < 0.0:
        raise ValueError("cache_budget_gib must be finite and >= 0.")
    cache_gib = min(budget, size * count / float(1024**3))
    depth = min(4, max(1, math.ceil(compute / h2d)))
    return cache_gib, depth


def build_expert_transfer_profile(
    *, gpu_name: str, compute_capability: str, expert_format: str,
    expert_bytes: int, working_set_experts: int, cache_budget_gib: float,
    h2d_gib_per_second: float, routed_compute_gib_per_second: float,
    benchmark_protocol: Mapping[str, Any],
    checked_device=None, volume_path: str | Path | None = None, minimum_probe_ratio: float = 0.0,
) -> ExpertTransferProfile:
    """Build a lineage-bound profile from an explicitly measured protocol."""

    checks = {}
    protocol = dict(benchmark_protocol)
    if checked_device is not None:
        if type(minimum_probe_ratio) not in (float, int) or not 0 < minimum_probe_ratio <= 1:
            raise ValueError("minimum_probe_ratio must be in (0, 1].")
        checks = dict(
            schema=CHECKED_SCHEMA, hardware_digest=_hardware_digest(checked_device, volume_path),
            bind_volume=bool(volume_path), minimum_probe_ratio=minimum_probe_ratio,
            probe_gib_per_second=_probe_h2d(checked_device),
        )
        protocol.update(hardware_checks=checks, expert_bytes=expert_bytes, expert_format=expert_format)
    elif volume_path or minimum_probe_ratio:
        raise ValueError("A checked_device is required for hardware checks.")
    canonical = json.dumps(
        protocol, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    fingerprint = hashlib.sha256(canonical).hexdigest()
    cache_gib, depth = recommend_transfer_policy(
        h2d_gib_per_second=h2d_gib_per_second,
        routed_compute_gib_per_second=routed_compute_gib_per_second,
        expert_bytes=expert_bytes,
        working_set_experts=working_set_experts,
        cache_budget_gib=cache_budget_gib,
    )
    # Mirai's global device cache currently owns immutable INT8 operands only.
    # Other formats can still consume the calibrated transfer lookahead, but may
    # not turn a throughput profile into an unsupported cache configuration.
    if str(expert_format).strip().lower() != "int8":
        cache_gib = 0.0
    return ExpertTransferProfile(
        gpu_name=gpu_name,
        compute_capability=compute_capability,
        expert_format=expert_format,
        expert_bytes=expert_bytes,
        h2d_gib_per_second=h2d_gib_per_second,
        routed_compute_gib_per_second=routed_compute_gib_per_second,
        recommended_device_cache_gib=cache_gib,
        recommended_prefetch_depth=depth,
        benchmark_fingerprint=fingerprint,
        **checks,
    )


def load_expert_transfer_profile(path: str | Path) -> ExpertTransferProfile:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load expert transfer profile {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Expert transfer profile root must be an object.")
    return ExpertTransferProfile.from_dict(payload)


def validate_expert_transfer_profile_identity(
    profile: ExpertTransferProfile,
    *,
    gpu_name: str,
    compute_capability: str,
    expert_format: str,
    device=None,
    volume_path: str | Path | None = None,
) -> None:
    """Fail when calibration lineage differs from the execution environment."""

    observed = {
        "gpu_name": str(gpu_name).strip(),
        "compute_capability": str(compute_capability).strip(),
        "expert_format": str(expert_format).strip().lower(),
    }
    expected = {
        "gpu_name": str(profile.gpu_name).strip(),
        "compute_capability": str(profile.compute_capability).strip(),
        "expert_format": str(profile.expert_format).strip().lower(),
    }
    mismatches = [
        f"{name}: profile={expected[name]!r}, runtime={observed[name]!r}"
        for name in expected
        if expected[name] != observed[name]
    ]
    if mismatches:
        raise ValueError(
            "Expert transfer profile does not match runtime identity ("
            + "; ".join(mismatches)
            + "). Regenerate the profile on the target GPU and expert format."
        )
    if profile.schema == CHECKED_SCHEMA:
        if device is None or (profile.bind_volume and not volume_path):
            raise ValueError("Checked transfer profile requires its CUDA device and any bound packed volume.")
        if _hardware_digest(device, volume_path if profile.bind_volume else None) != profile.hardware_digest:
            raise ValueError("Expert transfer hardware, driver, runtime, packed layout or volume changed. Regenerate the profile.")
        rate = _probe_h2d(device)
        if rate < profile.minimum_probe_ratio * profile.probe_gib_per_second:
            raise ValueError("Expert transfer H2D probe below the configured minimum. Check load or recalibrate.")


def save_expert_transfer_profile(path: str | Path, profile: ExpertTransferProfile) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(profile.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


__all__ = ["ExpertTransferProfile", "SCHEMA", "build_expert_transfer_profile", "load_expert_transfer_profile", "recommend_transfer_policy", "save_expert_transfer_profile", "validate_expert_transfer_profile_identity"]
