"""Velocity-Diff artifact extension built on offline_teacher_cache."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch

from mirai.core.persistence.offline_teacher_cache import (
    CacheConsumerKind,
    CacheLineageSpec,
    OfflineTeacherCacheReader,
    OfflineTeacherCacheWriter,
    tensor_sha256,
)

VELOCITY_DIFF_SCHEMA_VERSION = 1
_VALID_T_CONVENTIONS = frozenset({"noise_at_1", "noise_at_0"})


class VelocityDiffObjectiveKind(str, Enum):
    FLOW_VELOCITY = "flow_velocity"
    DISTILLED_GRID_VELOCITY = "distilled_grid_velocity"
    DISTILLED_Z0_DELTA = "distilled_z0_delta"


@dataclass(frozen=True)
class VAESignature:
    vae_weights_sha256: str
    latent_channels: int
    spatial_stride: int
    temporal_stride: int
    channel_mean: tuple[float, ...]
    channel_std: tuple[float, ...]
    normalization_convention: str = "z=(r-mu)/sigma"
    vae_name: str = ""

    def __post_init__(self) -> None:
        if not self.vae_weights_sha256 or not isinstance(self.vae_weights_sha256, str):
            raise ValueError("VAESignature.vae_weights_sha256 must be a non-empty string.")
        c = int(self.latent_channels)
        if c < 1 or int(self.spatial_stride) < 1 or int(self.temporal_stride) < 1:
            raise ValueError(
                f"Invalid VAESignature dimensions: C={c}, spatial={self.spatial_stride}, temporal={self.temporal_stride}."
            )
        mean = tuple(float(x) for x in self.channel_mean)
        std = tuple(float(x) for x in self.channel_std)
        if len(mean) != c or len(std) != c:
            raise ValueError(
                f"channel_mean/std length must equal latent_channels={c}, got {len(mean)} and {len(std)}."
            )
        for m, s in zip(mean, std, strict=True):
            if not math.isfinite(m) or not math.isfinite(s) or s <= 0.0:
                raise ValueError(
                    f"VAESignature channel_mean must be finite and channel_std finite > 0, got mean={m}, std={s}."
                )
        object.__setattr__(self, "latent_channels", c)
        object.__setattr__(self, "spatial_stride", int(self.spatial_stride))
        object.__setattr__(self, "temporal_stride", int(self.temporal_stride))
        object.__setattr__(self, "channel_mean", mean)
        object.__setattr__(self, "channel_std", std)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vae_weights_sha256": self.vae_weights_sha256,
            "latent_channels": int(self.latent_channels),
            "spatial_stride": int(self.spatial_stride),
            "temporal_stride": int(self.temporal_stride),
            "channel_mean": [float(x) for x in self.channel_mean],
            "channel_std": [float(x) for x in self.channel_std],
            "normalization_convention": self.normalization_convention,
            "vae_name": self.vae_name,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VAESignature:
        if not isinstance(payload, Mapping):
            raise ValueError("VAESignature payload must be a mapping.")
        return cls(
            vae_weights_sha256=str(payload["vae_weights_sha256"]),
            latent_channels=int(payload["latent_channels"]),
            spatial_stride=int(payload["spatial_stride"]),
            temporal_stride=int(payload["temporal_stride"]),
            channel_mean=tuple(float(x) for x in payload["channel_mean"]),
            channel_std=tuple(float(x) for x in payload["channel_std"]),
            normalization_convention=str(
                payload.get("normalization_convention", "z=(r-mu)/sigma")
            ),
            vae_name=str(payload.get("vae_name", "")),
        )


@dataclass(frozen=True)
class VelocityDiffExtension:
    vae_signature: VAESignature
    t_convention: str
    v_sign: int
    flow_shift: float
    objective_kind: VelocityDiffObjectiveKind
    carrier_source: str
    carrier_count: int
    prompts: tuple[tuple[str, str], ...] = ()
    schema_version: int = VELOCITY_DIFF_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if str(self.t_convention) not in _VALID_T_CONVENTIONS:
            raise ValueError(
                f"t_convention must be one of {sorted(_VALID_T_CONVENTIONS)}, got {self.t_convention!r}."
            )
        if int(self.v_sign) not in {-1, 1}:
            raise ValueError(f"v_sign must be 1 or -1, got {self.v_sign!r}.")
        fs = float(self.flow_shift)
        if not math.isfinite(fs) or fs <= 0.0:
            raise ValueError(f"flow_shift must be finite and > 0, got {self.flow_shift!r}.")
        kind = self.objective_kind
        if not isinstance(kind, VelocityDiffObjectiveKind):
            kind = VelocityDiffObjectiveKind(str(kind))
        object.__setattr__(self, "v_sign", int(self.v_sign))
        object.__setattr__(self, "flow_shift", fs)
        object.__setattr__(self, "objective_kind", kind)
        object.__setattr__(self, "carrier_count", int(self.carrier_count))
        object.__setattr__(
            self,
            "prompts",
            tuple((str(pid), str(text)) for pid, text in self.prompts),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "vae_signature": self.vae_signature.to_dict(),
            "t_convention": self.t_convention,
            "v_sign": int(self.v_sign),
            "flow_shift": float(self.flow_shift),
            "objective_kind": self.objective_kind.value,
            "carrier_source": self.carrier_source,
            "carrier_count": int(self.carrier_count),
            "prompts": [[pid, text] for pid, text in self.prompts],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VelocityDiffExtension:
        if not isinstance(payload, Mapping):
            raise ValueError("VelocityDiffExtension payload must be a mapping.")
        version = int(payload.get("schema_version", -1))
        if version != VELOCITY_DIFF_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported VelocityDiffExtension schema_version {version}; "
                f"expected {VELOCITY_DIFF_SCHEMA_VERSION}."
            )
        prompts_raw = payload.get("prompts", ())
        prompts = tuple((str(entry[0]), str(entry[1])) for entry in prompts_raw)
        return cls(
            vae_signature=VAESignature.from_dict(payload["vae_signature"]),
            t_convention=str(payload["t_convention"]),
            v_sign=int(payload["v_sign"]),
            flow_shift=float(payload["flow_shift"]),
            objective_kind=VelocityDiffObjectiveKind(str(payload["objective_kind"])),
            carrier_source=str(payload["carrier_source"]),
            carrier_count=int(payload["carrier_count"]),
            prompts=prompts,
            schema_version=version,
        )


class VelocityDiffWriter:
    """Writes Velocity-Diff carrier artifacts on top of OfflineTeacherCacheWriter."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        lineage: CacheLineageSpec,
        extension: VelocityDiffExtension,
        shard_size: int = 64,
        overwrite: bool = False,
        run_manifest_sha256: str = "",
    ) -> None:
        if lineage.consumer_kind != CacheConsumerKind.VELOCITY_DIFF:
            raise ValueError(
                f"VelocityDiffWriter requires consumer_kind='velocity_diff', got {lineage.consumer_kind!r}."
            )
        self.output_dir = Path(output_dir)
        self.lineage = lineage
        self.extension = extension
        self.shard_size = int(shard_size)
        self.overwrite = bool(overwrite)
        self.run_manifest_sha256 = str(run_manifest_sha256)
        self._writer = OfflineTeacherCacheWriter(
            self.output_dir,
            lineage=lineage,
            shard_size=self.shard_size,
            overwrite=self.overwrite,
            run_manifest_sha256=self.run_manifest_sha256,
            extension=extension.to_dict(),
        )

    def add_carrier(
        self,
        *,
        realization_id: str,
        sample_id: str,
        prompt_id: str,
        z_0: torch.Tensor,
        eps: torch.Tensor,
        t_raw: float,
        sigma_used: float,
        dv_source: torch.Tensor,
    ) -> None:
        if z_0.shape != eps.shape or z_0.shape != dv_source.shape:
            raise ValueError(
                "Velocity-Diff carrier tensor shapes must match: "
                f"z_0={tuple(z_0.shape)}, eps={tuple(eps.shape)}, dv_source={tuple(dv_source.shape)}."
            )
        t_val = float(t_raw)
        sigma_val = float(sigma_used)
        if not math.isfinite(t_val):
            raise ValueError(f"Non-finite t_raw for carrier {realization_id!r}: {t_raw!r}.")
        if not math.isfinite(sigma_val):
            raise ValueError(f"Non-finite sigma_used for carrier {realization_id!r}: {sigma_used!r}.")
        eps_sha = tensor_sha256(eps)
        dv_norm = float(dv_source.detach().float().norm().item())
        if not math.isfinite(dv_norm):
            raise ValueError(f"Non-finite dv_source norm for carrier {realization_id!r}.")
        self._writer.add_record(
            realization_id=realization_id,
            sample_id=sample_id,
            pair_role="",
            timestep=t_val,
            eps_sha256=eps_sha,
            tensors={
                "z_0": z_0,
                "eps": eps,
                "dv_source": dv_source,
            },
            metadata={
                "prompt_id": str(prompt_id),
                "t_raw": t_val,
                "sigma_used": sigma_val,
                "dv_norm": dv_norm,
            },
        )

    def finalize(self) -> Path:
        return self._writer.finalize()


class VelocityDiffReader:
    """Reads and validates Velocity-Diff carrier artifacts against recipient VAE."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_lineage: CacheLineageSpec,
        recipient_vae_signature: VAESignature,
        max_open_shards: int = 4,
    ) -> None:
        from mirai.core.training.objectives.velocity_diff_alignment import (
            check_vae_compatibility,
        )

        if expected_lineage.consumer_kind != CacheConsumerKind.VELOCITY_DIFF:
            raise ValueError(
                f"VelocityDiffReader requires consumer_kind='velocity_diff', got {expected_lineage.consumer_kind!r}."
            )
        self.cache_dir = Path(cache_dir)
        self.expected_lineage = expected_lineage
        self.recipient_vae_signature = recipient_vae_signature
        self.max_open_shards = int(max_open_shards)
        self._reader = OfflineTeacherCacheReader(
            self.cache_dir,
            expected_lineage=expected_lineage,
            max_open_shards=self.max_open_shards,
        )
        raw_ext = self._reader.manifest.get("extension")
        if not isinstance(raw_ext, Mapping):
            raise ValueError("Velocity-Diff manifest is missing 'extension' payload.")
        self._extension = VelocityDiffExtension.from_dict(raw_ext)
        lineage_dict = self._reader.manifest.get("lineage", {})
        if self._extension.t_convention != lineage_dict.get("t_convention"):
            raise ValueError(
                "Velocity-Diff extension t_convention disagrees with lineage: "
                f"ext={self._extension.t_convention!r} != lineage={lineage_dict.get('t_convention')!r}."
            )
        if abs(float(self._extension.flow_shift) - float(lineage_dict.get("flow_shift", 0.0))) > 1e-6:
            raise ValueError(
                "Velocity-Diff extension flow_shift disagrees with lineage: "
                f"ext={self._extension.flow_shift!r} != lineage={lineage_dict.get('flow_shift')!r}."
            )
        if self._extension.vae_signature.vae_weights_sha256 != lineage_dict.get("vae_weights_sha256"):
            raise ValueError(
                "Velocity-Diff extension vae_weights_sha256 disagrees with lineage."
            )
        if self._extension.objective_kind != VelocityDiffObjectiveKind.FLOW_VELOCITY:
            raise ValueError(
                f"Unsupported Velocity-Diff objective_kind {self._extension.objective_kind.value!r}; "
                "This consumer accepts only 'flow_velocity'."
            )
        self.vae_compatibility = check_vae_compatibility(
            self._extension.vae_signature,
            recipient_vae_signature,
        )

    @property
    def extension(self) -> VelocityDiffExtension:
        return self._extension

    @property
    def realization_ids(self) -> tuple[str, ...]:
        return self._reader.realization_ids

    def load_carrier(self, realization_id: str) -> dict[str, Any]:
        return self._reader.load_record(realization_id)
