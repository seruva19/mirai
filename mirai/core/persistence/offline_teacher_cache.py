"""Unified sharded offline teacher/reference cache built on RunManifest conventions."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as safetensors_load
from safetensors.torch import save_file as safetensors_save_file

CACHE_SCHEMA_VERSION = 1
_VALID_T_CONVENTIONS = frozenset({"noise_at_1", "noise_at_0"})


class CacheConsumerKind(str, Enum):
    DPO_PI_REF = "dpo_pi_ref"
    TEACHER_VELOCITY = "teacher_velocity"
    VIDEOREPA = "videorepa"
    VELOCITY_DIFF = "velocity_diff"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _assert_finite(tensor: torch.Tensor, *, name: str = "tensor") -> None:
    if tensor.is_floating_point() or tensor.is_complex():
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in {name}.")


def _little_endian_bytes(tensor: torch.Tensor) -> bytes:
    cpu = tensor.detach().cpu().contiguous()
    if cpu.dtype == torch.bfloat16:
        arr = cpu.view(torch.int16).numpy().astype("<i2", copy=False)
        return arr.tobytes()
    arr = cpu.numpy()
    if arr.dtype.byteorder == ">":
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return arr.tobytes()


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Platform-independent SHA-256 over (dtype, shape, little-endian bytes)."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for hashing, got {type(tensor).__name__}.")
    _assert_finite(tensor, name="tensor")
    header = _canonical_json({"dtype": str(tensor.dtype), "shape": list(tensor.shape)})
    hasher = hashlib.sha256()
    hasher.update(header.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(_little_endian_bytes(tensor))
    return hasher.hexdigest()


def compute_realization_id(
    *,
    sample_id: str,
    pair_role: str,
    timestep: float,
    eps_sha256: str,
    latent_sha256: str,
    conditioning_sha256: str,
    crop_bucket_sig: str,
) -> str:
    t = float(timestep)
    if not math.isfinite(t):
        raise ValueError(f"timestep must be finite, got {timestep!r}.")
    payload = {
        "sample_id": str(sample_id),
        "pair_role": str(pair_role),
        "timestep": t,
        "eps_sha256": str(eps_sha256),
        "latent_sha256": str(latent_sha256),
        "conditioning_sha256": str(conditioning_sha256),
        "crop_bucket_sig": str(crop_bucket_sig),
    }
    return _sha256_text(_canonical_json(payload))


def _validate_shard_name(name: str) -> None:
    if not isinstance(name, str) or not name or not name.endswith(".safetensors"):
        raise ValueError(f"Invalid shard filename {name!r}.")
    if "/" in name or "\\" in name or ".." in name or Path(name).is_absolute():
        raise ValueError(f"Path traversal or absolute path forbidden in shard name: {name!r}.")


def _normalize_extra_metadata(raw: Any) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        return tuple(sorted((str(k), str(v)) for k, v in raw.items()))
    items: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"extra_metadata entry must be a (key, value) pair, got {entry!r}.")
        items.append((str(entry[0]), str(entry[1])))
    return tuple(sorted(items))


@dataclass(frozen=True)
class CacheLineageSpec:
    consumer_kind: CacheConsumerKind
    model_snapshot_id: str
    reference_adapter_sig: str
    dataset_snapshot_id: str
    vae_weights_sha256: str
    conditioning_hash: str
    preprocessing_sig: str
    t_convention: str
    flow_shift: float
    timestep_schedule_sig: str
    scheduler_sig: str
    prediction_target_sig: str
    guidance_sig: str
    quantization_sig: str
    compute_dtype_sig: str
    feature_layer_sig: str = ""
    schema_version: int = CACHE_SCHEMA_VERSION
    extra_metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.consumer_kind, CacheConsumerKind):
            try:
                coerced = CacheConsumerKind(str(self.consumer_kind))
            except ValueError as exc:
                raise ValueError(f"Invalid consumer_kind: {self.consumer_kind!r}.") from exc
            object.__setattr__(self, "consumer_kind", coerced)
        if str(self.t_convention) not in _VALID_T_CONVENTIONS:
            raise ValueError(
                f"t_convention must be one of {sorted(_VALID_T_CONVENTIONS)}, got {self.t_convention!r}."
            )
        fs = float(self.flow_shift)
        if not math.isfinite(fs) or fs <= 0.0:
            raise ValueError(f"flow_shift must be positive and finite, got {self.flow_shift!r}.")
        object.__setattr__(self, "flow_shift", fs)
        object.__setattr__(self, "extra_metadata", _normalize_extra_metadata(self.extra_metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "consumer_kind": self.consumer_kind.value,
            "model_snapshot_id": self.model_snapshot_id,
            "reference_adapter_sig": self.reference_adapter_sig,
            "dataset_snapshot_id": self.dataset_snapshot_id,
            "vae_weights_sha256": self.vae_weights_sha256,
            "conditioning_hash": self.conditioning_hash,
            "preprocessing_sig": self.preprocessing_sig,
            "t_convention": self.t_convention,
            "flow_shift": float(self.flow_shift),
            "timestep_schedule_sig": self.timestep_schedule_sig,
            "scheduler_sig": self.scheduler_sig,
            "prediction_target_sig": self.prediction_target_sig,
            "guidance_sig": self.guidance_sig,
            "quantization_sig": self.quantization_sig,
            "compute_dtype_sig": self.compute_dtype_sig,
            "feature_layer_sig": self.feature_layer_sig,
            "extra_metadata": [[k, v] for k, v in self.extra_metadata],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CacheLineageSpec:
        if not isinstance(payload, Mapping):
            raise ValueError("CacheLineageSpec payload must be a mapping.")
        required = {
            "consumer_kind",
            "model_snapshot_id",
            "reference_adapter_sig",
            "dataset_snapshot_id",
            "vae_weights_sha256",
            "conditioning_hash",
            "preprocessing_sig",
            "t_convention",
            "flow_shift",
            "timestep_schedule_sig",
            "scheduler_sig",
            "prediction_target_sig",
            "guidance_sig",
            "quantization_sig",
            "compute_dtype_sig",
        }
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"CacheLineageSpec missing required fields: {missing}.")
        return cls(
            consumer_kind=CacheConsumerKind(str(payload["consumer_kind"])),
            model_snapshot_id=str(payload["model_snapshot_id"]),
            reference_adapter_sig=str(payload["reference_adapter_sig"]),
            dataset_snapshot_id=str(payload["dataset_snapshot_id"]),
            vae_weights_sha256=str(payload["vae_weights_sha256"]),
            conditioning_hash=str(payload["conditioning_hash"]),
            preprocessing_sig=str(payload["preprocessing_sig"]),
            t_convention=str(payload["t_convention"]),
            flow_shift=float(payload["flow_shift"]),
            timestep_schedule_sig=str(payload["timestep_schedule_sig"]),
            scheduler_sig=str(payload["scheduler_sig"]),
            prediction_target_sig=str(payload["prediction_target_sig"]),
            guidance_sig=str(payload["guidance_sig"]),
            quantization_sig=str(payload["quantization_sig"]),
            compute_dtype_sig=str(payload["compute_dtype_sig"]),
            feature_layer_sig=str(payload.get("feature_layer_sig", "")),
            schema_version=int(payload.get("schema_version", CACHE_SCHEMA_VERSION)),
            extra_metadata=_normalize_extra_metadata(payload.get("extra_metadata", ())),
        )

    def lineage_digest(self) -> str:
        return _sha256_text(_canonical_json(self.to_dict()))

    def validate_matches(self, expected: CacheLineageSpec) -> None:
        mine = self.to_dict()
        exp = expected.to_dict()
        mismatches: list[str] = []
        for field_name in sorted(set(mine) | set(exp)):
            if mine.get(field_name) != exp.get(field_name):
                mismatches.append(
                    f"{field_name} (cache={mine.get(field_name)!r} != expected={exp.get(field_name)!r})"
                )
        if mismatches:
            raise ValueError(
                "Offline cache lineage mismatch on fields: " + ", ".join(mismatches)
            )


def expected_cache_lineage(
    *,
    config: Any,
    provider: Any,
    dataset_snapshot_id: str,
    consumer_kind: CacheConsumerKind,
    conditioning_hash: str,
    preprocessing_sig: str,
    reference_adapter_sig: str = "base",
    feature_layer_sig: str = "",
    model_snapshot_id: str | None = None,
    scheduler_sig: str | None = None,
    guidance_sig: str | None = None,
) -> CacheLineageSpec:
    if provider is None:
        raise ValueError("expected_cache_lineage requires a ModelFamilyProvider.")
    conv = provider.flow_convention()
    vae_sig = provider.vae_signature()
    if conv is None or vae_sig is None:
        raise ValueError(
            "expected_cache_lineage requires provider flow_convention() and vae_signature()."
        )
    t_conv = getattr(conv, "t_convention", None)
    flow_shift = getattr(conv, "flow_shift", None)
    vae_sha = str(getattr(vae_sig, "vae_weights_sha256", "") or "").strip()
    if t_conv not in _VALID_T_CONVENTIONS or flow_shift is None or not vae_sha:
        raise ValueError(
            "Provider flow_convention()/vae_signature() must supply t_convention, flow_shift, and vae_weights_sha256."
        )
    model = getattr(config, "model", None)
    training = getattr(config, "training", None)
    inference = getattr(config, "inference", None)
    if model_snapshot_id is None:
        model_snap = str(
            getattr(model, "snapshot_id", "")
            or getattr(model, "model_path", "")
            or getattr(model, "type", "")
        ).strip()
    else:
        model_snap = str(model_snapshot_id).strip()
    if not model_snap:
        raise ValueError("Cannot derive immutable model_snapshot_id for cache lineage.")
    quant_sig = str(getattr(model, "weight_quantization", "none"))
    dtype_sig = str(getattr(training, "mixed_precision", "float32"))
    loss_sig = str(getattr(training, "loss_function", "mse"))
    eff_scheduler = (
        str(scheduler_sig)
        if scheduler_sig is not None
        else str(getattr(inference, "scheduler", "") or getattr(training, "objective", "flow_matching"))
    )
    eff_guidance = (
        str(guidance_sig)
        if guidance_sig is not None
        else f"cfg={float(getattr(inference, 'cfg_scale', 1.0))}"
    )
    return CacheLineageSpec(
        consumer_kind=consumer_kind,
        model_snapshot_id=model_snap,
        reference_adapter_sig=str(reference_adapter_sig),
        dataset_snapshot_id=str(dataset_snapshot_id),
        vae_weights_sha256=vae_sha,
        conditioning_hash=str(conditioning_hash),
        preprocessing_sig=str(preprocessing_sig),
        t_convention=str(t_conv),
        flow_shift=float(flow_shift),
        timestep_schedule_sig=str(getattr(training, "timestep_sampling", "uniform")),
        scheduler_sig=eff_scheduler,
        prediction_target_sig=loss_sig,
        guidance_sig=eff_guidance,
        quantization_sig=quant_sig,
        compute_dtype_sig=dtype_sig,
        feature_layer_sig=str(feature_layer_sig),
    )


def _compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    core = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return _sha256_text(_canonical_json(core))


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class OfflineTeacherCacheWriter:
    """Atomic sharded writer for offline teacher/reference caches."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        lineage: CacheLineageSpec,
        shard_size: int = 64,
        overwrite: bool = False,
        run_manifest_sha256: str = "",
        extension: Mapping[str, Any] | None = None,
    ) -> None:
        if int(shard_size) < 1:
            raise ValueError(f"shard_size must be >= 1, got {shard_size!r}.")
        self.output_dir = Path(output_dir)
        self.lineage = lineage
        self.shard_size = int(shard_size)
        self.overwrite = bool(overwrite)
        self.run_manifest_sha256 = str(run_manifest_sha256)
        self.extension = dict(extension) if extension is not None else None
        self._pending: list[tuple[str, str, str, float, str, dict[str, torch.Tensor], dict[str, Any]]] = []
        self._shard_idx = 0
        self._shard_sha256s: dict[str, str] = {}
        self._sample_index: dict[str, dict[str, Any]] = {}
        self._dir_checked = False
        self._finalized = False
        self._stale_shards_to_remove: list[Path] = []

    def _ensure_output_dir(self) -> None:
        if self._dir_checked:
            return
        if self.output_dir.exists():
            if any(self.output_dir.iterdir()) and not self.overwrite:
                raise ValueError(
                    f"Output cache directory '{self.output_dir}' is non-empty and overwrite=False."
                )
            if self.overwrite:
                prev_manifest_path = self.output_dir / "manifest.json"
                self._stale_shards_to_remove = []
                if prev_manifest_path.is_file():
                    try:
                        prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        prev_manifest = None
                    if (
                        isinstance(prev_manifest, dict)
                        and prev_manifest.get("schema_version") == CACHE_SCHEMA_VERSION
                        and isinstance(prev_manifest.get("shard_sha256s"), dict)
                    ):
                        for shard_name in prev_manifest["shard_sha256s"]:
                            if (
                                isinstance(shard_name, str)
                                and shard_name
                                and "/" not in shard_name
                                and "\\" not in shard_name
                                and shard_name != ".."
                                and shard_name.endswith(".safetensors")
                            ):
                                candidate = self.output_dir / shard_name
                                if candidate.is_file():
                                    self._stale_shards_to_remove.append(candidate)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._dir_checked = True

    def add_record(
        self,
        *,
        realization_id: str,
        sample_id: str,
        pair_role: str,
        timestep: float,
        eps_sha256: str,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if self._finalized:
            raise ValueError("Cannot add records to a finalized OfflineTeacherCacheWriter.")
        rid = str(realization_id)
        if not rid or rid in self._sample_index or any(item[0] == rid for item in self._pending):
            raise ValueError(f"Duplicate or empty realization_id: {realization_id!r}.")
        t = float(timestep)
        if not math.isfinite(t):
            raise ValueError(f"timestep must be finite, got {timestep!r}.")
        if not tensors:
            raise ValueError("Record tensors mapping must be non-empty.")
        validated_tensors: dict[str, torch.Tensor] = {}
        for key, value in tensors.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Record tensor '{key}' must be a torch.Tensor.")
            _assert_finite(value, name=f"record[{rid}].{key}")
            validated_tensors[str(key)] = value.detach().cpu().contiguous().clone()
        self._pending.append(
            (rid, str(sample_id), str(pair_role), t, str(eps_sha256), validated_tensors, dict(metadata or {}))
        )
        if len(self._pending) >= self.shard_size:
            self._flush_shard()

    def _flush_shard(self) -> None:
        if not self._pending:
            return
        self._ensure_output_dir()
        shard_name = f"shard_{self._shard_idx:06d}.safetensors"
        self._shard_idx += 1
        shard_path = self.output_dir / shard_name
        tmp_path = shard_path.with_suffix(".safetensors.tmp")
        flat_tensors: dict[str, torch.Tensor] = {}
        seen_ptrs: set[int] = set()
        for rid, sample_id, pair_role, timestep, eps_sha, rec_tensors, rec_meta in self._pending:
            key_map: dict[str, str] = {}
            for logical_key, tensor in rec_tensors.items():
                storage_key = f"{rid}__{logical_key}"
                ptr = tensor.untyped_storage().data_ptr()
                if ptr in seen_ptrs:
                    tensor = tensor.clone()
                    ptr = tensor.untyped_storage().data_ptr()
                seen_ptrs.add(ptr)
                flat_tensors[storage_key] = tensor
                key_map[logical_key] = storage_key
            self._sample_index[rid] = {
                "shard": shard_name,
                "keys": key_map,
                "sample_id": sample_id,
                "pair_role": pair_role,
                "eps_sha256": eps_sha,
                "timestep": timestep,
                "metadata": rec_meta,
            }
        safetensors_save_file(flat_tensors, str(tmp_path))
        raw = tmp_path.read_bytes()
        os.replace(tmp_path, shard_path)
        self._shard_sha256s[shard_name] = _sha256_bytes(raw)
        self._pending.clear()

    def finalize(self) -> Path:
        if self._finalized:
            raise ValueError("OfflineTeacherCacheWriter is already finalized.")
        self._ensure_output_dir()
        self._flush_shard()
        manifest: dict[str, Any] = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "lineage": self.lineage.to_dict(),
            "shard_sha256s": dict(self._shard_sha256s),
            "sample_index": dict(self._sample_index),
            "run_manifest_sha256": self.run_manifest_sha256,
        }
        if self.extension is not None:
            manifest["extension"] = self.extension
        manifest["manifest_sha256"] = _compute_manifest_sha256(manifest)
        manifest_path = self.output_dir / "manifest.json"
        _atomic_write_text(
            manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        if self.overwrite and self._stale_shards_to_remove:
            written = set(self._shard_sha256s.keys())
            for old_shard in self._stale_shards_to_remove:
                if old_shard.name not in written and old_shard.is_file():
                    old_shard.unlink()
            self._stale_shards_to_remove.clear()
        self._finalized = True
        return manifest_path


class OfflineTeacherCacheReader:
    """Integrity-checked, TOCTOU-free reader for offline teacher/reference caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        expected_lineage: CacheLineageSpec,
        max_open_shards: int = 4,
    ) -> None:
        if int(max_open_shards) < 1:
            raise ValueError(f"max_open_shards must be >= 1, got {max_open_shards!r}.")
        self.cache_dir = Path(cache_dir)
        self.expected_lineage = expected_lineage
        self.max_open_shards = int(max_open_shards)
        self._shard_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Offline cache manifest not found: {manifest_path}")
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to parse offline cache manifest: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Offline cache manifest must be a JSON object.")
        stored_sha = payload.get("manifest_sha256")
        computed_sha = _compute_manifest_sha256(payload)
        if not isinstance(stored_sha, str) or stored_sha != computed_sha:
            raise ValueError(
                f"Offline cache manifest_sha256 mismatch: stored={stored_sha!r}, computed={computed_sha!r}."
            )
        if int(payload.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported offline cache schema_version: {payload.get('schema_version')!r}."
            )
        cache_lineage = CacheLineageSpec.from_dict(payload["lineage"])
        cache_lineage.validate_matches(self.expected_lineage)

        shard_sha256s = payload.get("shard_sha256s")
        if not isinstance(shard_sha256s, dict):
            raise ValueError("Manifest shard_sha256s must be an object.")
        for shard_name, digest in shard_sha256s.items():
            _validate_shard_name(shard_name)
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"Invalid SHA-256 digest for shard {shard_name!r}.")
        on_disk_shards = {p.name for p in self.cache_dir.glob("*.safetensors")}
        undeclared = sorted(on_disk_shards - set(shard_sha256s))
        if undeclared:
            raise ValueError(f"Undeclared shard files in cache directory: {undeclared}.")

        sample_index = payload.get("sample_index")
        if not isinstance(sample_index, dict):
            raise ValueError("Manifest sample_index must be an object.")
        for rid, entry in sample_index.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid index entry for realization_id {rid!r}.")
            shard_name = entry.get("shard")
            _validate_shard_name(shard_name)
            if shard_name not in shard_sha256s:
                raise ValueError(
                    f"Index entry {rid!r} references undeclared shard {shard_name!r}."
                )
            keys = entry.get("keys")
            if not isinstance(keys, dict) or not keys:
                raise ValueError(f"Index entry {rid!r} has missing or empty keys map.")

        self._manifest = payload
        self._lineage = cache_lineage
        self._realization_ids = tuple(sample_index.keys())

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_shard_cache"] = OrderedDict()
        return state

    @property
    def manifest(self) -> dict[str, Any]:
        import copy

        return copy.deepcopy(self._manifest)

    @property
    def realization_ids(self) -> tuple[str, ...]:
        return self._realization_ids

    def _load_shard(self, shard_name: str) -> dict[str, torch.Tensor]:
        _validate_shard_name(shard_name)
        if shard_name in self._shard_cache:
            self._shard_cache.move_to_end(shard_name)
            return self._shard_cache[shard_name]
        shard_path = self.cache_dir / shard_name
        if not shard_path.is_file():
            raise ValueError(f"Offline cache shard missing on disk: {shard_path}")
        raw = shard_path.read_bytes()
        expected_sha = self._manifest["shard_sha256s"][shard_name]
        actual_sha = _sha256_bytes(raw)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Corrupt shard {shard_name!r}: expected sha256={expected_sha}, got {actual_sha}."
            )
        tensors = safetensors_load(raw)
        self._shard_cache[shard_name] = tensors
        while len(self._shard_cache) > self.max_open_shards:
            self._shard_cache.popitem(last=False)
        return tensors

    def load_record(self, realization_id: str) -> dict[str, Any]:
        index = self._manifest["sample_index"]
        if realization_id not in index:
            raise ValueError(f"Unknown realization_id in offline cache: {realization_id!r}.")
        entry = index[realization_id]
        shard = self._load_shard(entry["shard"])
        import copy

        rec_tensors: dict[str, torch.Tensor] = {}
        for logical_key, storage_key in entry["keys"].items():
            if storage_key not in shard:
                raise ValueError(
                    f"Dangling tensor key {storage_key!r} for realization_id {realization_id!r}."
                )
            tensor = shard[storage_key].clone()
            _assert_finite(tensor, name=f"cache[{realization_id}].{logical_key}")
            rec_tensors[logical_key] = tensor
        declared_eps_sha = str(entry["eps_sha256"])
        if "eps" in rec_tensors:
            actual_eps_sha = tensor_sha256(rec_tensors["eps"])
            if actual_eps_sha != declared_eps_sha:
                raise ValueError(
                    f"Stored eps tensor digest mismatch for realization_id {realization_id!r}: "
                    f"actual={actual_eps_sha!r} != declared={declared_eps_sha!r}."
                )
        return {
            "realization_id": realization_id,
            "sample_id": entry["sample_id"],
            "pair_role": entry["pair_role"],
            "timestep": float(entry["timestep"]),
            "eps_sha256": declared_eps_sha,
            "metadata": copy.deepcopy(entry.get("metadata", {})),
            "tensors": rec_tensors,
        }

    def load_by_sample(
        self,
        sample_id: str,
        *,
        pair_role: str = "",
        expected_eps_sha256: str = "",
        expected_timestep: float | None = None,
    ) -> dict[str, Any]:
        matches = [
            rid
            for rid, entry in self._manifest["sample_index"].items()
            if entry.get("sample_id") == sample_id and entry.get("pair_role", "") == pair_role
        ]
        if expected_eps_sha256:
            matches = [
                rid
                for rid in matches
                if self._manifest["sample_index"][rid].get("eps_sha256") == expected_eps_sha256
            ]
        if expected_timestep is not None:
            t_exp = float(expected_timestep)
            matches = [
                rid
                for rid in matches
                if math.isclose(
                    float(self._manifest["sample_index"][rid].get("timestep", float("nan"))),
                    t_exp,
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            ]
        if not matches:
            raise ValueError(
                f"No offline cache record found for sample_id={sample_id!r}, pair_role={pair_role!r}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous offline cache lookup for sample_id={sample_id!r}, pair_role={pair_role!r}: {len(matches)} matches."
            )
        return self.load_record(matches[0])
