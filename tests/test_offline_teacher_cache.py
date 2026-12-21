"""Acceptance tests for unified sharded offline teacher cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from mirai.core.persistence.offline_teacher_cache import (
    CacheConsumerKind,
    CacheLineageSpec,
    OfflineTeacherCacheReader,
    OfflineTeacherCacheWriter,
    compute_realization_id,
    tensor_sha256,
)


def _sample_lineage(kind: CacheConsumerKind = CacheConsumerKind.TEACHER_VELOCITY) -> CacheLineageSpec:
    return CacheLineageSpec(
        consumer_kind=kind,
        model_snapshot_id="model_snap_v1",
        reference_adapter_sig="base",
        dataset_snapshot_id="ds_snap_v1",
        vae_weights_sha256="a" * 64,
        conditioning_hash="b" * 64,
        preprocessing_sig="res=480x832,frames=17",
        t_convention="noise_at_1",
        flow_shift=3.0,
        timestep_schedule_sig="uniform",
        scheduler_sig="flow_match",
        prediction_target_sig="v_mse_mean",
        guidance_sig="cfg=1.0",
        quantization_sig="none",
        compute_dtype_sig="float32",
        feature_layer_sig="" if kind != CacheConsumerKind.VIDEOREPA else "layer=12,grid=4x4",
    )


def _recompute_manifest_sha(manifest_path: Path) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.pop("manifest_sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    payload["manifest_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_offline_cache_roundtrip_and_canonical_hashes(tmp_path: Path) -> None:
    lineage = _sample_lineage()
    z0 = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    eps = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    teacher_v = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    eps_sha = tensor_sha256(eps)
    lat_sha = tensor_sha256(z0)
    rid = compute_realization_id(
        sample_id="s001",
        pair_role="",
        timestep=0.5,
        eps_sha256=eps_sha,
        latent_sha256=lat_sha,
        conditioning_sha256="c" * 64,
        crop_bucket_sig="480x832x17",
    )

    writer = OfflineTeacherCacheWriter(tmp_path / "cache", lineage=lineage, shard_size=1)
    writer.add_record(
        realization_id=rid,
        sample_id="s001",
        pair_role="",
        timestep=0.5,
        eps_sha256=eps_sha,
        tensors={"eps": eps, "teacher_v": teacher_v},
    )
    manifest_path = writer.finalize()
    assert manifest_path.exists()

    reader = OfflineTeacherCacheReader(tmp_path / "cache", expected_lineage=lineage)
    assert reader.realization_ids == (rid,)
    rec = reader.load_record(rid)
    assert torch.equal(rec["tensors"]["teacher_v"], teacher_v)
    assert torch.equal(rec["tensors"]["eps"], eps)

    # Wrong eps hash must fail closed before returning record.
    with pytest.raises(ValueError):
        reader.load_by_sample("s001", expected_eps_sha256="0" * 64, expected_timestep=0.5)


def test_offline_cache_rejects_every_lineage_mutation_and_non_finite(tmp_path: Path) -> None:
    base = _sample_lineage()
    mutated = CacheLineageSpec(**{**base.__dict__, "flow_shift": 5.0})
    with pytest.raises(ValueError, match="flow_shift"):
        base.validate_matches(mutated)

    mutated_kind = CacheLineageSpec(**{**base.__dict__, "consumer_kind": CacheConsumerKind.DPO_PI_REF})
    with pytest.raises(ValueError, match="consumer_kind"):
        base.validate_matches(mutated_kind)

    nan_tensor = torch.tensor([1.0, float("nan")])
    with pytest.raises(ValueError):
        tensor_sha256(nan_tensor)

    writer = OfflineTeacherCacheWriter(tmp_path / "nan_cache", lineage=base)
    with pytest.raises(ValueError):
        writer.add_record(
            realization_id="r1",
            sample_id="s1",
            pair_role="",
            timestep=0.25,
            eps_sha256="d" * 64,
            tensors={"teacher_v": nan_tensor},
        )


def test_offline_cache_rejects_corrupt_shard_and_traversal_even_with_valid_manifest_hash(tmp_path: Path) -> None:
    lineage = _sample_lineage()
    cache_dir = tmp_path / "cache_sec"
    eps = torch.randn(2, 2)
    writer = OfflineTeacherCacheWriter(cache_dir, lineage=lineage)
    writer.add_record(
        realization_id="rid_ok",
        sample_id="s1",
        pair_role="",
        timestep=0.5,
        eps_sha256=tensor_sha256(eps),
        tensors={"eps": eps, "teacher_v": eps.clone()},
    )
    manifest_path = writer.finalize()

    # Corrupt shard bytes -> SHA mismatch on read.
    shards = sorted(cache_dir.glob("*.safetensors"))
    assert len(shards) == 1
    orig = shards[0].read_bytes()
    shards[0].write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    reader = OfflineTeacherCacheReader(cache_dir, expected_lineage=lineage)
    with pytest.raises(ValueError):
        reader.load_record("rid_ok")

    # Restore shard, inject path traversal AND recompute manifest_sha256 -> semantic guard catches it.
    shards[0].write_bytes(orig)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["shard_sha256s"]["../escape.safetensors"] = "0" * 64
    manifest_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _recompute_manifest_sha(manifest_path)
    with pytest.raises(ValueError):
        OfflineTeacherCacheReader(cache_dir, expected_lineage=lineage)


def test_offline_cache_overwrite_preserves_unrelated_safetensors_and_filters_by_timestep(tmp_path: Path) -> None:
    lineage = _sample_lineage()
    cache_dir = tmp_path / "cache_overwrite"
    cache_dir.mkdir(parents=True, exist_ok=True)
    unrelated = cache_dir / "other_checkpoint.safetensors"
    unrelated.write_bytes(b"keep-me")

    eps1 = torch.randn(2, 2)
    eps2 = torch.randn(2, 2)
    w1 = OfflineTeacherCacheWriter(cache_dir, lineage=lineage, shard_size=1, overwrite=True)
    w1.add_record(
        realization_id="rid_t1",
        sample_id="s_multi",
        pair_role="",
        timestep=0.25,
        eps_sha256=tensor_sha256(eps1),
        tensors={"eps": eps1, "teacher_v": eps1.clone()},
    )
    w1.add_record(
        realization_id="rid_t2",
        sample_id="s_multi",
        pair_role="",
        timestep=0.75,
        eps_sha256=tensor_sha256(eps2),
        tensors={"eps": eps2, "teacher_v": eps2.clone()},
    )
    w1.finalize()
    assert unrelated.read_bytes() == b"keep-me"

    # Overwriting with 1 shard removes stale shard_000001.safetensors but keeps unrelated file.
    w2 = OfflineTeacherCacheWriter(cache_dir, lineage=lineage, shard_size=1, overwrite=True)
    w2.add_record(
        realization_id="rid_only",
        sample_id="s_new",
        pair_role="",
        timestep=0.5,
        eps_sha256=tensor_sha256(eps1),
        tensors={"eps": eps1, "teacher_v": eps1.clone()},
    )
    w2.finalize()
    assert unrelated.read_bytes() == b"keep-me"
    assert not (cache_dir / "shard_000001.safetensors").exists()

    # Clean cache directory: multi-timestep lookup resolves uniquely when timestep/eps are specified.
    clean_dir = tmp_path / "cache_multi_t"
    w3 = OfflineTeacherCacheWriter(clean_dir, lineage=lineage, shard_size=1)
    w3.add_record(
        realization_id="rid_t1",
        sample_id="s_multi",
        pair_role="",
        timestep=0.25,
        eps_sha256=tensor_sha256(eps1),
        tensors={"eps": eps1, "teacher_v": eps1.clone()},
    )
    w3.add_record(
        realization_id="rid_t2",
        sample_id="s_multi",
        pair_role="",
        timestep=0.75,
        eps_sha256=tensor_sha256(eps2),
        tensors={"eps": eps2, "teacher_v": eps2.clone()},
    )
    w3.finalize()
    reader = OfflineTeacherCacheReader(clean_dir, expected_lineage=lineage)
    rec = reader.load_by_sample("s_multi", expected_timestep=0.75, expected_eps_sha256=tensor_sha256(eps2))
    assert rec["realization_id"] == "rid_t2"
