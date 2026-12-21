"""Acceptance tests for Velocity-Diff artifact format built on offline_teacher_cache."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mirai.core.persistence.offline_teacher_cache import (
    CacheConsumerKind,
    CacheLineageSpec,
    tensor_sha256,
)
from mirai.core.training.objectives.velocity_diff_artifact import (
    VAESignature,
    VelocityDiffExtension,
    VelocityDiffObjectiveKind,
    VelocityDiffReader,
    VelocityDiffWriter,
)


def _vae_sig(*, sha: str = "e" * 64, mean: float = 0.0, std: float = 1.0) -> VAESignature:
    return VAESignature(
        vae_weights_sha256=sha,
        latent_channels=4,
        spatial_stride=8,
        temporal_stride=4,
        channel_mean=(mean,) * 4,
        channel_std=(std,) * 4,
        vae_name="wan22_48ch",
    )


def _vd_lineage() -> CacheLineageSpec:
    return CacheLineageSpec(
        consumer_kind=CacheConsumerKind.VELOCITY_DIFF,
        model_snapshot_id="src_small_v1",
        reference_adapter_sig="base",
        dataset_snapshot_id="carriers_v1",
        vae_weights_sha256="e" * 64,
        conditioning_hash="f" * 64,
        preprocessing_sig="res=480x832,frames=17",
        t_convention="noise_at_1",
        flow_shift=3.0,
        timestep_schedule_sig="uniform",
        scheduler_sig="flow_match",
        prediction_target_sig="v_raw",
        guidance_sig="cfg=1.0",
        quantization_sig="none",
        compute_dtype_sig="float32",
    )


def test_velocity_diff_artifact_roundtrip_and_vae_mismatch_reject(tmp_path: Path) -> None:
    lineage = _vd_lineage()
    src_sig = _vae_sig()
    ext = VelocityDiffExtension(
        vae_signature=src_sig,
        t_convention="noise_at_1",
        v_sign=1,
        flow_shift=3.0,
        objective_kind=VelocityDiffObjectiveKind.FLOW_VELOCITY,
        carrier_source="synthetic",
        carrier_count=1,
        prompts=(("p0", "a red fox running through snow"),),
    )
    z0 = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    eps = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    dv = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    rid = "vd_rid_0001"

    writer = VelocityDiffWriter(tmp_path / "vd", lineage=lineage, extension=ext)
    writer.add_carrier(
        realization_id=rid,
        sample_id="c0",
        prompt_id="p0",
        z_0=z0,
        eps=eps,
        t_raw=0.5,
        sigma_used=0.75,
        dv_source=dv,
    )
    writer.finalize()

    reader = VelocityDiffReader(
        tmp_path / "vd",
        expected_lineage=lineage,
        recipient_vae_signature=src_sig,
    )
    assert reader.realization_ids == (rid,)
    assert reader.extension.prompts == (("p0", "a red fox running through snow"),)
    rec = reader.load_carrier(rid)
    assert torch.equal(rec["tensors"]["dv_source"], dv)
    assert rec["eps_sha256"] == tensor_sha256(eps)

    # Different VAE weights SHA-256 must fail closed.
    bad_sig = _vae_sig(sha="0" * 64)
    with pytest.raises(ValueError):
        VelocityDiffReader(
            tmp_path / "vd",
            expected_lineage=lineage,
            recipient_vae_signature=bad_sig,
        )
