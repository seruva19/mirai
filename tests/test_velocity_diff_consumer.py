"""Acceptance tests for Velocity-Diff alignment, schedules, identity, and gradients."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from mirai.core.training.objectives.velocity_diff import compute_velocity_diff_target
from mirai.core.training.objectives.velocity_diff_alignment import (
    align_carrier_latent,
    align_velocity_delta,
    apply_modality_mask,
    check_vae_compatibility,
    clip_delta_norm,
    compute_alpha_schedule,
    map_flow_shift_via_snr,
    map_timestep_convention,
)
from mirai.core.training.objectives.velocity_diff_artifact import VAESignature


def _sig(*, sha: str = "e" * 64, mean: tuple[float, ...] = (0.0, 0.0), std: tuple[float, ...] = (1.0, 1.0)) -> VAESignature:
    return VAESignature(
        vae_weights_sha256=sha,
        latent_channels=2,
        spatial_stride=8,
        temporal_stride=4,
        channel_mean=mean,
        channel_std=std,
    )


def test_vae_compatibility_and_sigma_src_over_sigma_dst_jacobian() -> None:
    src = _sig(mean=(1.0, -2.0), std=(2.0, 6.0))
    dst = _sig(mean=(3.0, 4.0), std=(4.0, 3.0))
    assert check_vae_compatibility(src, src) == "exact"
    assert check_vae_compatibility(src, dst) == "affine_rescale"
    with pytest.raises(ValueError):
        check_vae_compatibility(src, _sig(sha="0" * 64))

    # z = (r - mu)/sigma => dz_dst = (sigma_src / sigma_dst) * dz_src
    dv_src = torch.ones(1, 2, 1, 1)
    dv_dst = align_velocity_delta(
        dv_src,
        src_sig=src,
        dst_sig=dst,
        src_t_conv="noise_at_1",
        dst_t_conv="noise_at_1",
        src_v_sign=1,
        dst_v_sign=1,
    )
    expected = torch.tensor([[[[0.5]], [[2.0]]]])  # 2/4 = 0.5, 6/3 = 2.0
    assert torch.allclose(dv_dst, expected, atol=1e-6)

    z_src = torch.zeros(1, 2, 1, 1)  # r = mu_src = (1, -2)
    z_dst = align_carrier_latent(z_src, src_sig=src, dst_sig=dst)
    expected_z = torch.tensor([[[[-0.5]], [[-2.0]]]])  # (1-3)/4, (-2-4)/3
    assert torch.allclose(z_dst, expected_z, atol=1e-6)


@pytest.mark.parametrize(
    ("src_conv", "dst_conv", "src_sign", "dst_sign", "expected"),
    [
        ("noise_at_1", "noise_at_1", 1, 1, 1.0),
        ("noise_at_1", "noise_at_1", 1, -1, -1.0),
        ("noise_at_1", "noise_at_0", 1, 1, -1.0),
        ("noise_at_1", "noise_at_0", 1, -1, 1.0),
    ],
)
def test_velocity_sign_truth_table_prevents_double_flip(
    src_conv: str,
    dst_conv: str,
    src_sign: int,
    dst_sign: int,
    expected: float,
) -> None:
    sig = _sig()
    dv = torch.ones(1, 2, 1, 1)
    out = align_velocity_delta(
        dv,
        src_sig=sig,
        dst_sig=sig,
        src_t_conv=src_conv,
        dst_t_conv=dst_conv,
        src_v_sign=src_sign,
        dst_v_sign=dst_sign,
    )
    assert torch.allclose(out, torch.full_like(dv, expected))


def test_flow_shift_snr_mapping_and_alpha_schedules() -> None:
    assert map_timestep_convention(0.25, "noise_at_1", "noise_at_0") == pytest.approx(0.75)
    assert map_flow_shift_via_snr(0.0, 3.0, 5.0) == pytest.approx(0.0)
    assert map_flow_shift_via_snr(1.0, 3.0, 5.0) == pytest.approx(1.0)
    assert map_flow_shift_via_snr(0.4, 3.0, 3.0) == pytest.approx(0.4, abs=1e-6)
    fwd = map_flow_shift_via_snr(0.37, 3.0, 7.0)
    inv = map_flow_shift_via_snr(fwd, 7.0, 3.0)
    assert inv == pytest.approx(0.37, abs=1e-6)

    assert compute_alpha_schedule(0.0, 2.0, "bandpass") == pytest.approx(0.0)
    assert compute_alpha_schedule(0.5, 2.0, "bandpass") == pytest.approx(2.0)
    assert compute_alpha_schedule(1.0, 2.0, "bandpass") == pytest.approx(0.0)
    assert compute_alpha_schedule(0.5, 2.0, "cosine_high_t") == pytest.approx(1.0)
    assert compute_alpha_schedule(0.25, 2.0, "linear_t") == pytest.approx(0.5)

    zero_dv = torch.zeros(2, 3)
    assert torch.isfinite(clip_delta_norm(zero_dv, 1.0)).all()
    big_dv = torch.tensor([[3.0, 4.0]])
    clipped = clip_delta_norm(big_dv, 2.5)
    assert torch.allclose(clipped.norm(dim=-1), torch.tensor([2.5]), atol=1e-6)

    av = torch.ones(2, 4)
    masked = apply_modality_mask(av, "video_only", video_slice=(slice(None), slice(0, 2)))
    assert torch.equal(masked[:, :2], torch.ones(2, 2))
    assert torch.equal(masked[:, 2:], torch.zeros(2, 2))


def test_velocity_diff_identity_and_analytical_gradient_parity() -> None:
    torch.manual_seed(23)
    base = nn.Linear(6, 4, bias=False)
    lora_a = nn.Parameter(torch.randn(2, 6))
    lora_b = nn.Parameter(torch.zeros(4, 2))
    x = torch.randn(3, 6)
    with torch.no_grad():
        v_ref = base(x)

    # 1. Identity: alpha=0, B=0 -> loss strictly 0.0, grads strictly 0.0.
    v_student = base(x) + (x @ lora_a.T) @ lora_b.T
    dv = torch.randn_like(v_ref)
    target0 = compute_velocity_diff_target(
        v_ref=v_ref, dv_aligned=dv, t_canonical=0.5, alpha=0.0, alpha_schedule="constant"
    )
    loss0 = ((v_student - target0) ** 2).mean()
    loss0.backward()
    assert loss0.item() == 0.0
    assert torch.count_nonzero(lora_a.grad).item() == 0
    assert torch.count_nonzero(lora_b.grad).item() == 0

    # 2. Analytical gradient parity: alpha > 0, dv != 0.
    lora_a.grad = None
    lora_b.grad = None
    v_student = base(x) + (x @ lora_a.T) @ lora_b.T
    alpha = 0.7
    target = compute_velocity_diff_target(
        v_ref=v_ref, dv_aligned=dv, t_canonical=0.5, alpha=alpha, alpha_schedule="bandpass"
    )
    loss = ((v_student - target) ** 2).mean()
    loss.backward()

    n = v_student.numel()
    # Closed-form dL/dB = (2/N) * (v_student - target)^T @ (x @ A^T)
    grad_v = (2.0 / n) * (v_student.detach() - target.detach())
    expected_b_grad = grad_v.T @ (x @ lora_a.detach().T)
    assert torch.count_nonzero(lora_a.grad).item() == 0  # B=0 at init
    assert lora_b.grad.abs().sum().item() > 0.0
    assert torch.allclose(lora_b.grad, expected_b_grad, atol=1e-5, rtol=1e-5)

    # Check finite math helper constant used cleanly.
    assert math.isfinite(loss.item())


def test_velocity_diff_rejects_shape_broadcast_and_bad_carrier(tmp_path: Path) -> None:
    import hashlib

    from mirai.core.persistence.offline_teacher_cache import CacheConsumerKind, CacheLineageSpec
    from mirai.core.training.objectives.velocity_diff_artifact import (
        VelocityDiffExtension,
        VelocityDiffObjectiveKind,
        VelocityDiffWriter,
    )

    with pytest.raises(ValueError, match="shape mismatch"):
        compute_velocity_diff_target(
            v_ref=torch.zeros(2, 4),
            dv_aligned=torch.ones(1, 4),
            t_canonical=0.5,
            alpha=1.0,
        )
    with pytest.raises(ValueError, match="t_canonical shape"):
        compute_velocity_diff_target(
            v_ref=torch.zeros(2, 4),
            dv_aligned=torch.ones(2, 4),
            t_canonical=torch.tensor([0.2, 0.5, 0.8]),
            alpha=1.0,
        )

    sig = VAESignature(
        vae_weights_sha256="c" * 64,
        latent_channels=2,
        spatial_stride=8,
        temporal_stride=4,
        channel_mean=(0.0, 0.0),
        channel_std=(1.0, 1.0),
    )
    lineage = CacheLineageSpec(
        consumer_kind=CacheConsumerKind.VELOCITY_DIFF,
        model_snapshot_id="m",
        reference_adapter_sig="base",
        dataset_snapshot_id="d",
        vae_weights_sha256=sig.vae_weights_sha256,
        conditioning_hash=hashlib.sha256(b"c").hexdigest(),
        preprocessing_sig="p",
        t_convention="noise_at_1",
        flow_shift=1.0,
        timestep_schedule_sig="u",
        scheduler_sig="s",
        prediction_target_sig="v",
        guidance_sig="g",
        quantization_sig="none",
        compute_dtype_sig="float32",
    )
    ext = VelocityDiffExtension(
        vae_signature=sig,
        t_convention="noise_at_1",
        v_sign=1,
        flow_shift=1.0,
        objective_kind=VelocityDiffObjectiveKind.FLOW_VELOCITY,
        carrier_source="synthetic",
        carrier_count=1,
        prompts=(("p0", "x"),),
    )
    w = VelocityDiffWriter(tmp_path / "vd_bad", lineage=lineage, extension=ext)
    with pytest.raises(ValueError, match="shapes must match"):
        w.add_carrier(
            realization_id="r1",
            sample_id="s1",
            prompt_id="p0",
            z_0=torch.zeros(1, 2, 2, 2),
            eps=torch.zeros(1, 2, 2, 2),
            t_raw=0.5,
            sigma_used=0.5,
            dv_source=torch.zeros(2, 2, 2, 2),
        )
    with pytest.raises(ValueError, match="sigma_used"):
        w.add_carrier(
            realization_id="r2",
            sample_id="s1",
            prompt_id="p0",
            z_0=torch.zeros(1, 2, 2, 2),
            eps=torch.zeros(1, 2, 2, 2),
            t_raw=0.5,
            sigma_used=float("nan"),
            dv_source=torch.zeros(1, 2, 2, 2),
        )


def test_align_velocity_delta_noise_at_0_with_flow_shift_jacobian() -> None:
    from mirai.core.training.objectives.velocity_diff_alignment import (
        align_velocity_delta,
        map_flow_shift_via_snr,
    )

    sig = VAESignature(
        vae_weights_sha256="a" * 64,
        latent_channels=4,
        channel_mean=(0.0,) * 4,
        channel_std=(1.0,) * 4,
        spatial_stride=8,
        temporal_stride=4,
        vae_name="test_vae",
    )
    dv = torch.ones(1, 4, 2, 2)
    t_src = torch.tensor([0.2])  # noise_at_0 => canonical noise_at_1 is 0.8
    s_s, s_d = 3.0, 1.0
    t_canon = 1.0 - t_src
    t_dst_canon = map_flow_shift_via_snr(t_canon, s_s, s_d)
    expected_jac = (s_d / ((1.0 + (s_d - 1.0) * t_dst_canon) ** 2)) / (
        s_s / ((1.0 + (s_s - 1.0) * t_canon) ** 2)
    )
    aligned = align_velocity_delta(
        dv,
        src_sig=sig,
        dst_sig=sig,
        src_t_conv="noise_at_0",
        dst_t_conv="noise_at_1",
        src_v_sign=1,
        dst_v_sign=1,
        t_src=t_src,
        src_shift=s_s,
        dst_shift=s_d,
    )
    assert torch.allclose(aligned, -dv * expected_jac.view(1, 1, 1, 1), atol=1e-6)


def test_velocity_diff_objective_reads_provider_flow_convention() -> None:
    from types import SimpleNamespace
    from mirai.core.models.providers import FlowConvention
    from mirai.core.training.objectives.velocity_diff import VelocityDiffObjective

    obj = VelocityDiffObjective()
    obj.configure(
        SimpleNamespace(
            training=SimpleNamespace(
                velocity_diff_alpha=1.0,
                velocity_diff_alpha_schedule="linear_t",
                velocity_diff_delta_clip_norm=0.0,
                velocity_diff_modality_mask="all",
            )
        )
    )
    pipeline = SimpleNamespace(
        provider=SimpleNamespace(
            flow_convention=lambda: FlowConvention(
                t_convention="noise_at_0",
                v_sign=1,
                flow_shift=1.0,
                timestep_scale=1000.0,
            )
        )
    )
    v_ref = torch.zeros(1, 2)
    dv = torch.ones(1, 2)
    target = obj.compute_target(
        pipeline=pipeline,
        prediction={"v_ref": v_ref, "dv_aligned": dv},
        clean_latents=v_ref,
        noise=v_ref,
        timesteps=torch.tensor([250.0]),  # t_canon = 1 - 0.25 = 0.75
    )
    assert torch.allclose(target, torch.full_like(dv, 0.75), atol=1e-6)
