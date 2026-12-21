"""Acceptance tests for offline_teacher_distill and repa_cosine (videorepa)."""

from __future__ import annotations

import pytest
import torch

from mirai.core.training.objectives.offline_distill import OfflineTeacherDistillObjective
from mirai.core.training.objectives.videorepa import (
    VideoREPAObjective,
    VideoREPAProjector,
    compute_repa_cosine_loss,
)


def test_repa_cosine_projector_shapes_and_zero_norm_safety() -> None:
    torch.manual_seed(13)
    student = torch.randn(2, 6, 8, requires_grad=True)
    teacher = torch.randn(2, 6, 12)
    teacher_zero = torch.zeros(2, 6, 12)

    proj_lin = VideoREPAProjector(student_dim=8, teacher_dim=12, hidden_dim=0)
    proj_mlp = VideoREPAProjector(student_dim=8, teacher_dim=12, hidden_dim=16)

    loss = compute_repa_cosine_loss(student_features=student, teacher_features=teacher, projector=proj_lin)
    assert torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum().item() > 0.0

    # Zero-norm teacher/student must stay finite (eps guard).
    loss_zero = compute_repa_cosine_loss(
        student_features=torch.zeros(2, 6, 8),
        teacher_features=teacher_zero,
        projector=proj_mlp,
    )
    assert torch.isfinite(loss_zero)

    # Shape mismatch fails closed (no silent interpolation).
    with pytest.raises(ValueError):
        compute_repa_cosine_loss(
            student_features=torch.randn(2, 5, 8),
            teacher_features=teacher,
            projector=proj_lin,
        )


def test_repa_cosine_objective_projector_resume_and_distill_registration() -> None:
    obj = VideoREPAObjective()
    assert obj is not None
    distill = OfflineTeacherDistillObjective()
    assert distill is not None

    proj_a = VideoREPAProjector(student_dim=8, teacher_dim=12, hidden_dim=16)
    proj_b = VideoREPAProjector(student_dim=8, teacher_dim=12, hidden_dim=16)
    proj_b.load_state_dict(proj_a.state_dict(), strict=True)
    x = torch.randn(2, 4, 8)
    assert torch.equal(proj_a(x), proj_b(x))

    # bf16 student features with fp32 projector must not raise dtype mismatch.
    x_bf16 = x.to(dtype=torch.bfloat16)
    assert torch.isfinite(proj_a(x_bf16)).all()

    # Objective state_dict/load_state_dict works (super().__init__() called).
    obj.configure_projector(student_dim=8, teacher_dim=12, hidden_dim=0)
    assert "videorepa_projector" in obj.state_dict()
    reloaded = VideoREPAObjective()
    reloaded.load_state_dict(obj.state_dict())
    assert "videorepa_projector" in reloaded.state_dict()

    # REPA term in reduce() is added uniformly, unaffected by base loss weighting.
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        training=SimpleNamespace(
            loss_weighting="min_snr_gamma",
            min_snr_gamma=5.0,
            timestep_eps=1e-5,
            loss_bucket_normalization="none",
            videorepa_weight=0.5,
        )
    )
    obj._weight = 0.5
    student = torch.randn(2, 4, 8, requires_grad=True)
    teacher = torch.randn(2, 4, 12)
    base_loss = torch.tensor([1.0, 1.0])
    inputs = SimpleNamespace(student_features=student, teacher_features=teacher, video_token_mask=None)

    class _Strat:
        def compute_per_sample_loss(self, **_kw):
            return base_loss

    terms = obj.compute_per_sample_loss(
        prediction=None, target=None, inputs=inputs, loss_fn=None, strategy=_Strat(), config=cfg
    )
    assert torch.equal(terms.per_sample_loss, base_loss)
    reduced = obj.reduce(
        per_sample_loss=terms.per_sample_loss,
        timesteps=torch.tensor([0.1, 0.9]),
        gradient_accumulation=2,
        config=cfg,
        bucket_ids=None,
    )
    expected_repa = 0.5 * compute_repa_cosine_loss(
        student_features=student, teacher_features=teacher, projector=obj._projector, reduction="none"
    ).mean()
    # Subtracting pure base reduction leaves exact uniform repa_weight * repa_mean / accum.
    base_only = VideoREPAObjective().reduce(
        per_sample_loss=base_loss,
        timesteps=torch.tensor([0.1, 0.9]),
        gradient_accumulation=2,
        config=cfg,
        bucket_ids=None,
    )
    assert torch.allclose(reduced.loss_pre_accum - base_only.loss_pre_accum, expected_repa, atol=1e-6)
    assert torch.allclose(reduced.loss - base_only.loss, expected_repa / 2.0, atol=1e-6)
