"""Cosine feature-alignment objective (repa_cosine) backed by offline teacher features.

Honest scope: implements cosine feature alignment (``repa_cosine``) between a
trainable projection of student hidden states and cached offline teacher
features. Does NOT implement Token Relation Distillation.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from mirai.core.registry import register_objective
from mirai.core.training.objectives.base import ObjectiveLossTerms, TrainingObjective
from mirai.core.training.objectives.flow_loss import compute_flow_matching_loss


class VideoREPAProjector(nn.Module):
    """Linear (hidden_dim=0) or 2-layer SiLU MLP projector for repa_cosine."""

    def __init__(self, student_dim: int, teacher_dim: int, hidden_dim: int = 0) -> None:
        super().__init__()
        self.student_dim = int(student_dim)
        self.teacher_dim = int(teacher_dim)
        self.hidden_dim = int(hidden_dim)
        if self.student_dim < 1 or self.teacher_dim < 1 or self.hidden_dim < 0:
            raise ValueError(
                f"Invalid VideoREPAProjector dimensions: student={student_dim}, "
                f"teacher={teacher_dim}, hidden={hidden_dim}."
            )
        if self.hidden_dim == 0:
            self.net: nn.Module = nn.Linear(self.student_dim, self.teacher_dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(self.student_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.teacher_dim),
            )

    def forward(self, student_features: torch.Tensor) -> torch.Tensor:
        target_dtype = next(self.parameters()).dtype
        if student_features.dtype != target_dtype:
            student_features = student_features.to(dtype=target_dtype)
        return self.net(student_features)


def compute_repa_cosine_loss(
    *,
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    projector: VideoREPAProjector,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute ``1 - cos(proj(student), teacher.detach())`` with zero-norm guard."""
    if reduction not in {"mean", "none"}:
        raise ValueError(
            f"Unsupported repa_cosine reduction {reduction!r}; expected 'mean' or 'none'."
        )
    if student_features.ndim != 3 or teacher_features.ndim != 3:
        raise ValueError(
            "repa_cosine expects 3D (B, N, D) feature tensors; "
            f"got student={tuple(student_features.shape)}, teacher={tuple(teacher_features.shape)}."
        )
    if student_features.shape[:2] != teacher_features.shape[:2]:
        raise ValueError(
            "repa_cosine token grid mismatch (no silent interpolation): "
            f"student={tuple(student_features.shape)}, teacher={tuple(teacher_features.shape)}."
        )
    teacher_d = teacher_features.detach().float()
    proj_s = projector(student_features).float()
    if proj_s.shape != teacher_d.shape:
        raise ValueError(
            f"Projected student shape {tuple(proj_s.shape)} != teacher shape {tuple(teacher_d.shape)}."
        )
    s_norm = proj_s.norm(dim=-1, keepdim=True).clamp_min(float(eps))
    t_norm = teacher_d.norm(dim=-1, keepdim=True).clamp_min(float(eps))
    cos_sim = ((proj_s / s_norm) * (teacher_d / t_norm)).sum(dim=-1)
    token_loss = 1.0 - cos_sim
    if valid_mask is not None:
        mask = valid_mask.to(device=token_loss.device, dtype=token_loss.dtype)
        if mask.shape != token_loss.shape:
            raise ValueError(
                f"valid_mask shape {tuple(mask.shape)} != token grid {tuple(token_loss.shape)}."
            )
        if reduction == "none":
            row_denom = mask.sum(dim=1)
            safe_denom = row_denom.clamp_min(1.0)
            row_loss = (token_loss * mask).sum(dim=1) / safe_denom
            return torch.where(row_denom > 0.0, row_loss, torch.zeros_like(row_loss))
        denom = mask.sum().clamp_min(1.0)
        return (token_loss * mask).sum() / denom
    if reduction == "none":
        return token_loss.mean(dim=1)
    return token_loss.mean()


@register_objective("videorepa")
class VideoREPAObjective(TrainingObjective):
    samples_noise = True
    samples_timesteps = True

    def __init__(self) -> None:
        super().__init__()
        self._projector: VideoREPAProjector | None = None
        self._weight: float = 0.0
        self._pending_repa: torch.Tensor | None = None
        self._pending_repa_weight: float = 0.0

    def configure_projector(
        self,
        *,
        student_dim: int,
        teacher_dim: int,
        hidden_dim: int = 0,
    ) -> VideoREPAProjector:
        self._projector = VideoREPAProjector(
            student_dim=student_dim,
            teacher_dim=teacher_dim,
            hidden_dim=hidden_dim,
        )
        return self._projector

    def configure(self, config: Any) -> None:
        super().configure(config)
        self._weight = float(getattr(config.training, "videorepa_weight", 0.0))

    def get_named_trainable_parameters(self) -> tuple[tuple[str, Any], ...]:
        if self._projector is None:
            return ()
        return tuple(
            (f"videorepa_projector.{name}", param)
            for name, param in self._projector.named_parameters()
            if param.requires_grad
        )

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        if self._projector is not None:
            state["videorepa_projector"] = self._projector.state_dict()
            state["videorepa_projector_topology"] = {
                "student_dim": self._projector.student_dim,
                "teacher_dim": self._projector.teacher_dim,
                "hidden_dim": self._projector.hidden_dim,
            }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        remaining = dict(state)
        proj_state = remaining.pop("videorepa_projector", None)
        topo = remaining.pop("videorepa_projector_topology", None)
        if proj_state is None and self._projector is not None:
            raise ValueError(
                "Missing videorepa_projector weights in checkpoint for active VideoREPA projector."
            )
        if proj_state is not None:
            if not isinstance(topo, dict):
                raise ValueError("Missing videorepa_projector_topology in checkpoint.")
            if self._projector is None:
                self.configure_projector(
                    student_dim=int(topo["student_dim"]),
                    teacher_dim=int(topo["teacher_dim"]),
                    hidden_dim=int(topo.get("hidden_dim", 0)),
                )
            else:
                expected = {
                    "student_dim": self._projector.student_dim,
                    "teacher_dim": self._projector.teacher_dim,
                    "hidden_dim": self._projector.hidden_dim,
                }
                if topo != expected:
                    raise ValueError(
                        f"VideoREPA projector topology mismatch: got {topo!r}, expected {expected!r}."
                    )
            assert self._projector is not None
            self._projector.load_state_dict(proj_state, strict=True)
        super().load_state_dict(remaining)

    def to(self, *, device: Any) -> None:
        if self._projector is not None:
            self._projector.to(device=device)

    def train(self, mode: bool = True) -> None:
        super().train(mode)
        if self._projector is not None:
            self._projector.train(mode)

    def corrupt(
        self,
        *,
        pipeline: Any,
        clean_latents: Any,
        noise: Any,
        timesteps: Any,
    ) -> Any:
        return pipeline.apply_noise(clean_latents, noise, timesteps)

    def compute_target(
        self,
        *,
        pipeline: Any,
        prediction: Any,
        clean_latents: Any,
        noise: Any,
        timesteps: Any,
    ) -> Any:
        _ = prediction
        return pipeline.compute_target(
            noise=noise,
            clean_latents=clean_latents,
            timesteps=timesteps,
        )

    def compute_per_sample_loss(
        self,
        *,
        prediction: Any,
        target: Any,
        inputs: Any,
        loss_fn: Any,
        strategy: Any,
        config: Any,
    ) -> ObjectiveLossTerms:
        base_loss = strategy.compute_per_sample_loss(
            prediction=prediction,
            target=target,
            inputs=inputs,
            loss_fn=loss_fn,
        )
        student_feats = getattr(inputs, "student_features", None)
        teacher_feats = getattr(inputs, "teacher_features", None)
        if student_feats is None or teacher_feats is None:
            raise ValueError(
                "videorepa requires student_features and cached teacher_features."
            )
        if self._projector is None:
            raise ValueError("VideoREPA projector must be configured before training.")
        weight = float(getattr(config.training, "videorepa_weight", self._weight))
        repa_per_sample = compute_repa_cosine_loss(
            student_features=student_feats,
            teacher_features=teacher_feats,
            projector=self._projector,
            valid_mask=getattr(inputs, "video_token_mask", None),
            reduction="none",
        )
        self._pending_repa = repa_per_sample
        self._pending_repa_weight = weight
        return ObjectiveLossTerms(
            per_sample_loss=base_loss,
            diagnostics={
                "repa_cosine_loss": float(repa_per_sample.detach().mean().item()),
                "videorepa_weight": weight,
            },
        )

    def reduce(
        self,
        *,
        per_sample_loss: Any,
        timesteps: Any,
        gradient_accumulation: int,
        config: Any,
        bucket_ids: list[str] | None,
    ) -> Any:
        from mirai.core.training.objectives.flow_loss import FlowLossResult

        pending = self._pending_repa
        weight = self._pending_repa_weight
        self._pending_repa = None
        self._pending_repa_weight = 0.0
        base = compute_flow_matching_loss(
            per_sample_loss=per_sample_loss,
            timesteps=timesteps,
            gradient_accumulation=gradient_accumulation,
            loss_weighting=str(getattr(config.training, "loss_weighting", "uniform")),
            min_snr_gamma=float(getattr(config.training, "min_snr_gamma", 0.0)),
            timestep_eps=float(getattr(config.training, "timestep_eps", 1e-5)),
            bucket_ids=bucket_ids,
            loss_bucket_normalization=getattr(
                config.training, "loss_bucket_normalization", "none"
            ),
            bucket_ema=self.bucket_statistics(),
        )
        if pending is None:
            return base
        accum = max(1, int(gradient_accumulation))
        repa_scaled = weight * pending
        repa_mean = repa_scaled.mean()
        return FlowLossResult(
            loss=base.loss + repa_mean / accum,
            loss_pre_accum=base.loss_pre_accum + repa_mean,
            per_sample_loss=base.per_sample_loss,
            per_sample_loss_normalized=base.per_sample_loss_normalized,
            loss_weights=base.loss_weights,
            weighted_loss=base.weighted_loss + repa_scaled,
            diagnostics=dict(base.diagnostics or {}),
        )
