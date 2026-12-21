"""Offline teacher-velocity distillation objective using unified teacher cache."""

from __future__ import annotations

from typing import Any

from mirai.core.registry import register_objective
from mirai.core.training.objectives.base import TrainingObjective
from mirai.core.training.objectives.flow_loss import compute_flow_matching_loss


@register_objective("offline_teacher_distill")
class OfflineTeacherDistillObjective(TrainingObjective):
    samples_noise = False
    samples_timesteps = False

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
        _ = pipeline, clean_latents, noise, timesteps
        if isinstance(prediction, dict) and "teacher_v" in prediction:
            return prediction["teacher_v"].detach()
        raise ValueError(
            "offline_teacher_distill requires cached teacher_v target."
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
        return compute_flow_matching_loss(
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
