"""Velocity-Diff Transfer training objective."""

from __future__ import annotations

from typing import Any

import torch

from mirai.core.registry import register_objective
from mirai.core.training.objectives.base import TrainingObjective
from mirai.core.training.objectives.flow_loss import compute_flow_matching_loss
from mirai.core.training.objectives.velocity_diff_alignment import (
    apply_modality_mask,
    clip_delta_norm,
    compute_alpha_schedule,
)


def compute_velocity_diff_target(
    *,
    v_ref: torch.Tensor,
    dv_aligned: torch.Tensor,
    t_canonical: torch.Tensor | float,
    alpha: float,
    alpha_schedule: str = "constant",
    clip_norm: float = 0.0,
    modality_mask: str = "all",
    video_slice: slice | tuple[slice, ...] | None = None,
) -> torch.Tensor:
    """Compute detached target: ``v_ref + alpha(t) * clip(mask(dv_aligned))``."""
    if v_ref.shape != dv_aligned.shape:
        raise ValueError(
            f"velocity_diff shape mismatch: v_ref={tuple(v_ref.shape)} != dv_aligned={tuple(dv_aligned.shape)}."
        )
    if isinstance(t_canonical, torch.Tensor) and t_canonical.ndim > 0:
        if t_canonical.ndim > v_ref.ndim or t_canonical.shape != v_ref.shape[: t_canonical.ndim]:
            raise ValueError(
                "velocity_diff t_canonical shape is incompatible with v_ref: "
                f"t_canonical={tuple(t_canonical.shape)}, v_ref={tuple(v_ref.shape)}."
            )
    masked = apply_modality_mask(dv_aligned.detach().float(), modality_mask, video_slice)
    clipped = clip_delta_norm(masked, clip_norm)
    eff_alpha = compute_alpha_schedule(t_canonical, alpha, alpha_schedule)
    if isinstance(eff_alpha, torch.Tensor):
        while eff_alpha.ndim < clipped.ndim:
            eff_alpha = eff_alpha.unsqueeze(-1)
        eff_alpha = eff_alpha.to(device=clipped.device, dtype=torch.float32)
    target = v_ref.detach().float() + eff_alpha * clipped
    return target.detach().to(dtype=v_ref.dtype)


@register_objective("velocity_diff")
class VelocityDiffObjective(TrainingObjective):
    samples_noise = False
    samples_timesteps = False

    def __init__(self) -> None:
        super().__init__()
        self._alpha: float = 1.0
        self._alpha_schedule: str = "constant"
        self._clip_norm: float = 0.0
        self._modality_mask: str = "all"
        self._t_convention: str = "noise_at_1"
        self._timestep_scale: float = 1.0

    def configure(self, config: Any) -> None:
        super().configure(config)
        training = getattr(config, "training", None)
        if training is None:
            raise ValueError("velocity_diff objective requires config.training.")
        required = (
            "velocity_diff_alpha",
            "velocity_diff_alpha_schedule",
            "velocity_diff_delta_clip_norm",
            "velocity_diff_modality_mask",
        )
        missing = [name for name in required if not hasattr(training, name)]
        if missing:
            raise ValueError(
                f"velocity_diff objective missing required training fields: {missing}."
            )
        self._alpha = float(getattr(training, "velocity_diff_alpha"))
        self._alpha_schedule = str(
            getattr(training, "velocity_diff_alpha_schedule")
        ).strip().lower()
        self._clip_norm = float(
            getattr(training, "velocity_diff_delta_clip_norm")
        )
        self._modality_mask = str(
            getattr(training, "velocity_diff_modality_mask")
        ).strip().lower()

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
        _ = clean_latents, noise
        if not isinstance(prediction, dict) or "v_ref" not in prediction or "dv_aligned" not in prediction:
            raise ValueError(
                "velocity_diff requires v_ref and dv_aligned tensors."
            )
        t_conv = self._t_convention
        t_scale = self._timestep_scale
        if pipeline is not None:
            conv = None
            if hasattr(pipeline, "flow_convention"):
                conv = pipeline.flow_convention()
            else:
                provider = getattr(pipeline, "provider", None)
                if provider is not None and hasattr(provider, "flow_convention"):
                    conv = provider.flow_convention()
            if conv is not None:
                t_conv = str(getattr(conv, "t_convention", t_conv))
                t_scale = float(getattr(conv, "timestep_scale", t_scale))
        if t_scale <= 0.0:
            raise ValueError(f"Invalid flow timestep_scale: {t_scale!r}.")
        t_canon = timesteps / t_scale if t_scale != 1.0 else timesteps
        if t_conv == "noise_at_0":
            t_canon = 1.0 - t_canon
        return compute_velocity_diff_target(
            v_ref=prediction["v_ref"],
            dv_aligned=prediction["dv_aligned"],
            t_canonical=t_canon,
            alpha=self._alpha,
            alpha_schedule=self._alpha_schedule,
            clip_norm=self._clip_norm,
            modality_mask=self._modality_mask,
            video_slice=prediction.get("video_slice"),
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
            loss_weighting="uniform",
            min_snr_gamma=float(getattr(config.training, "min_snr_gamma", 0.0)),
            timestep_eps=float(getattr(config.training, "timestep_eps", 1e-5)),
            bucket_ids=bucket_ids,
            loss_bucket_normalization=getattr(
                config.training, "loss_bucket_normalization", "none"
            ),
            bucket_ema=self.bucket_statistics(),
        )
