"""Offline Diffusion-DPO objective reading precomputed reference errors."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from mirai.core.registry import register_objective
from mirai.core.training.objectives.base import ObjectiveLossTerms, TrainingObjective
from mirai.core.training.objectives.flow_loss import compute_flow_matching_loss


def compute_diffusion_dpo_loss(
    *,
    policy_chosen_mse: torch.Tensor,
    policy_rejected_mse: torch.Tensor,
    ref_chosen_mse: torch.Tensor,
    ref_rejected_mse: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    beta_val = float(beta)
    if not math.isfinite(beta_val) or beta_val <= 0.0:
        raise ValueError(f"Diffusion-DPO beta must be finite and > 0, got {beta!r}.")
    pol_c = policy_chosen_mse.float()
    pol_r = policy_rejected_mse.float()
    ref_c = ref_chosen_mse.detach().float()
    ref_r = ref_rejected_mse.detach().float()
    if pol_c.shape != pol_r.shape or pol_c.shape != ref_c.shape or pol_c.shape != ref_r.shape:
        raise ValueError(
            "DPO MSE tensors must have matching shapes: "
            f"pol_c={tuple(pol_c.shape)}, pol_r={tuple(pol_r.shape)}, "
            f"ref_c={tuple(ref_c.shape)}, ref_r={tuple(ref_r.shape)}."
        )
    logits = -0.5 * beta_val * ((pol_c - ref_c) - (pol_r - ref_r))
    loss = -F.logsigmoid(logits)
    diagnostics = {
        "dpo_implicit_acc": float((logits.detach() > 0.0).float().mean().item()),
        "dpo_margin": float(logits.detach().mean().item()),
        # Pure loss-function contract: caller passes precomputed ref MSEs (0 forwards here).
        "dpo_ref_forwards": 0,
    }
    return loss, diagnostics


@register_objective("dpo_offline")
class DPOOfflineObjective(TrainingObjective):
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
        _ = loss_fn, strategy
        if not isinstance(prediction, tuple) or len(prediction) != 2:
            raise ValueError(
                "dpo_offline expects prediction=(chosen_pred, rejected_pred)."
            )
        if not isinstance(target, tuple) or len(target) != 2:
            raise ValueError(
                "dpo_offline expects target=(chosen_target, rejected_target)."
            )
        ref_c = getattr(inputs, "ref_chosen_mse", None)
        ref_r = getattr(inputs, "ref_rejected_mse", None)
        if ref_c is None or ref_r is None:
            raise ValueError(
                "dpo_offline requires precomputed ref_chosen_mse and ref_rejected_mse."
            )
        pred_c, pred_r = prediction
        tgt_c, tgt_r = target
        if pred_c.shape != tgt_c.shape:
            raise ValueError(
                f"dpo_offline chosen shape mismatch: pred={tuple(pred_c.shape)} != target={tuple(tgt_c.shape)}."
            )
        if pred_r.shape != tgt_r.shape:
            raise ValueError(
                f"dpo_offline rejected shape mismatch: pred={tuple(pred_r.shape)} != target={tuple(tgt_r.shape)}."
            )
        if pred_c.ndim < 1 or pred_r.ndim < 1 or pred_c.shape[0] != pred_r.shape[0]:
            raise ValueError(
                f"dpo_offline batch size mismatch: chosen={tuple(pred_c.shape)}, rejected={tuple(pred_r.shape)}."
            )
        if pred_c.ndim == 1:
            pol_c = (pred_c.float() - tgt_c.float()) ** 2
        else:
            pol_c = ((pred_c.float() - tgt_c.float()) ** 2).mean(dim=tuple(range(1, pred_c.ndim)))
        if pred_r.ndim == 1:
            pol_r = (pred_r.float() - tgt_r.float()) ** 2
        else:
            pol_r = ((pred_r.float() - tgt_r.float()) ** 2).mean(dim=tuple(range(1, pred_r.ndim)))
        beta = float(getattr(config.training, "dpo_beta", 100.0))
        dpo_loss, diagnostics = compute_diffusion_dpo_loss(
            policy_chosen_mse=pol_c,
            policy_rejected_mse=pol_r,
            ref_chosen_mse=ref_c,
            ref_rejected_mse=ref_r,
            beta=beta,
        )
        return ObjectiveLossTerms(per_sample_loss=dpo_loss, diagnostics=diagnostics)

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
            loss_bucket_normalization="none",
            bucket_ema=None,
        )
