"""Typed trainer loss assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from mirai.config.schema import TrainingConfig
from mirai.core.models.base import BasePipeline
from mirai.core.moe.monitoring.gradient_ratio import (
    measure_balance_task_gradient_ratios,
)
from mirai.core.tensors import is_torch_tensor, to_list
from mirai.core.training.objectives.flow_loss import (
    apply_noise_offset,
)
from mirai.core.training.objectives.prior import prior_preservation_loss
from mirai.core.training.objectives.sampling import (
    NoiseGenerator,
    TimestepSampler,
)
from mirai.core.training.strategies.base import TrainingInputs, TrainingStrategy


def apply_source_loss_multipliers(per_sample_loss, multipliers):
    if multipliers is None:
        return per_sample_loss
    if is_torch_tensor(per_sample_loss):
        if is_torch_tensor(multipliers):
            return per_sample_loss * multipliers
        return per_sample_loss * per_sample_loss.new_tensor(multipliers)
    if isinstance(multipliers, (int, float)):
        return [value * float(multipliers) for value in per_sample_loss]
    return [
        value * float(mult)
        for value, mult in zip(per_sample_loss, multipliers, strict=True)
    ]


@dataclass(frozen=True)
class TrainingLossResult:
    loss: Any
    loss_pre_accum: Any
    per_sample_loss: Any
    per_sample_loss_normalized: Any
    loss_weights: Any
    weighted_loss: Any
    timesteps: Any
    prior_loss: Any = None
    auxiliary_losses: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None

    def raw_metrics(self) -> dict[str, Any]:
        return {
            "loss_pre_accum": self.loss_pre_accum,
            "per_sample_loss": self.per_sample_loss,
            "per_sample_loss_normalized": self.per_sample_loss_normalized,
            "loss_weights": self.loss_weights,
            "weighted_loss": self.weighted_loss,
            "timesteps": self.timesteps,
            "prior_loss": self.prior_loss,
            "auxiliary_losses": dict(self.auxiliary_losses or {}),
            "diagnostics": dict(self.diagnostics or {}),
        }


def bucket_ids_from_batch(batch: dict[str, Any]) -> list[str] | None:
    raw_bucket_ids = batch.get("bucket_ids")
    if raw_bucket_ids is None:
        raw_bucket_ids = batch.get("bucket_id")
    if raw_bucket_ids is None:
        return None
    if is_torch_tensor(raw_bucket_ids):
        return [str(v) for v in to_list(raw_bucket_ids)]
    if isinstance(raw_bucket_ids, list):
        return [str(v) for v in raw_bucket_ids]
    return [str(raw_bucket_ids)]


def evaluate_prepared_task_loss(
    *,
    config: TrainingConfig,
    batch: dict[str, Any],
    pipeline: BasePipeline,
    strategy: TrainingStrategy,
    objective: Any,
    loss_fn: Callable[[Any, Any], Any],
    inputs: TrainingInputs,
    prediction: Any,
) -> TrainingLossResult:
    """Evaluate only the configured task objective for replayed model inputs.

    Calibration procedures use this seam when teacher and candidate forwards must
    share the exact same corruption, timestep, and conditioning. Pipeline
    auxiliary losses are deliberately excluded because they are not part of the
    source task-preservation objective.
    """

    objective_timesteps = (
        inputs.timestep
        if inputs.objective_timestep is None
        else inputs.objective_timestep
    )
    loss_timesteps = objective.resolve_loss_timesteps(
        prediction=prediction,
        default_timesteps=objective_timesteps,
    )
    if is_torch_tensor(prediction) and is_torch_tensor(loss_timesteps):
        loss_timesteps = loss_timesteps.to(device=prediction.device)
    target = objective.compute_target(
        pipeline=pipeline,
        prediction=prediction,
        clean_latents=inputs.clean_latents,
        noise=inputs.noise,
        timesteps=loss_timesteps,
    )
    objective_loss = objective.compute_per_sample_loss(
        prediction=prediction,
        target=target,
        inputs=inputs,
        loss_fn=loss_fn,
        strategy=strategy,
        config=config,
    )
    per_sample_loss = apply_source_loss_multipliers(
        objective_loss.per_sample_loss,
        batch.get("source_loss_multiplier"),
    )
    reduced = objective.reduce(
        per_sample_loss=per_sample_loss,
        timesteps=loss_timesteps,
        gradient_accumulation=1,
        config=config,
        bucket_ids=bucket_ids_from_batch(batch),
    )
    diagnostics = dict(objective_loss.diagnostics)
    diagnostics.update(dict(reduced.diagnostics or {}))
    return TrainingLossResult(
        loss=reduced.loss,
        loss_pre_accum=reduced.loss_pre_accum,
        per_sample_loss=reduced.per_sample_loss,
        per_sample_loss_normalized=reduced.per_sample_loss_normalized,
        loss_weights=reduced.loss_weights,
        weighted_loss=reduced.weighted_loss,
        timesteps=loss_timesteps,
        diagnostics=diagnostics,
    )


def compute_training_loss(
    *,
    config: TrainingConfig,
    batch: dict[str, Any],
    pipeline: BasePipeline,
    strategy: TrainingStrategy,
    objective: Any,
    loss_fn: Callable[[Any, Any], Any],
    timestep_sampler: TimestepSampler,
    noise_generator: NoiseGenerator,
    predict: Callable[[TrainingInputs], Any],
    strategy_prepare_accepts_training: bool,
    strategy_prepare_accepts_objective: bool = False,
    training: bool = True,
    gradient_accumulation: int | None = None,
    prediction_auxiliary_losses: Callable[..., Mapping[str, Any]] | None = None,
    prepared_loss: Callable[..., TrainingLossResult | None] | None = None,
) -> TrainingLossResult:
    prepare_kwargs: dict[str, Any] = {
        "batch": batch,
        "pipeline": pipeline,
        "timestep_sampler": timestep_sampler,
        "noise_generator": noise_generator,
    }
    if strategy_prepare_accepts_training:
        prepare_kwargs["training"] = bool(training)
    if strategy_prepare_accepts_objective:
        prepare_kwargs["objective"] = objective
    replay = getattr(objective, "replay", None)
    def prepare_one(part):
        prepare_kwargs["batch"] = part
        inputs = (strategy.prepare_inputs(**prepare_kwargs) if replay is None
                  else replay.prepare(part, pipeline))
        objective_timesteps = (
            inputs.timestep
            if inputs.objective_timestep is None
            else inputs.objective_timestep
        )
        if float(config.training.noise_offset) != 0.0:
            inputs.noise = apply_noise_offset(
                inputs.noise,
                float(config.training.noise_offset),
            )
            inputs.noisy_latents = objective.corrupt(
                pipeline=pipeline,
                clean_latents=inputs.clean_latents,
                noise=inputs.noise,
                timesteps=objective_timesteps,
            )
        return inputs

    window = False
    if training and getattr(config.training, "expert_major_grad_accum", False):
        from mirai.core.training.runtime.expert_major_accum import ExpertWindow

        window = isinstance(batch, ExpertWindow) and len(batch.parts) > 1
    if window:
        if replay is not None:
            raise ValueError("expert_major_grad_accum does not support objective replay")
        inputs = batch.prepare(prepare_one)
    else:
        inputs = prepare_one(batch)
    objective_timesteps = inputs.timestep if inputs.objective_timestep is None else inputs.objective_timestep
    accumulation = (
        config.training.gradient_accumulation
        if gradient_accumulation is None
        else int(gradient_accumulation)
    )
    regularization = str(batch.get("source_type", "")).strip().lower() == "regularization"
    if training and not regularization and prepared_loss is not None:
        override = prepared_loss(
            pipeline=pipeline, inputs=inputs,
            gradient_accumulation=max(int(accumulation), 1),
        )
        if override is not None:
            if not isinstance(override, TrainingLossResult):
                raise TypeError("A prepared training loss must be a TrainingLossResult.")
            update_loss = getattr(timestep_sampler, "update_loss", None)
            if callable(update_loss):
                update_loss(override.timesteps, override.per_sample_loss)
            return override

    def predict_prepared():
        return objective.predict(
            inputs=inputs, predict=predict, pipeline=pipeline, config=config, training=bool(training),
        )

    if regularization:
        prediction, distances = prior_preservation_loss(pipeline=pipeline, predict=predict_prepared)
    elif replay is not None:
        prediction, target = replay.evaluate(inputs, pipeline, predict, objective)
    else:
        prediction = predict_prepared()
    policy_auxiliary_losses = (
        {}
        if prediction_auxiliary_losses is None
        else dict(
            prediction_auxiliary_losses(
                batch=batch,
                inputs=inputs,
                prediction=prediction,
                training=bool(training),
            )
        )
    )
    loss_timesteps = objective.resolve_loss_timesteps(
        prediction=prediction,
        default_timesteps=objective_timesteps,
    )
    if is_torch_tensor(prediction) and is_torch_tensor(loss_timesteps):
        loss_timesteps = loss_timesteps.to(device=prediction.device)
    prior_loss = None
    if regularization:
        prior_loss = distances.mean() * float(config.training.prior_loss_weight)
        samples = distances.detach()
        loss_result = TrainingLossResult(
            loss=prior_loss / max(int(accumulation), 1),
            loss_pre_accum=prior_loss,
            per_sample_loss=samples,
            per_sample_loss_normalized=samples,
            loss_weights=samples.new_full(samples.shape, float(config.training.prior_loss_weight)),
            weighted_loss=samples * float(config.training.prior_loss_weight),
            timesteps=loss_timesteps,
        )
    else:
        if replay is None:
            target = objective.compute_target(
                pipeline=pipeline,
                prediction=prediction,
                clean_latents=inputs.clean_latents,
                noise=inputs.noise,
                timesteps=loss_timesteps,
            )
        if training and str(getattr(config.training, "backward_compaction_mode", "off")) != "off":
            from mirai.core.training.objectives.backward_compaction import (
                current_backward_compaction,
                select_velocity_tokens,
            )

            policy = current_backward_compaction()
            if policy is None:
                raise RuntimeError("backward compaction requires the training-step context")
            if policy.mode == "token_hypothesis":
                if not is_torch_tensor(prediction):
                    raise TypeError("token selection requires a tensor prediction")
                prediction = select_velocity_tokens(prediction, policy.effective_fraction)
        masked_per_sample = None
        if training:
            masked_loss_fn = getattr(pipeline, "compute_token_masked_per_sample_loss", None)
            if callable(masked_loss_fn):
                masked_per_sample = masked_loss_fn(
                    prediction=prediction,
                    target=target,
                    inputs=inputs,
                    loss_fn=loss_fn,
                )
        if masked_per_sample is not None:
            if float(getattr(config.training, "contrastive_flow_weight", 0.0)) > 0.0:
                raise ValueError(
                    "Token-masked loss cannot be combined with training.contrastive_flow_weight > 0."
                )
            if float(getattr(config.training, "latent_wavelet_loss_weight", 0.0)) > 0.0:
                raise ValueError(
                    "Token-masked loss cannot be combined with training.latent_wavelet_loss_weight > 0."
                )
            if str(getattr(config.training, "objective", "")).strip().lower() == "sharp_moe":
                raise ValueError(
                    "Token-masked loss cannot be combined with the sharp_moe trajectory objective."
                )
            from mirai.core.training.objectives.base import ObjectiveLossTerms

            objective_loss = ObjectiveLossTerms(
                per_sample_loss=masked_per_sample,
                diagnostics={},
            )
        else:
            objective_loss = objective.compute_per_sample_loss(
                prediction=prediction,
                target=target,
                inputs=inputs,
                loss_fn=loss_fn,
                strategy=strategy,
                config=config,
            )
        per_sample_loss = objective_loss.per_sample_loss
        per_sample_loss = apply_source_loss_multipliers(
            per_sample_loss,
            batch.get("source_loss_multiplier"),
        )
        bucket_ids = bucket_ids_from_batch(batch)
        if window:
            import torch

            from mirai.core.training.objectives.flow_loss import FlowLossResult

            # Shape compatibility guarantees equal sample counts in each part.
            width = len(batch.parts)
            size, remainder = divmod(len(per_sample_loss), width)
            if remainder or not size:
                raise ValueError("Expert window requires equal microbatch sizes")
            results = []
            update_loss = getattr(timestep_sampler, "update_loss", None)
            for start in range(0, len(per_sample_loss), size):
                span = slice(start, start + size)
                result = objective.reduce(
                    per_sample_loss=per_sample_loss[span], timesteps=loss_timesteps[span],
                    gradient_accumulation=accumulation, config=config,
                    bucket_ids=None if bucket_ids is None else bucket_ids[span],
                )
                results.append(result)
                if callable(update_loss):
                    update_loss(loss_timesteps[span], result.per_sample_loss)
            loss_result = FlowLossResult(
                loss=sum(r.loss for r in results) / width,
                loss_pre_accum=sum(r.loss_pre_accum for r in results) / width,
                per_sample_loss=torch.cat([r.per_sample_loss for r in results]),
                per_sample_loss_normalized=torch.cat([r.per_sample_loss_normalized for r in results]),
                loss_weights=torch.cat([r.loss_weights for r in results]),
                weighted_loss=torch.cat([r.weighted_loss for r in results]),
                diagnostics=results[-1].diagnostics,
            )
        else:
            loss_result = objective.reduce(
                per_sample_loss=per_sample_loss,
                timesteps=loss_timesteps,
                gradient_accumulation=accumulation,
                config=config,
                bucket_ids=bucket_ids,
            )
    pre_accum_loss = loss_result.loss_pre_accum
    loss = loss_result.loss
    task_pre_accum_loss = pre_accum_loss
    auxiliary_losses = dict(pipeline.get_training_auxiliary_losses())
    overlap = sorted(set(auxiliary_losses) & set(policy_auxiliary_losses))
    if overlap:
        raise ValueError(
            "Pipeline and training policies emitted duplicate auxiliary losses: "
            + ", ".join(overlap)
        )
    auxiliary_losses.update(policy_auxiliary_losses)
    auxiliary_total = None
    for value in auxiliary_losses.values():
        if value is None:
            continue
        auxiliary_total = value if auxiliary_total is None else auxiliary_total + value
    if auxiliary_total is not None:
        pre_accum_loss = pre_accum_loss + auxiliary_total
        loss = pre_accum_loss / max(int(accumulation), 1)
    diagnostics = dict(pipeline.get_training_diagnostics())
    if not regularization:
        diagnostics.update(objective_loss.diagnostics)
    diagnostics.update(dict(loss_result.diagnostics or {}))
    take_gradient_probe = getattr(pipeline, "take_balance_gradient_probe", None)
    gradient_probe = (
        take_gradient_probe() if callable(take_gradient_probe) else None
    )
    if gradient_probe is not None:
        diagnostics.update(
            measure_balance_task_gradient_ratios(
                task_loss=task_pre_accum_loss,
                probe=gradient_probe,
                alarm_threshold=float(
                    config.model.params.moe_balance_grad_ratio_threshold
                ),
            )
        )
    if training and not regularization and not window:
        update_loss = getattr(timestep_sampler, "update_loss", None)
        if callable(update_loss):
            update_loss(loss_timesteps, loss_result.per_sample_loss)
    return TrainingLossResult(
        loss=loss,
        loss_pre_accum=pre_accum_loss,
        per_sample_loss=loss_result.per_sample_loss,
        per_sample_loss_normalized=loss_result.per_sample_loss_normalized,
        loss_weights=loss_result.loss_weights,
        weighted_loss=loss_result.weighted_loss,
        timesteps=loss_timesteps,
        prior_loss=prior_loss,
        auxiliary_losses=auxiliary_losses,
        diagnostics=diagnostics,
    )
