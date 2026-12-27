"""Resume checkpoint application for training sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mirai.core.persistence.checkpoints import load_checkpoint
from mirai.core.training.lifecycle.resume_validation import (
    ResumeValidationResult,
    validate_resume_checkpoint_compatibility,
)
from mirai.core.training.lifecycle.session_state import restore_training_run_state


@dataclass(frozen=True)
class ResumeApplicationResult:
    run_state: Any
    validation: ResumeValidationResult


def apply_resume_checkpoint(
    *,
    resume_path: str,
    config: Any,
    trainer: Any,
    optimizer: Any,
    scheduler: Any,
    rng: Any,
    run_state: Any,
    dataset_snapshot_id: str,
    cache_snapshot_id: str,
    model_snapshot_id: str,
    config_snapshot_id: str = "",
    model_component_id: str = "",
    runtime_overrides: Any | None = None,
    optimizer_result: Any | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
) -> ResumeApplicationResult:
    payload = load_checkpoint(resume_path) if checkpoint_payload is None else checkpoint_payload
    validation = validate_resume_checkpoint_compatibility(
        payload=payload,
        config=config,
        resume_path=str(resume_path),
        dataset_snapshot_id=str(dataset_snapshot_id),
        cache_snapshot_id=str(cache_snapshot_id),
        model_snapshot_id=str(model_snapshot_id),
        config_snapshot_id=str(config_snapshot_id),
        model_component_id=str(model_component_id),
        optimizer_result=optimizer_result,
    )
    validate_attention_step = getattr(trainer.pipeline, "validate_vsqa_resume_step", None)
    if callable(validate_attention_step):
        trainer_state = payload.get("trainer_state", {})
        pipeline_state = trainer_state.get("pipeline", {}) if isinstance(trainer_state, dict) else {}
        validate_attention_step(pipeline_state, int(payload.get("global_step", 0)))
    control = None
    if getattr(config.training, "router_drift_control_weight", 0):
        from mirai.core.moe.monitoring.drift import RouterDriftControl, load_router_drift_checkpoint_state

        state = payload.get("router_drift_control")
        if (not isinstance(state, dict) or "router_drift.schema_version" not in state
                or any(not str(key).startswith("router_drift.reference.")
                       for key in state if key != "router_drift.schema_version")):
            raise ValueError("Missing or invalid router_drift_control checkpoint")
        control = RouterDriftControl.from_config(config.training)
        try:
            load_router_drift_checkpoint_state(control, state)
            control.step = int(payload.get("global_step", 0))
        except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
            raise ValueError("Invalid router_drift_control checkpoint") from exc
    trainer.load_state_dict(payload.get("trainer_state", {}))
    if control is not None:
        trainer.router_drift_control = control
    optimizer_state = payload.get("optimizer_state", {})
    optimizer.load_state_dict(optimizer_state)
    scheduler_state = payload.get("scheduler_state")
    if isinstance(scheduler_state, dict):
        if isinstance(optimizer_state, dict) and "mirai_adamw_8bit_sr" in optimizer_state:
            from mirai.core.training.optim.adamw_8bit_sr import AdamW8BitSR

            if isinstance(optimizer, AdamW8BitSR):
                scheduler_state = optimizer.remap_scheduler_state(scheduler_state)
        scheduler.load_state_dict(scheduler_state)
    restored_state = restore_training_run_state(
        state=run_state,
        payload=payload,
        rng=rng,
        config=config,
    )
    policies = getattr(trainer, "training_policies", None)
    validate_steps = getattr(policies, "validate_completed_steps", None)
    if callable(validate_steps):
        validate_steps(int(restored_state.global_step))
    if runtime_overrides is not None:
        from mirai.core.training.control.live_control_actions import (
            load_training_runtime_overrides_state,
        )

        load_training_runtime_overrides_state(
            runtime_overrides,
            payload.get("runtime_overrides"),
        )
    return ResumeApplicationResult(
        run_state=restored_state,
        validation=validation,
    )
