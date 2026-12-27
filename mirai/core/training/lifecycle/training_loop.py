"""Training-loop execution for assembled training sessions."""

from __future__ import annotations

from mirai.core.training.lifecycle.artifacts import FinalRunArtifacts
from mirai.core.training.lifecycle.run_reporting import (
    emit_run_completed,
    emit_run_failed,
    emit_run_started,
    finalize_run_artifacts,
)
from mirai.core.training.calibration.expert_selection import (
    maybe_calibrate_expert_selection,
)
from mirai.core.training.calibration.lora_eva import maybe_initialize_lora_eva
from mirai.core.training.calibration.lora_ga import maybe_initialize_lora_ga
from mirai.core.training.control.live_control_actions import build_live_runtime_state_payload
from mirai.core.training.lifecycle.training_step import run_training_step
from mirai.core.training.lifecycle.training_session import TrainingSession
from mirai.core.training.observability.dispatch import flush_checkpoints
from mirai.core.training.optim.ema import init_ema_state
from mirai.core.training.optim.optimizer import CPUOffloadOptimizer
from mirai.core.training.optim.posthoc_ema import init_posthoc_ema_state


def run_training_loop(session: TrainingSession) -> FinalRunArtifacts:
    try:
        return _run_session(session)
    finally:
        session.close_callbacks()


def _run_session(session: TrainingSession) -> FinalRunArtifacts:
    run_state = session.run_state
    training = getattr(getattr(session, "config", None), "training", None)
    if not session.resumed and getattr(training, "router_drift_control_weight", 0):
        from mirai.core.moe.monitoring.drift import RouterDriftControl

        session.trainer.router_drift_control = RouterDriftControl.from_config(training)
    if session.live_control is not None:
        session.live_control.publish_capabilities(
            global_step=int(run_state.global_step),
            active=True,
            runtime_state=build_live_runtime_state_payload(session),
        )
    emit_run_started(session)
    # Routing-guided expert selection (MoE-Sieve): profile routing and mask the
    # per-expert LoRA adapters before the first optimizer step. No-op unless
    # adapter.expert_selection == "routing_topk".
    selection = maybe_calibrate_expert_selection(session)
    ga = maybe_initialize_lora_ga(session)
    # EVA uses downstream activation PCs. Routing-guided expert selection runs
    # first so only experts that can contribute need to converge.
    eva = maybe_initialize_lora_eva(session)
    if not session.resumed and any(report is not None for report in (selection, ga, eva)):
        if isinstance(session.optimizer, CPUOffloadOptimizer):
            session.optimizer.rebind_master_parameters()
        if run_state.ema_state is not None:
            run_state.ema_state = init_ema_state(session.trainer.pipeline.state_dict())
        if run_state.posthoc_ema_state is not None:
            run_state.posthoc_ema_state = init_posthoc_ema_state(
                session.trainer.pipeline.state_dict(),
                profile_stds=session.config.training.posthoc_ema_profile_stds,
            )
    try:
        while run_state.global_step < session.max_steps:
            _ = run_training_step(session)
            if run_state.stopped_early:
                break
        flush_checkpoints(session.callbacks)
        final_artifacts = finalize_run_artifacts(session)
        emit_run_completed(session, final_artifacts=final_artifacts)
        return final_artifacts
    except BaseException as exc:
        emit_run_failed(session, exc=exc)
        raise
    finally:
        if session.live_control is not None:
            session.live_control.close(
                global_step=int(run_state.global_step),
                runtime_state=build_live_runtime_state_payload(session),
            )
