"""Pre-postprocessing training-step helpers for sampling and optimizer transition."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mirai.core.training.data.batches import (
    build_batch_from_records,
    is_oom_runtime_error,
    sample_batch,
    select_deterministic_batch_records,
)
from mirai.core.training.residency.device_placement import move_batch_to_device
from mirai.core.training.observability.dispatch import emit_event
from mirai.core.training.optim.gradients import (
    clear_offloaded_gradients,
    compute_grad_norm_with_offload,
    has_non_finite_gradients,
    restore_gradients_from_cpu,
)
from mirai.core.training.optim.gradient_buffer import optimizer_gradient_buffer
from mirai.core.training.control.live_control_actions import build_live_runtime_state_payload
from mirai.core.training.data.online import build_temporal_groups
from mirai.core.training.data.curriculum import record_training_task
from mirai.core.training.data.routing_batches import ROUTING_TIMESTEPS_KEY, RoutingBatchItem, plan_routing_microbatches
from mirai.core.training.runtime.execution import (
    accumulate_training_gradients,
    apply_optimizer_update,
)
from mirai.core.training.training_policy import RecordSelectionContext


@dataclass(frozen=True)
class StepSamplingContext:
    curriculum_profile: Any
    eligible_records: list[dict[str, Any]]
    temporal_base_ids_step: list[str]
    temporal_groups_step: dict[str, list[dict[str, Any]]]
    epoch_index: int


@dataclass(frozen=True)
class StepAdvanceResult:
    advanced: bool
    curriculum_profile: Any
    grad_norm_value: float
    applied_control: Any | None = None


def resolve_step_sampling_context(session: Any) -> StepSamplingContext:
    run_state = session.run_state
    max_steps = int(session.config.training.max_steps)
    curriculum_profile = session.curriculum.profile_for_step(
        run_state.global_step,
        max_steps=max_steps,
    )
    eligible_records = session.curriculum.filter_records(
        session.train_records,
        step=run_state.global_step,
        max_steps=max_steps,
    )
    temporal_base_ids_step = session.temporal_base_ids
    temporal_groups_step = session.temporal_groups
    epoch_index = 0
    if bool(session.config.dataset.online_temporal_resampling):
        temporal_base_ids_step, temporal_groups_step = build_temporal_groups(
            eligible_records
        )
        steps_per_epoch = max(
            1,
            math.ceil(
                max(1, len(temporal_base_ids_step))
                / max(1, int(session.config.training.batch_size))
            ),
        )
        epoch_index = int(run_state.global_step // steps_per_epoch)
    return StepSamplingContext(
        curriculum_profile=curriculum_profile,
        eligible_records=eligible_records,
        temporal_base_ids_step=temporal_base_ids_step,
        temporal_groups_step=temporal_groups_step,
        epoch_index=epoch_index,
    )


def run_pre_postprocessed_training_step(
    session: Any,
    *,
    sampling_context: StepSamplingContext,
) -> StepAdvanceResult:
    owner = getattr(session.optimizer, "_mirai_in_backward_experts", None)
    try:
        scope = nullcontext()
        if getattr(session.config.training, "expert_major_grad_accum", False) is True and session.grad_accum > 1:
            from mirai.core.training.runtime.expert_major_accum import routed_buffer_limit

            scope = routed_buffer_limit()
        with scope:
            return _run_pre_postprocessed_training_step(session, sampling_context=sampling_context)
    except BaseException as exc:
        if owner is not None:
            try:
                owner.fail()
            except RuntimeError as poisoned:
                raise poisoned from exc
        raise


def _run_pre_postprocessed_training_step(
    session: Any,
    *,
    sampling_context: StepSamplingContext,
) -> StepAdvanceResult:
    config = session.config
    trainer = session.trainer
    optimizer = session.optimizer
    scheduler = session.scheduler
    run_state = session.run_state
    in_backward_experts = getattr(optimizer, "_mirai_in_backward_experts", None)

    if getattr(getattr(config, "training", None), "router_drift_control_weight", 0):
        from mirai.core.moe.monitoring.drift import RouterDriftControl

        if getattr(trainer, "router_drift_control", None) is None:
            trainer.router_drift_control = RouterDriftControl.from_config(config.training)
        trainer.router_drift_control.step = int(run_state.global_step) + 1
        trainer.router_drift_control.metrics = {}

    set_training_progress = getattr(trainer, "set_training_progress", None)
    if callable(set_training_progress):
        set_training_progress(
            step=int(run_state.global_step),
            max_steps=int(config.training.max_steps),
        )

    set_expert_step = getattr(trainer.pipeline, "set_expert_lora_training_step", None)
    if callable(set_expert_step):
        set_expert_step(step=int(run_state.global_step))

    if getattr(trainer.pipeline, "supports_vsqa_training_progress", lambda: False)():
        trainer.pipeline.set_vsqa_training_progress(step=int(run_state.global_step))

    if bool(trainer.pipeline.supports_rank_schedule_progress()):
        trainer.pipeline.set_rank_schedule_progress(
            step=int(run_state.global_step),
            start_step=int(config.adapter.rank_schedule_start),
            end_step=int(config.adapter.rank_schedule_end),
            min_scale=float(config.adapter.rank_schedule_min_scale),
        )

    if bool(trainer.pipeline.supports_balance_loss_schedule_progress()):
        trainer.pipeline.set_balance_loss_schedule_progress(
            step=int(run_state.global_step)
        )

    if bool(
        getattr(
            trainer.pipeline,
            "supports_progressive_sparsification_progress",
            lambda: False,
        )()
    ):
        trainer.pipeline.set_progressive_sparsification_progress(
            step=int(run_state.global_step)
        )

    # Stochastic per-step expert-subset routing: install the annealed subset +
    # deterministic per-(seed, step, layer) sampling seed before the forward.
    if bool(
        getattr(trainer.pipeline, "supports_router_subset_progress", lambda: False)()
    ):
        trainer.pipeline.set_router_subset_progress(
            step=int(run_state.global_step),
            seed=int(config.training.seed),
        )
    if bool(
        getattr(trainer.pipeline, "supports_expert_choice_progress", lambda: False)()
    ):
        trainer.pipeline.set_expert_choice_progress(step=int(run_state.global_step))

    emit_event(
        session.event_bus,
        session.callbacks,
        event_type="step.started",
        step=run_state.global_step,
        payload={"global_step": int(run_state.global_step)},
    )

    def reset_gradients() -> None:
        optimizer.zero_grad(set_to_none=True)
        clear_working = getattr(trainer.pipeline, "clear_working_gradients", None)
        if callable(clear_working):
            clear_working()

    reset_gradients()
    live_control = getattr(session, "live_control", None)
    applied_control_holder: list[Any] = []
    if live_control is not None:
        live_control.publish_capabilities(
            global_step=int(run_state.global_step),
            active=True,
            runtime_state=build_live_runtime_state_payload(session),
        )
        live_control.poll_pending_request(global_step=int(run_state.global_step))

    from contextlib import nullcontext

    scope = nullcontext()
    mode = str(getattr(config.training, "backward_compaction_mode", "off"))
    if mode != "off":
        from mirai.core.training.objectives.backward_compaction import (
            BackwardCompaction, active_backward_compaction,
        )

        scope = active_backward_compaction(BackwardCompaction(
            mode=mode,
            fraction=float(config.training.backward_compaction_fraction),
            warmup_steps=int(config.training.backward_compaction_warmup_steps),
            compact_selected=(
                mode == "lrmoe" and int(session.grad_accum) == 1
                and getattr(config.training, "fp4_training_recipe", "off") == "off"
                and not getattr(getattr(trainer, "training_policies", None), "active_names", ())
            ),
            step=int(run_state.global_step),
        ))
    fp4_seed = None
    if str(getattr(config.training, "fp4_training_recipe", "off")) != "off":
        from mirai.core.training.objectives.fp4_training_recipe import RandomStreams

        root = RandomStreams(int(config.training.seed) % (2**64))
        fp4_seed = root.reserve_seed(f"step.{run_state.global_step}.skip.{run_state.skipped_steps}")

    loss_spike_mode = str(getattr(config.training, "loss_spike_detection", "off")).strip().lower()
    loss_spike_detector = None
    loss_spike_rollback_state = None
    loss_spike_microbatch_cache: list[dict[str, Any]] = []
    loss_spike_rng_digests: dict[str, str] = {}
    if loss_spike_mode != "off":
        from mirai.core.training.runtime.loss_spike import (
            LossSpikeConfig,
            TimestepLossSpikeDetector,
            capture_step_rollback_state,
        )

        loss_spike_detector = getattr(trainer, "loss_spike_detector", None)
        if loss_spike_detector is None:
            loss_spike_detector = TimestepLossSpikeDetector(
                LossSpikeConfig(
                    mode=loss_spike_mode,
                    zscore_threshold=float(config.training.loss_spike_zscore_threshold),
                    grad_norm_multiplier=float(config.training.loss_spike_grad_norm_multiplier),
                    warmup_steps=int(config.training.loss_spike_warmup_steps),
                    timestep_buckets=int(config.training.loss_spike_timestep_buckets),
                    snapshot_dir=str(Path(config.logging.output_dir) / "spike_snapshots"),
                ),
                auto_record=False,
            )
            trainer.loss_spike_detector = loss_spike_detector
        loss_spike_rng_digests = _loss_spike_rng_digests(session)
        if loss_spike_mode == "rerun_once":
            rng_devices = tuple(
                param.device for param in session.params
                if hasattr(param, "device") and param.device.type == "cuda"
            )
            loss_spike_rollback_state = capture_step_rollback_state(
                params=session.params,
                rng_devices=rng_devices,
                extra_state_hooks=_loss_spike_extra_state_hooks(session),
            )
            unavailable_reason = _loss_spike_rerun_unavailable_reason(
                session,
                in_backward_experts=in_backward_experts,
            )
            if unavailable_reason is not None:
                loss_spike_rollback_state.mark_unrestorable(unavailable_reason)

    build_cpu_batch = _build_cpu_batch_factory(session=session, sampling_context=sampling_context)

    def build_training_batch(micro_batch_index):
        batch = build_cpu_batch(micro_batch_index)
        if (loss_spike_mode == "rerun_once" and loss_spike_rollback_state is not None
                and loss_spike_rollback_state.can_restore):
            try:
                loss_spike_microbatch_cache.append(deepcopy(batch))
            except Exception as exc:
                loss_spike_rollback_state.mark_unrestorable(
                    f"Could not cache microbatch {int(micro_batch_index)} for rollback: {exc}"
                )
        return _place_batch(session, batch)

    def _run_gradient_accumulation(batch_factory):
        return accumulate_training_gradients(
            trainer=trainer,
            grad_accum=session.grad_accum,
            build_batch=batch_factory,
            params=session.params,
            gradient_cpu_offload=bool(config.training.gradient_cpu_offload),
            microbatch_weight_cache_bytes=(
                int(config.memory.microbatch_weight_cache_gib * 1024**3)
                if config.memory.microbatch_weight_cache else 0
            ),
            gradient_cpu_offload_bitpack=bool(config.training.gradient_cpu_offload_bitpack),
            expert_touch_guard_mode=str(config.training.moe_expert_touch_guard),
            expert_touch_max_fraction=float(
                config.training.moe_expert_touch_max_fraction
            ),
            oom_error_predicate=is_oom_runtime_error,
            defer_step_events=getattr(session, "live_control", None) is None,
            on_forward_started=lambda micro_batch_index, micro_batch_total: emit_event(
                session.event_bus,
                session.callbacks,
                event_type="forward.started",
                step=run_state.global_step,
                payload={
                    "micro_batch_index": int(micro_batch_index),
                    "micro_batch_total": int(micro_batch_total),
                },
            ),
            on_forward_completed=lambda loss_pre_accum: emit_event(
                session.event_bus,
                session.callbacks,
                event_type="forward.completed",
                step=run_state.global_step,
                payload={"loss_pre_accum": loss_pre_accum},
            ),
            on_backward_started=lambda loss_value: emit_event(
                session.event_bus,
                session.callbacks,
                event_type="backward.started",
                step=run_state.global_step,
                payload={"loss": loss_value},
            ),
            on_backward_completed=lambda loss_value: emit_event(
                session.event_bus,
                session.callbacks,
                event_type="backward.completed",
                step=run_state.global_step,
                payload={"loss": loss_value},
            ),
            on_microstep_completed=lambda micro_batch_index: _sync_live_control(
                session=session,
                micro_batch_index=int(micro_batch_index),
                applied_control_holder=applied_control_holder,
            ),
            finish_backward_offloads=trainer.pipeline.finish_backward_offloads,
            in_backward_experts=in_backward_experts,
            **({"gradient_buffer": optimizer_gradient_buffer(optimizer)}
               if optimizer_gradient_buffer(optimizer) is not None else {}),
            **({"fp4_seed": fp4_seed} if fp4_seed is not None else {}),
        )
    with scope:
        accumulation_result = _run_gradient_accumulation(build_training_batch)
    run_state.gradient_offload_ops += accumulation_result.gradient_offload_ops
    run_state.last_metrics = accumulation_result.last_metrics

    consumes_offloaded_gradients = bool(
        getattr(optimizer, "supports_offloaded_gradients", lambda: False)()
    )
    if bool(config.training.gradient_cpu_offload) and not consumes_offloaded_gradients:
        restore_gradients_from_cpu(session.params)
    non_finite_source = (
        "loss"
        if accumulation_result.non_finite_loss
        else "gradients"
    )
    non_finite_gradients = bool(
        accumulation_result.non_finite_loss
        or getattr(accumulation_result, "non_finite_gradient", False)
        or (in_backward_experts is not None and in_backward_experts.non_finite)
        or has_non_finite_gradients(session.params)
    )
    loss_spike_decision = None
    loss_spike_observation: tuple[float, float] | None = None

    if loss_spike_detector is not None and not non_finite_gradients:
        metrics = accumulation_result.last_metrics
        loss_observation = float(metrics.get("loss_step_mean", metrics.get("loss", 0.0)))
        timestep_observation = metrics.get("timesteps_all", metrics.get("timesteps"))
        weight_observation = metrics.get("loss_weights_all", metrics.get("loss_weights"))
        observed_grad_norm = compute_grad_norm_with_offload(
            session.params,
            gradient_buffer=optimizer_gradient_buffer(optimizer),
        )
        loss_spike_decision = loss_spike_detector.evaluate(
            int(run_state.global_step),
            loss=loss_observation,
            grad_norm=float(observed_grad_norm),
            timesteps=timestep_observation,
            loss_weight=weight_observation,
        )
        loss_spike_observation = (loss_observation, float(observed_grad_norm))
        if loss_spike_decision.is_spike:
            digests = loss_spike_rng_digests or _loss_spike_rng_digests(session)
            snapshot_path = loss_spike_detector.write_diagnostic_snapshot(
                decision=loss_spike_decision,
                step=int(run_state.global_step),
                loss=loss_observation,
                grad_norm=float(observed_grad_norm),
                timesteps=timestep_observation,
                loss_weight=weight_observation,
                batch_metadata={
                    "batch_size": int(config.training.batch_size),
                    "grad_accum": int(session.grad_accum),
                    "microbatch_sizes": metrics.get("microbatch_sizes", []),
                },
                rng_digests=digests,
            )
            metrics["loss_spike_detected"] = True
            metrics["loss_spike_reason"] = loss_spike_decision.reason
            metrics["loss_spike_zscore"] = loss_spike_decision.zscore
            metrics["loss_spike_grad_ratio"] = loss_spike_decision.grad_ratio
            metrics["loss_spike_bucket"] = int(loss_spike_decision.bucket)
            if snapshot_path is not None:
                metrics["loss_spike_snapshot"] = str(snapshot_path)
            emit_event(
                session.event_bus,
                session.callbacks,
                event_type="step.loss_spike_detected",
                step=run_state.global_step,
                payload={
                    "reason": loss_spike_decision.reason,
                    "bucket": int(loss_spike_decision.bucket),
                    "zscore": loss_spike_decision.zscore,
                    "grad_ratio": loss_spike_decision.grad_ratio,
                    "snapshot": None if snapshot_path is None else str(snapshot_path),
                },
            )
            if loss_spike_mode == "rerun_once":
                cache_complete = len(loss_spike_microbatch_cache) == int(session.grad_accum)
                unavailable_reason = None
                if loss_spike_rollback_state is None or not loss_spike_rollback_state.can_restore:
                    unavailable_reason = (
                        "rollback capture unavailable"
                        if loss_spike_rollback_state is None
                        else (loss_spike_rollback_state.unrestorable_reason or "rollback capture unavailable")
                    )
                elif not cache_complete:
                    unavailable_reason = "microbatch cache is incomplete"
                if unavailable_reason is None:
                    from mirai.core.training.runtime.loss_spike import restore_step_rollback_state

                    if restore_step_rollback_state(loss_spike_rollback_state):
                        reset_gradients()
                        replay_result = _run_gradient_accumulation(
                            lambda index: _place_batch(session, loss_spike_microbatch_cache[index])
                        )
                        run_state.gradient_offload_ops += replay_result.gradient_offload_ops
                        accumulation_result = replay_result
                        run_state.last_metrics = replay_result.last_metrics
                        non_finite_source = "loss" if replay_result.non_finite_loss else "gradients"
                        if bool(config.training.gradient_cpu_offload) and not consumes_offloaded_gradients:
                            restore_gradients_from_cpu(session.params)
                        non_finite_gradients = bool(
                            replay_result.non_finite_loss
                            or getattr(replay_result, "non_finite_gradient", False)
                            or (in_backward_experts is not None and in_backward_experts.non_finite)
                            or has_non_finite_gradients(session.params)
                        )
                        replay_metrics = replay_result.last_metrics
                        replay_metrics["loss_spike_detected"] = True
                        replay_metrics["loss_spike_reason"] = loss_spike_decision.reason
                        replay_metrics["loss_spike_zscore"] = loss_spike_decision.zscore
                        replay_metrics["loss_spike_grad_ratio"] = loss_spike_decision.grad_ratio
                        replay_metrics["loss_spike_bucket"] = int(loss_spike_decision.bucket)
                        replay_metrics["loss_spike_rerun"] = 1
                        if snapshot_path is not None:
                            replay_metrics["loss_spike_snapshot"] = str(snapshot_path)
                        emit_event(
                            session.event_bus,
                            session.callbacks,
                            event_type="step.loss_spike_rerun",
                            step=run_state.global_step,
                            payload={
                                "rerun_count": 1,
                                "bucket": int(loss_spike_decision.bucket),
                                "reason": loss_spike_decision.reason,
                            },
                        )
                else:
                    metrics["loss_spike_rerun_unavailable"] = str(unavailable_reason)
                    emit_event(
                        session.event_bus,
                        session.callbacks,
                        event_type="step.spike_rerun_unavailable",
                        step=run_state.global_step,
                        payload={"reason": str(unavailable_reason)},
                    )

    if not non_finite_gradients:
        emit_event(
            session.event_bus,
            session.callbacks,
            event_type="optimizer.started",
            step=run_state.global_step,
            payload={"lr": float(optimizer.param_groups[0]["lr"])},
        )
    optimizer_update_result = apply_optimizer_update(
        params=session.params,
        optimizer=optimizer,
        scheduler=scheduler,
        pipeline=trainer.pipeline,
        max_grad_norm=float(config.training.max_grad_norm),
        optimizer_cpu_offload=bool(config.training.optimizer_cpu_offload and not config.optimizer.zenflow_async_offload),
        non_finite_gradients=bool(non_finite_gradients),
        non_finite_grad_policy=str(config.training.non_finite_grad_policy),
        consecutive_skipped_steps=int(run_state.consecutive_skipped_steps),
        max_consecutive_skipped_steps=int(config.training.max_consecutive_skipped_steps),
        skipped_steps=int(run_state.skipped_steps),
        global_step=int(run_state.global_step),
        training_policies=getattr(trainer, "training_policies", None),
        non_finite_source=non_finite_source,
        in_backward_experts=in_backward_experts,
    )
    if not optimizer_update_result.advanced:
        emit_event(
            session.event_bus,
            session.callbacks,
            event_type="step.skipped_non_finite",
            step=run_state.global_step,
            payload={
                "policy": str(config.training.non_finite_grad_policy),
                "action": str(optimizer_update_result.non_finite_action),
                "consecutive_skips": int(
                    optimizer_update_result.consecutive_skipped_steps
                ),
                "source": non_finite_source,
            },
        )
        run_state.consecutive_skipped_steps = (
            optimizer_update_result.consecutive_skipped_steps
        )
        run_state.skipped_steps = optimizer_update_result.skipped_steps
        return StepAdvanceResult(
            advanced=False,
            curriculum_profile=sampling_context.curriculum_profile,
            grad_norm_value=0.0,
            applied_control=(
                None if not applied_control_holder else applied_control_holder[-1]
            ),
        )

    if (
        optimizer_update_result.advanced
        and loss_spike_detector is not None
        and loss_spike_decision is not None
        and not loss_spike_decision.is_spike
        and loss_spike_observation is not None
    ):
        loss_spike_detector.record_accepted(
            decision=loss_spike_decision,
            loss=loss_spike_observation[0],
            grad_norm=loss_spike_observation[1],
        )
    run_state.optimizer_offload_ops += optimizer_update_result.optimizer_offload_ops
    run_state.consecutive_skipped_steps = optimizer_update_result.consecutive_skipped_steps
    run_state.skipped_steps = optimizer_update_result.skipped_steps
    run_state.global_step = optimizer_update_result.global_step
    if getattr(trainer.pipeline, "supports_vsqa_training_progress", lambda: False)():
        trainer.pipeline.set_vsqa_training_progress(step=int(run_state.global_step))
    grad_norm_value = float(optimizer_update_result.grad_norm or 0.0)
    emit_event(
        session.event_bus,
        session.callbacks,
        event_type="optimizer.completed",
        step=run_state.global_step,
        payload={
            "lr": float(optimizer.param_groups[0]["lr"]),
            "grad_norm": grad_norm_value,
            "skipped_steps": int(run_state.skipped_steps),
        },
    )
    return StepAdvanceResult(
        advanced=True,
        curriculum_profile=sampling_context.curriculum_profile,
        grad_norm_value=grad_norm_value,
        applied_control=(
            None if not applied_control_holder else applied_control_holder[-1]
        ),
    )


def _loss_spike_object_digest(value: Any) -> str:
    try:
        payload = pickle.dumps(deepcopy(value), protocol=4)
    except Exception:
        payload = repr(value).encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def _loss_spike_rng_digests(session: Any) -> dict[str, str]:
    import torch

    digests = {"torch_cpu": _loss_spike_object_digest(torch.get_rng_state())}
    cuda_indices = sorted({
        int(param.device.index if param.device.index is not None else torch.cuda.current_device())
        for param in getattr(session, "params", ())
        if hasattr(param, "device") and param.device.type == "cuda" and torch.cuda.is_available()
    })
    for index in cuda_indices:
        digests[f"torch_cuda_{index}"] = _loss_spike_object_digest(torch.cuda.get_rng_state(index))
    trainer = getattr(session, "trainer", None)
    sampling_state = getattr(trainer, "_sampling_state_dict", None)
    if callable(sampling_state):
        try:
            state = sampling_state()
        except Exception:
            state = {}
        if isinstance(state, dict):
            for name, value in sorted(state.items()):
                digests[f"sampling.{name}"] = _loss_spike_object_digest(value)
    session_rng = getattr(session, "rng", None)
    if hasattr(session_rng, "getstate"):
        try:
            digests["session.rng"] = _loss_spike_object_digest(session_rng.getstate())
        except Exception:
            pass
    return digests


def _loss_spike_extra_state_hooks(session: Any) -> dict[str, Any]:
    hooks: dict[str, Any] = {}
    trainer = session.trainer
    pipeline = trainer.pipeline
    control = getattr(trainer, "router_drift_control", None)
    if control is not None and control.weight > 0:
        def capture_drift():
            return ({k: v.detach().clone() for k, v in control.anchors.items()},
                    control.step, dict(control.metrics))

        def restore_drift(state):
            anchors, control.step, metrics = state
            control.anchors = dict(anchors)
            control.metrics = dict(metrics)

        hooks["router_drift_control"] = (capture_drift, restore_drift)
    sampling_state = getattr(trainer, "_sampling_state_dict", None)
    load_sampling_state = getattr(trainer, "_load_sampling_state_dict", None)
    if callable(sampling_state) and callable(load_sampling_state):
        hooks["trainer_sampling"] = (
            lambda: deepcopy(sampling_state()),
            lambda state: load_sampling_state(deepcopy(state)),
        )
    capture_pipeline = getattr(pipeline, "capture_loss_spike_rollback_state", None)
    restore_pipeline = getattr(pipeline, "restore_loss_spike_rollback_state", None)
    if callable(capture_pipeline) or callable(restore_pipeline):
        hooks["pipeline"] = (capture_pipeline, restore_pipeline)
    training_policies = getattr(trainer, "training_policies", None)
    if training_policies is not None and getattr(training_policies, "active_names", None):
        hooks["training_policies"] = (
            lambda: deepcopy(training_policies.state_dict()),
            lambda state: training_policies.load_state_dict(deepcopy(state)),
        )
    objective = getattr(trainer, "objective", None)
    if getattr(objective, "bucket_ema", None) is not None:
        hooks["bucket_ema"] = (
            lambda: dict(objective.bucket_ema),
            lambda state: setattr(objective, "bucket_ema", dict(state)),
        )
    hooks["offloaded_gradients"] = (
        lambda: None,
        lambda _state: clear_offloaded_gradients(session.params),
    )
    gradient_buffer = optimizer_gradient_buffer(session.optimizer)
    if gradient_buffer is not None:
        hooks["gradient_buffer"] = (
            lambda: None,
            lambda _state: gradient_buffer.discard(),
        )
    return hooks


def _loss_spike_rerun_unavailable_reason(session: Any, *, in_backward_experts: Any | None) -> str | None:
    config = session.config
    trainer = session.trainer
    pipeline = trainer.pipeline
    if in_backward_experts is not None:
        return "in-backward expert updates cannot be rewound"
    if str(getattr(config.training, "grad_accum_schedule", "sequential")).strip().lower() != "sequential":
        return "non-sequential gradient accumulation cannot be provably replayed"
    if str(getattr(config.training, "fp4_training_recipe", "off")) != "off":
        return "FP4 gradient accumulation state cannot be provably rewound"
    if str(getattr(config.training, "backward_compaction_mode", "off")) != "off":
        return "backward compaction projections cannot be provably rewound"
    strategy = str(
        getattr(trainer, "weight_residency_strategy", getattr(config.memory, "weight_residency_strategy", "disabled"))
    ).strip().lower()
    blocks_to_swap = max(
        int(getattr(config.training, "blocks_to_swap", 0) or 0),
        int(getattr(config.memory, "blocks_to_swap", 0) or 0),
    )
    if strategy not in {"", "disabled", "none", "off"} or blocks_to_swap > 0:
        return "streaming or block-swapped weight residency cannot be provably rewound"
    if bool(getattr(config.memory, "microbatch_weight_cache", False)):
        return "microbatch weight-cache state cannot be provably rewound"
    if getattr(session, "live_control", None) is not None:
        return "live-control side effects cannot be provably rewound"
    balance_weight = float(getattr(config.training, "moe_phi_balance_weight", 0.0) or 0.0)
    has_pipeline_hooks = callable(getattr(pipeline, "capture_loss_spike_rollback_state", None)) and callable(
        getattr(pipeline, "restore_loss_spike_rollback_state", None)
    )
    if getattr(pipeline, "_audio_noise_generator", None) is not None and not has_pipeline_hooks:
        return "pipeline private RNG state requires rollback hooks"
    if balance_weight != 0.0 and not has_pipeline_hooks:
        return "balance-loss state requires pipeline rollback hooks"
    return None


def _sync_live_control(
    *,
    session: Any,
    micro_batch_index: int,
    applied_control_holder: list[Any],
) -> None:
    live_control = getattr(session, "live_control", None)
    if live_control is None:
        return
    live_control.poll_pending_request(global_step=int(session.run_state.global_step))
    applied = live_control.on_microstep(
        microstep_index=int(micro_batch_index),
        optimizer_steps_committed=int(session.run_state.global_step),
        global_step=int(session.run_state.global_step),
    )
    if applied is not None:
        applied_control_holder.append(applied)


def _plan_routing_window(session, profile, window):
    import torch

    sampler = deepcopy(session.trainer.timestep_sampler)
    dtype = session.compute_dtype if session.compute_device.type != "cpu" else torch.float32
    hint = torch.empty((), dtype=dtype)
    sampled = [sampler.sample(len(batch), like=hint) for batch in window]
    items = []
    for records, timesteps in zip(window, sampled, strict=True):
        group = []
        for record, timestep in zip(records, timesteps.tolist(), strict=True):
            latent_shape = getattr(record.get("latent"), "shape", None)
            extras = record.get("extra_tensors", {})
            extra_shapes = tuple((name, getattr(tensor, "shape", None)) for name, tensor in sorted(extras.items()))
            compatibility = (
                record.get("bucket_id"), record_training_task(record), record.get("source_type"),
                tuple(latent_shape) if latent_shape is not None else (),
                "clip_embed" in record, "loss_mask" in record, "source_loss_multiplier" in record,
                extra_shapes,
            )
            experts = None
            if latent_shape is not None and all(shape is not None for _, shape in extra_shapes):
                experts = profile.experts(str(record.get("sample_id", "")), timestep)
            group.append(RoutingBatchItem(compatibility, experts))
        items.append(group)
    positions = plan_routing_microbatches(items, cache_experts=profile.cache_experts)
    flat_records = [record for batch in window for record in batch]
    flat_timesteps = torch.cat(sampled)
    result = []
    start = 0
    for indices in positions:
        if indices == tuple(range(start, start + len(indices))):
            result.append(([flat_records[index] for index in indices], None))
        else:
            result.append(([flat_records[index] for index in indices], flat_timesteps[list(indices)]))
        start += len(indices)
    return result


def _place_batch(session, batch):
    return move_batch_to_device(batch, device=session.compute_device, dtype=session.compute_dtype)


def _build_training_batch_factory(*, session: Any, sampling_context: StepSamplingContext):
    build = _build_cpu_batch_factory(session=session, sampling_context=sampling_context)
    return lambda index: _place_batch(session, build(index))


def _build_cpu_batch_factory(
    *,
    session: Any,
    sampling_context: StepSamplingContext,
):
    config = session.config
    run_state = session.run_state

    def _global_index(micro_batch_index):
        window = int(run_state.global_step)
        if not config.dataset.online_temporal_resampling:
            window += int(getattr(run_state, "skipped_steps", 0))
        return window * int(session.grad_accum) + micro_batch_index

    def _candidate_records(global_batch_index):
        batch_records, _selected_task = session.curriculum.filter_records_for_batch(
            sampling_context.eligible_records,
            step=int(run_state.global_step),
            seed=int(config.training.seed),
            global_batch_index=global_batch_index,
        )
        return batch_records

    def _select_records(batch_records, global_batch_index):
        chosen_records = session.trainer.training_policies.select_records(
            RecordSelectionContext(
                records=batch_records,
                batch_size=int(config.training.batch_size),
                base_seed=int(config.training.seed),
                global_batch_index=global_batch_index,
                step=int(run_state.global_step),
            )
        )
        if chosen_records is None:
            chosen_records, _ = select_deterministic_batch_records(
                batch_records,
                batch_size=int(config.training.batch_size),
                base_seed=int(config.training.seed),
                global_batch_index=global_batch_index,
            )
        return chosen_records

    profile = getattr(session.trainer, "routing_batch_profile", None)
    planned = None

    def _build_training_batch(micro_batch_index: int) -> dict[str, Any]:
        nonlocal planned
        global_batch_index = _global_index(micro_batch_index)
        if profile is not None and session.grad_accum > 1 and planned is None:
            window = [
                _select_records(_candidate_records(_global_index(index)), _global_index(index))
                for index in range(session.grad_accum)
            ]
            planned = _plan_routing_window(session, profile, window)
        batch_records = _candidate_records(global_batch_index) if planned is None else None
        if bool(config.dataset.online_temporal_resampling):
            temporal_base_ids = sampling_context.temporal_base_ids_step
            temporal_groups = sampling_context.temporal_groups_step
            if batch_records is not sampling_context.eligible_records:
                temporal_base_ids, temporal_groups = build_temporal_groups(batch_records)
            batch = sample_batch(
                batch_records,
                config.training.batch_size,
                session.rng,
                masked_loss=config.training.masked_loss,
                step=run_state.global_step,
                epoch_index=sampling_context.epoch_index,
                online_tag_shuffle=bool(config.dataset.online_tag_shuffle),
                online_tag_shuffle_dropout=float(
                    config.dataset.online_tag_shuffle_dropout
                ),
                online_tag_shuffle_keep_first_n_tags=int(
                    config.dataset.online_tag_shuffle_keep_first_n_tags
                ),
                base_seed=int(config.training.seed),
                online_temporal_resampling=True,
                temporal_base_ids=temporal_base_ids,
                temporal_groups=temporal_groups,
                training_policies=session.trainer.training_policies,
                global_batch_index=global_batch_index,
            )
            return batch
        if planned is None:
            chosen_records = _select_records(batch_records, global_batch_index)
            timesteps = None
        else:
            chosen_records, timesteps = planned[micro_batch_index]
        batch = build_batch_from_records(
            chosen_records,
            masked_loss=bool(config.training.masked_loss),
            step=int(run_state.global_step),
            online_tag_shuffle=bool(config.dataset.online_tag_shuffle),
            online_tag_shuffle_dropout=float(config.dataset.online_tag_shuffle_dropout),
            online_tag_shuffle_keep_first_n_tags=int(
                config.dataset.online_tag_shuffle_keep_first_n_tags
            ),
            base_seed=int(config.training.seed),
            training_policies=session.trainer.training_policies,
            training=True,
            global_batch_index=global_batch_index,
        )
        if timesteps is not None:
            batch[ROUTING_TIMESTEPS_KEY] = timesteps
        return batch

    return _build_training_batch
