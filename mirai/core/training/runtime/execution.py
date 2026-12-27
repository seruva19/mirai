"""Training-step execution helpers for accumulation and optimizer policy."""

from __future__ import annotations

import math
import sys
import traceback
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable

from mirai.core.moe.runtime.touch_guard import enforce_expert_touch_guard
from mirai.core.tensors import to_jsonable, to_list, to_python_scalar
from mirai.core.training.optim.gradients import PendingGradientOffload, offload_gradients_to_cpu
from mirai.core.training.optim.gradients import resolve_non_finite_policy
from mirai.core.training.optim.gradients import clear_offloaded_gradients, clip_grad_norm_with_offload
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.residency.memory import oom_guidance_message
from mirai.core.training.optim.optimizer import offload_optimizer_state_to_cpu
from mirai.core.training.optim.gradient_buffer import GradientBuffer, optimizer_gradient_buffer

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GradientAccumulationResult:
    last_metrics: dict[str, Any]
    gradient_offload_ops: int
    non_finite_loss: bool = False
    non_finite_gradient: bool = False


@dataclass(frozen=True)
class OptimizerUpdateResult:
    advanced: bool
    grad_norm: float | None
    skipped_steps: int
    consecutive_skipped_steps: int
    global_step: int
    optimizer_offload_ops: int
    non_finite_action: str


def report_fatal_training_error(exc: BaseException) -> None:
    """Write the fatal stack to stderr before the run degrades to ``SystemExit``.

    ``SystemExit`` carries a message and an exit code but no frames, so the stack
    that produced the failure is unreachable once it is raised. It is printed
    here, with the ``__cause__``/``__context__`` chain, so a failing run is
    diagnosable from its own output. CUDA allocator state accompanies it when the
    allocator can still report it; a secondary failure while reading that state
    must not displace the traceback it annotates.
    """
    stream = sys.stderr
    print("Fatal training error; full traceback follows.", file=stream)
    traceback.print_exception(type(exc), exc, exc.__traceback__, file=stream)
    if torch is not None:
        try:
            if torch.cuda.is_available():
                print(torch.cuda.memory_summary(abbreviated=True), file=stream)
        except Exception as summary_error:  # pragma: no cover - allocator state only
            print(f"CUDA memory summary unavailable: {summary_error!r}", file=stream)
    try:
        stream.flush()
    except Exception:  # pragma: no cover - closed stream
        pass


def _compute_loss_result(trainer: Any, batch: dict[str, Any]) -> TrainingLossResult:
    compute_loss_result = getattr(trainer, "compute_loss_result", None)
    if callable(compute_loss_result):
        return compute_loss_result(batch)
    loss, raw = trainer.compute_loss(batch)
    return TrainingLossResult(
        loss=loss,
        loss_pre_accum=raw["loss_pre_accum"],
        per_sample_loss=raw["per_sample_loss"],
        per_sample_loss_normalized=raw.get("per_sample_loss_normalized", raw["per_sample_loss"]),
        loss_weights=raw["loss_weights"],
        weighted_loss=raw["weighted_loss"],
        timesteps=raw["timesteps"],
        prior_loss=raw.get("prior_loss"),
        auxiliary_losses=raw.get("auxiliary_losses"),
        diagnostics=raw.get("diagnostics"),
    )


class StepStatisticsAccumulator:
    """Retain detached observations only, with one packed transfer per device."""

    def __init__(self):
        self.rows = []

    @staticmethod
    def _vector(value):
        if torch.is_tensor(value):
            return value.detach().reshape(-1).clone()
        return torch.tensor(to_list(value), dtype=torch.float64)

    def append(self, loss, result, width=1, accumulation=1):
        if width > 1:
            times = self._vector(result.timesteps).reshape(width, -1)
            weights = self._vector(result.loss_weights)
            if weights.numel() == 1:
                weights = weights.expand(width)
            weights = weights.reshape(width, -1)
            # Attribute the common auxiliary term evenly across the window.
            samples = self._vector(result.weighted_loss).reshape(width, -1).mean(1)
            deviations = samples - samples.mean()
            raw = self._vector(result.loss_pre_accum) + deviations
            scaled = loss.detach().reshape(1) / width + deviations / accumulation
            for i in range(width):
                self.rows.append((scaled[i:i + 1], raw[i:i + 1], times[i], weights[i]))
            return
        self.rows.append((
            loss.detach().reshape(1).clone(), self._vector(result.loss_pre_accum),
            self._vector(result.timesteps), self._vector(result.loss_weights),
        ))

    @staticmethod
    def _materialize(vectors, telemetry):
        from torch.utils._pytree import tree_flatten, tree_unflatten

        leaves, vector_spec = tree_flatten(vectors)
        vector_count = len(leaves)
        extras, telemetry_spec = tree_flatten(telemetry)
        leaves.extend(extras)
        devices = {}
        for index, value in enumerate(leaves):
            if torch.is_tensor(value):
                devices.setdefault(value.device, []).append(index)
        for indices in devices.values():
            # Pack by dtype so integer timesteps and diagnostic flags stay exact.
            groups = {}
            for index in indices:
                groups.setdefault(leaves[index].dtype, []).append(index)
            chunks = [torch.cat([leaves[i].detach().reshape(-1) for i in group]).view(torch.uint8)
                      for group in groups.values()]
            packed = torch.cat(chunks).cpu()
            for chunk, (dtype, group) in zip(packed.split([c.numel() for c in chunks]), groups.items()):
                # Mixed dtypes can place a chunk at an unaligned byte offset.
                data = chunk.clone().view(dtype).tolist()
                offset = 0
                for i in group:
                    end = offset + leaves[i].numel()
                    leaves[i] = float(data[offset]) if i >= vector_count and end == offset + 1 else data[offset:end]
                    offset = end
        return (
            tree_unflatten(leaves[:vector_count], vector_spec),
            to_jsonable(tree_unflatten(leaves[vector_count:], telemetry_spec)),
        )

    def finish(self, result, guard, callbacks=()):
        diagnostics = dict(result.diagnostics or {})
        if guard.observed_fraction is not None:
            diagnostics.update(
                moe_expert_touch_fraction=guard.observed_fraction,
                moe_expert_touch_exceeded=guard.exceeded,
            )
        (rows, per_sample, weighted), telemetry = self._materialize(
            (self.rows, self._vector(result.per_sample_loss), self._vector(result.weighted_loss)),
            {"auxiliary_losses": result.auxiliary_losses or {}, "diagnostics": diagnostics},
        )
        losses, times, weights, sizes = [], [], [], []
        raw_total = 0.0
        for i, (loss, pre, steps, scale) in enumerate(rows):
            value, raw = float(loss[0]), float(pre[0])
            if callbacks:
                started, forward, backward, completed = callbacks
                if callable(started):
                    started(i + 1, len(rows))
                if callable(forward):
                    forward(raw)
            if not math.isfinite(value):
                return {"loss": value, "loss_pre_accum": raw, "non_finite_loss": True}
            if callbacks:
                if callable(backward):
                    backward(value)
                if callable(completed):
                    completed(value)
            losses.append(value)
            times.extend(steps)
            weights.extend(scale)
            sizes.append(max(1, len(steps)))
            raw_total += raw * sizes[-1]
        return dict(
            **telemetry, loss=value, loss_pre_accum=raw, timesteps=steps, loss_weights=scale,
            per_sample_loss=per_sample, weighted_loss=weighted,
            loss_values=losses, timesteps_all=times, loss_weights_all=weights, microbatch_sizes=sizes,
            loss_step_mean=raw_total / sum(sizes),
        )


def accumulate_training_gradients(
    *,
    trainer: Any,
    grad_accum: int,
    build_batch: Callable[[int], dict[str, Any]],
    params: list[Any],
    gradient_cpu_offload: bool,
    gradient_cpu_offload_bitpack: bool = False,
    oom_error_predicate: Callable[[RuntimeError], bool] | None = None,
    defer_step_events: bool = False,
    on_forward_started: Callable[[int, int], None] | None = None,
    on_forward_completed: Callable[[Any], None] | None = None,
    on_backward_started: Callable[[Any], None] | None = None,
    on_backward_completed: Callable[[Any], None] | None = None,
    on_microstep_completed: Callable[[int], None] | None = None,
    finish_backward_offloads: Callable[[], None] | None = None,
    expert_touch_guard_mode: str = "off",
    expert_touch_max_fraction: float = 1.0,
    microbatch_weight_cache_bytes: int = 0,
    in_backward_experts: Any | None = None,
    fp4_seed: int | None = None,
    gradient_buffer: GradientBuffer | None = None,
) -> GradientAccumulationResult:
    sync_gradients = getattr(getattr(trainer, "pipeline", None), "sync_optimizer_gradients", None)
    training_paged_pool = getattr(trainer, "_training_paged_pool", None)
    config = getattr(trainer, "config", None)
    config_training = getattr(config, "training", None)
    grad_accum_schedule = str(getattr(config_training, "grad_accum_schedule", "sequential")).strip().lower()
    if grad_accum_schedule not in {"sequential", "layerwise"}:
        raise ValueError(f"Unsupported training.grad_accum_schedule {grad_accum_schedule!r}.")
    if grad_accum_schedule == "layerwise":
        from mirai.core.training.runtime.layerwise_microbatch import (
            LayerwiseMicrobatchConfig,
            execute_layerwise_microbatches,
        )

        config_memory = getattr(config, "memory", None)
        config_adapter = getattr(config, "adapter", None)
        incompatible = {
            "gradient_buffer": gradient_buffer is not None,
            "in_backward_experts": in_backward_experts is not None,
            "microbatch_weight_cache_bytes": microbatch_weight_cache_bytes != 0,
            "gradient_cpu_offload": gradient_cpu_offload or gradient_cpu_offload_bitpack,
            "fp4_training_recipe": getattr(config_training, "fp4_training_recipe", "off") != "off",
            "backward_compaction_mode": getattr(config_training, "backward_compaction_mode", "off") != "off",
            "prior_ratio": float(getattr(config_training, "prior_ratio", 0.0)) > 0.0,
            "activation_compression": bool(getattr(config_training, "activation_compression", False)),
            "activation_cpu_offload": bool(getattr(config_training, "activation_cpu_offload", False)),
            "tape_sac": (
                str(getattr(config_memory, "activation_checkpointing_policy", "standard")).strip().lower() == "tape_sac"
                or getattr(trainer, "_tape_sac_controller", None) is not None
            ),
            "retain_graph": bool(getattr(config_training, "retain_graph", False)),
            "adapter.type=selected_expert": str(getattr(config_adapter, "type", "")).strip().lower() == "selected_expert",
            "unified_paged_vram_pool": (
                bool(getattr(config_memory, "unified_paged_vram_pool", False))
                and not bool(getattr(config_memory, "unified_paged_vram_pool_training", False))
            ),
            "packed_stream_gds": (
                bool(getattr(config_memory, "packed_stream_gds", False))
                or str(getattr(config_memory, "weight_residency_strategy", "")).strip().lower() == "gds"
                or str(getattr(config_memory, "packed_stream_backend", "")).strip().lower() == "gds"
                or bool(getattr(config_memory, "packed_stream_gds_batch_depth", 0))
                or bool(getattr(config_memory, "packed_stream_gds_vram_lookahead_slots", 0))
                or bool(getattr(config_memory, "packed_stream_gds_allow_compat", False))
            ),
            "adapter.perft_e_enabled=true": bool(getattr(config_adapter, "perft_e_enabled", False)),
        }
        for name, enabled in incompatible.items():
            if enabled:
                raise ValueError(f"training.grad_accum_schedule='layerwise' is incompatible with {name}.")
        pipeline = getattr(trainer, "pipeline", None)
        build_adapter = getattr(pipeline, "build_layerwise_microbatch_adapter", None)
        adapter = build_adapter(trainer) if callable(build_adapter) else None
        if adapter is None:
            raise ValueError("The active model family does not support training.grad_accum_schedule='layerwise'.")
        read_cost = getattr(config_training, "layerwise_replay_read_ms_per_mib", 0.0)
        read_basis = getattr(config_training, "layerwise_replay_read_basis", "logical")
        history_key = "_layerwise_storage_bytes" if read_basis == "storage" else "_layerwise_replay_bytes"
        traffic_aware = bool(getattr(config_training, "layerwise_traffic_aware_checkpointing", False))
        churn_tracker = None
        previous_traffic_penalties: tuple[float, ...] = ()
        if traffic_aware:
            from mirai.core.training.residency.residency_plan import EvictionChurnTracker

            churn_tracker = getattr(pipeline, "_layerwise_churn_tracker", None)
            if churn_tracker is None:
                churn_tracker = EvictionChurnTracker()
                setattr(pipeline, "_layerwise_churn_tracker", churn_tracker)
            previous_traffic_penalties = tuple(getattr(pipeline, "_layerwise_traffic_penalties", ()))

        def check_diagnostics(diagnostics: Any) -> dict[str, Any]:
            guard = enforce_expert_touch_guard(
                diagnostics, mode=expert_touch_guard_mode, max_fraction=expert_touch_max_fraction
            )
            if guard.observed_fraction is None:
                return {}
            return {
                "moe_expert_touch_fraction": guard.observed_fraction,
                "moe_expert_touch_exceeded": guard.exceeded,
            }

        try:
            with training_paged_pool.step_scope() if training_paged_pool is not None else nullcontext():
                try:
                    last_metrics, non_finite_loss, _ = execute_layerwise_microbatches(
                        adapter=adapter,
                        grad_accum=grad_accum,
                        build_batch=build_batch,
                        params=params,
                        config=LayerwiseMicrobatchConfig(
                            window=int(getattr(config_training, "layerwise_microbatch_window", 0)),
                            boundary_codec=str(getattr(config_training, "layerwise_boundary_codec", "bf16")),
                            boundary_budget_gib=float(getattr(config_training, "layerwise_boundary_budget_gib", 0.0)),
                            spill_dir=getattr(config_training, "layerwise_spill_dir", ""),
                            spill_layers=getattr(config_training, "layerwise_spill_layers", 0),
                            spill_window_mib=getattr(config_training, "layerwise_spill_window_mib", 0),
                            spill_run_mib=getattr(config_training, "layerwise_spill_run_mib", 0),
                            joint_host_budget_gib=float(getattr(config_training, "layerwise_joint_host_budget_gib", 0.0)),
                            boundary_prefetch=bool(getattr(config_training, "layerwise_boundary_prefetch", False)),
                            boundary_async_compress=bool(getattr(config_training, "layerwise_boundary_async_compress", False)),
                            traffic_aware_checkpointing=traffic_aware,
                            unified_boundary_budget=bool(
                                getattr(getattr(getattr(trainer, "config", None), "memory", None), "residency_unified_boundary_budget", False)
                            ),
                            route_local_replay=bool(getattr(config_training, "layerwise_route_local_replay", False)),
                            auto_window=bool(getattr(config_training, "layerwise_auto_window", False)),
                            checkpoint_interval=int(getattr(config_training, "layerwise_checkpoint_interval", 1)),
                            replay_costs_ms=tuple(getattr(config_training, "layerwise_replay_costs_ms", ())),
                            checkpoint_transfer_ms=tuple(getattr(config_training, "layerwise_checkpoint_transfer_ms", ())),
                            replay_read_ms_per_mib=read_cost,
                            replay_read_basis=read_basis,
                            moe_reconstruction_mib=getattr(config_training, "layerwise_moe_reconstruction_mib", 0),
                            pinned_boundary_layers=int(getattr(config_training, "layerwise_pinned_boundary_layers", -1)),
                            skip_frozen_prefix=bool(getattr(config_training, "layerwise_skip_frozen_prefix", False)),
                            backward_oracle_lookahead=int(getattr(config_training, "layerwise_backward_lookahead", 1)),
                            vram_tail_layers=int(getattr(config_training, "layerwise_vram_tail_layers", 0)),
                            rng_mode=str(getattr(config_training, "layerwise_rng_mode", "strict_rng_free")),
                            scoped_weight_borrow=bool(getattr(config_training, "layerwise_scoped_weight_borrow", False)),
                        ),
                        previous_replay_bytes=getattr(pipeline, history_key, ()) if read_cost else (),
                        churn_tracker=churn_tracker,
                        previous_traffic_penalties=previous_traffic_penalties,
                        on_forward_started=on_forward_started,
                        on_forward_completed=on_forward_completed,
                        on_backward_started=on_backward_started,
                        on_backward_completed=on_backward_completed,
                        on_microstep_completed=on_microstep_completed,
                        finish_backward_offloads=finish_backward_offloads,
                        on_diagnostics_check=check_diagnostics,
                        to_scalar=to_python_scalar,
                        to_list_fn=to_list,
                        to_json_fn=to_jsonable,
                    )
                    if traffic_aware and isinstance(last_metrics, Mapping):
                        diag = last_metrics.get("diagnostics")
                        if isinstance(diag, Mapping) and "layerwise_traffic_penalties" in diag:
                            setattr(
                                pipeline,
                                "_layerwise_traffic_penalties",
                                tuple(float(v) for v in diag["layerwise_traffic_penalties"]),
                            )
                    if callable(sync_gradients):
                        sync_gradients()
                except RuntimeError as exc:
                    if callable(oom_error_predicate) and oom_error_predicate(exc):
                        report_fatal_training_error(exc)
                        raise SystemExit(oom_guidance_message(original_error=str(exc))) from exc
                    raise
        except BaseException:
            for parameter in params:
                parameter.grad = None
            raise
        if read_cost and not non_finite_loss:
            setattr(pipeline, history_key, tuple(last_metrics["diagnostics"]["layerwise_replay_packed_bytes"]))
        return GradientAccumulationResult(last_metrics, 0, non_finite_loss=non_finite_loss)

    with training_paged_pool.step_scope() if training_paged_pool is not None else nullcontext():
        gradient_offload_ops = 0
        if gradient_buffer is not None and (int(grad_accum) != 1 or gradient_cpu_offload or in_backward_experts is not None or fp4_seed is not None):
            raise ValueError("Prepared gradient buffers require one unscaled, device-resident backward.")
        last_metrics: dict[str, Any] = {}
        if gradient_cpu_offload_bitpack and not gradient_cpu_offload:
            raise ValueError("gradient_cpu_offload_bitpack requires gradient_cpu_offload.")
        gradient_transfers = PendingGradientOffload(bitpack=gradient_cpu_offload_bitpack) if gradient_cpu_offload else None
        config_training = getattr(getattr(trainer, "config", None), "training", None)
        control = (getattr(trainer, "router_drift_control", None)
                   if getattr(config_training, "router_drift_control_weight", 0) else None)
        # observe replaces detached anchors without mutating their storage.
        previous_anchors = control.anchors.copy() if control is not None else None
        fp4_mode = str(getattr(config_training, "fp4_training_recipe", "off"))
        fp4_accumulators = None
        fp4_producer_targets = None
        fp4_overflow = False
        hybrid_fp4 = fp4_mode in {"mxfp4_hybrid", "nvfp4_hybrid"}
        if fp4_mode != "off":
            if fp4_mode not in {"mxfp4_grad", "nvfp4_grad", "mxfp4_hybrid", "nvfp4_hybrid"}:
                raise ValueError("unsupported FP4 training reference")
            if gradient_cpu_offload or in_backward_experts is not None:
                raise ValueError("FP4 gradient reference requires deferred, device-resident gradients")
            if any(parameter.grad is not None for parameter in params):
                raise ValueError("FP4 gradient reference requires empty gradients at step start")
            if fp4_seed is None:
                raise ValueError("FP4 training reference requires an explicit optimizer-step seed")
        if fp4_mode in {"mxfp4_grad", "nvfp4_grad"}:
            from mirai.core.training.objectives.fp4_training_recipe import (
                FP32GradientAccumulator,
                FP32GradientProducerRegistry,
                FP32GradientProducerTarget,
                RandomStreams,
                active_fp32_gradient_producer_registry,
            )

            streams = RandomStreams(fp4_seed)
            fp4_accumulators = [FP32GradientAccumulator(fp4_mode.removesuffix("_grad"), streams,
                                                        f"parameter.{index}",
                                                        triton_epilogue=bool(
                                                            getattr(config_training, "fp4_lrmoe_triton_epilogue", False)
                                                        ))
                                for index, _ in enumerate(params)]
            if in_backward_experts is None and gradient_buffer is None:
                fp4_producer_targets = tuple(
                    FP32GradientProducerTarget(parameter, accumulator)
                    for parameter, accumulator in zip(params, fp4_accumulators)
                    if isinstance(parameter, torch.nn.Parameter) and parameter.is_leaf
                    and parameter.is_floating_point()
                ) or None
        weight_cache = None
        if microbatch_weight_cache_bytes:
            from mirai.core.models.compressed_weights.execution.microbatch_weight_cache import (
                MicrobatchWeightCache,
            )

            planner = trainer.pipeline.get_device_residency_planner()
            weight_cache = MicrobatchWeightCache(microbatch_weight_cache_bytes, planner)
            weight_cache.bind_pipeline(trainer.pipeline)
        statistics = StepStatisticsAccumulator()
        callbacks = (on_forward_started, on_forward_completed, on_backward_started, on_backward_completed)
        # Stateful backward paths must reject invalid losses before consuming gradients.
        stateful = in_backward_experts is not None or gradient_buffer is not None or fp4_mode != "off"
        deferred = defer_step_events and not stateful
        eager = not deferred
        try:
            if grad_accum > 1 and getattr(config_training, "expert_major_grad_accum", False):
                from .expert_major_accum import WINDOW_LIMIT, training_windows

                windows = training_windows(build_batch, grad_accum, min(grad_accum, WINDOW_LIMIT))
            else:
                windows = ((i, 1, build_batch(i)) for i in range(int(grad_accum)))
            for micro_batch_index, width, batch in windows:
                if fp4_accumulators is not None:
                    streams.microbatch = micro_batch_index
                if hybrid_fp4:
                    trainer.pipeline.set_hybrid_fp4_microbatch_seed(fp4_seed, micro_batch_index)
                if not deferred and callable(on_forward_started):
                    on_forward_started(int(micro_batch_index) + 1, int(grad_accum))
                compaction = None
                config_training = getattr(getattr(trainer, "config", None), "training", None)
                if getattr(config_training, "backward_compaction_mode", "off") == "lrmoe":
                    from mirai.core.training.objectives.backward_compaction import current_backward_compaction

                    compaction = current_backward_compaction()
                    if compaction is None:
                        raise RuntimeError("lrmoe requires the training-step context")
                    previous_projections = compaction.projections
                producer_context = nullcontext()
                producer_registry = None
                if fp4_producer_targets is not None:
                    producer_registry = FP32GradientProducerRegistry(fp4_producer_targets)
                    producer_context = active_fp32_gradient_producer_registry(producer_registry)
                with producer_context:
                    if control is None:
                        loss_result = _compute_loss_result(trainer, batch)
                    else:
                        from mirai.core.moe.adaptation.router_training import add_drift_loss, collect_router_logits

                        with collect_router_logits() as logits:
                            loss_result = _compute_loss_result(trainer, batch)
                        loss_result = add_drift_loss(loss_result, control, logits, grad_accum, width=width)
                if compaction is not None and compaction.projections == previous_projections:
                    raise RuntimeError("lrmoe requires a supported routed expert projection")
                touch_guard = enforce_expert_touch_guard(
                    loss_result.diagnostics,
                    mode=expert_touch_guard_mode,
                    max_fraction=expert_touch_max_fraction,
                )
                # The objective averages the joined batch and already divides by accumulation.
                loss = loss_result.loss if width == 1 else loss_result.loss * width
                if not torch.is_tensor(loss):
                    loss = torch.tensor(float(loss), dtype=torch.float32)
                if eager or not loss.requires_grad:
                    loss_value = to_python_scalar(loss)
                    if (callable(on_forward_completed) and not deferred) or not math.isfinite(loss_value):
                        raw = to_python_scalar(loss_result.loss_pre_accum)
                        if callable(on_forward_completed) and not deferred:
                            on_forward_completed(raw)
                    if not math.isfinite(loss_value):
                        if control is not None:
                            control.anchors = previous_anchors
                        if deferred and statistics.rows:
                            statistics.finish(loss_result, touch_guard, callbacks)
                        return GradientAccumulationResult(
                            {"loss": loss_value, "loss_pre_accum": raw,
                             "non_finite_loss": True}, gradient_offload_ops, non_finite_loss=True,
                        )
                    if callable(on_backward_started) and not deferred:
                        on_backward_started(loss_value)
                try:
                    if gradient_buffer is not None:
                        gradient_buffer.prepare_backward()
                    if in_backward_experts is None:
                        loss.backward()
                    else:
                        in_backward_experts.backward(loss)
                    if callable(sync_gradients):
                        sync_gradients()
                    if gradient_buffer is not None:
                        gradient_buffer.finish_backward()
                except BaseException:
                    if gradient_buffer is not None:
                        gradient_buffer.discard()
                    raise
                if callable(finish_backward_offloads):
                    finish_backward_offloads()
                if eager and callable(on_backward_completed):
                    on_backward_completed(loss_value)
                if fp4_accumulators is not None:
                    if producer_registry is not None:
                        producer_registry.ensure_no_dense_contributions()
                    for parameter, accumulator in zip(params, fp4_accumulators):
                        # Producer contributions never materialize parameter.grad, so
                        # their overflow state is only visible on the accumulator.
                        fp4_overflow = fp4_overflow or accumulator.overflow
                        gradient = parameter.grad
                        if gradient is None:
                            continue
                        if gradient.is_sparse:
                            raise ValueError("FP4 gradient reference does not support sparse gradients")
                        accumulator.add(gradient)
                        parameter.grad = None
                        fp4_overflow = fp4_overflow or accumulator.overflow
                if gradient_transfers is not None:
                    gradient_transfers.finish()
                    gradient_offload_ops += offload_gradients_to_cpu(params, pending=gradient_transfers)
                if callable(on_microstep_completed):
                    for index in range(micro_batch_index, micro_batch_index + width):
                        on_microstep_completed(index)
                statistics.append(loss, loss_result, width, grad_accum)
                del batch
                if fp4_overflow:
                    break
        except BaseException as exc:
            if gradient_buffer is not None:
                gradient_buffer.discard()
            if fp4_accumulators is not None:
                for parameter, accumulator in zip(params, fp4_accumulators):
                    parameter.grad = None
                    accumulator.discard()
            if isinstance(exc, RuntimeError) and callable(oom_error_predicate) and oom_error_predicate(exc):
                report_fatal_training_error(exc)
                raise SystemExit(oom_guidance_message(original_error=str(exc))) from exc
            raise
        finally:
            try:
                if hybrid_fp4:
                    trainer.pipeline.set_hybrid_fp4_microbatch_seed(None)
            finally:
                try:
                    if gradient_transfers is not None:
                        gradient_transfers.finish()
                finally:
                    if weight_cache is not None:
                        weight_cache.close()
        if fp4_accumulators is not None:
            if not fp4_overflow:
                try:
                    for parameter, accumulator in zip(params, fp4_accumulators):
                        if accumulator.count:
                            accumulator.commit(parameter)
                except FloatingPointError:
                    fp4_overflow = True
            if fp4_overflow:
                for parameter, accumulator in zip(params, fp4_accumulators):
                    parameter.grad = None
                    accumulator.discard()
        if statistics.rows:
            last_metrics = statistics.finish(loss_result, touch_guard, callbacks if deferred else ())
        if control is not None and last_metrics.get("non_finite_loss"):
            control.anchors = previous_anchors
        return GradientAccumulationResult(
            last_metrics=last_metrics,
            gradient_offload_ops=int(gradient_offload_ops),
            non_finite_loss=bool(last_metrics.get("non_finite_loss")),
            non_finite_gradient=fp4_overflow,
        )


def apply_optimizer_update(
    *,
    params: list[Any],
    optimizer: Any,
    scheduler: Any,
    pipeline: Any,
    max_grad_norm: float,
    optimizer_cpu_offload: bool,
    non_finite_gradients: bool,
    non_finite_grad_policy: str,
    consecutive_skipped_steps: int,
    max_consecutive_skipped_steps: int,
    skipped_steps: int,
    global_step: int,
    training_policies: Any | None = None,
    non_finite_source: str = "gradients",
    in_backward_experts: Any | None = None,
) -> OptimizerUpdateResult:
    if in_backward_experts is not None:
        in_backward_experts.enter_outer(non_finite=bool(non_finite_gradients))
    if bool(non_finite_gradients):
        action, next_skips = resolve_non_finite_policy(
            policy=non_finite_grad_policy,
            consecutive_skips=consecutive_skipped_steps,
            max_consecutive_skipped_steps=max_consecutive_skipped_steps,
        )
        if action == "abort":
            raise SystemExit(
                f"Non-finite {str(non_finite_source)} detected before optimizer.step(). "
                "Aborting due non_finite_grad_policy='abort'."
            )
        optimizer.zero_grad(set_to_none=True)
        clear_offloaded_gradients(params)
        pipeline.discard_optimizer_step()
        if training_policies is not None:
            training_policies.after_optimizer_step(optimizer, applied=False)
        if bool(pipeline.supports_runtime_offload_flush()):
            pipeline.flush_runtime_offloads()
        return OptimizerUpdateResult(
            advanced=False,
            grad_norm=None,
            skipped_steps=int(skipped_steps) + 1,
            consecutive_skipped_steps=int(next_skips),
            global_step=int(global_step),
            optimizer_offload_ops=0,
            non_finite_action=str(action),
        )

    if training_policies is not None:
        training_policies.before_optimizer_step(optimizer)
    optimizer_applied = False
    try:
        grad_norm = clip_grad_norm_with_offload(
            params,
            max_norm=float(max_grad_norm),
            gradient_buffer=optimizer_gradient_buffer(optimizer),
        )
        pipeline.prepare_optimizer_step()
        try:
            optimizer.step()
            optimizer_applied = True
        finally:
            pipeline.finish_optimizer_step()
    finally:
        if training_policies is not None:
            training_policies.after_optimizer_step(
                optimizer, applied=optimizer_applied
            )
    optimizer_offload_ops = 0
    if optimizer_cpu_offload:
        optimizer_offload_ops = offload_optimizer_state_to_cpu(optimizer)
    scheduler.step()
    if bool(pipeline.supports_runtime_offload_flush()):
        pipeline.flush_runtime_offloads()
    if in_backward_experts is not None:
        grad_norm = math.hypot(grad_norm, *in_backward_experts.norms)
        in_backward_experts.commit()
    return OptimizerUpdateResult(
        advanced=True,
        grad_norm=float(grad_norm),
        skipped_steps=int(skipped_steps),
        consecutive_skipped_steps=0,
        global_step=int(global_step) + 1,
        optimizer_offload_ops=int(optimizer_offload_ops),
        non_finite_action="",
    )
