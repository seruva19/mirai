"""Offline joint expert calibration with assembled-model prediction replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from mirai.core.models.compressed_weights.quantization.sensitivity import (
    EXPERT_TENSOR_PRECISION_FORMATS,
    reconstruct_projection_format,
)
from mirai.core.models.providers import get_model_family_provider
from mirai.core.moe.calibration.contrast_precision import (
    PROJECTIONS,
    RoutedExpertSamples,
    apply_min_calibration_coverage_fallback,
    highest_precision_candidate_format,
    audit_rare_expert_ptq_degradation,
    block_pareto_frontier,
    contrast_calibrated_weights,
    coupled_model_search,
    frequency_sensitivity_agreement,
    measure_joint_candidates,
    precision_plan_from_blocks,
    target_projection_workspace_bytes,
)
from mirai.core.moe.calibration.router_repair import router_tensor_fingerprint
from mirai.core.training.lifecycle.training_step_pre import (
    _build_training_batch_factory,
    resolve_step_sampling_context,
)

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ContrastPrecisionReport:
    output_path: str
    calibration_steps: int
    candidate_formats: tuple[str, ...]
    estimated_bytes: int
    weighted_error: float
    model_output_mse: float
    contrast_exponent: float
    source_snapshot_bytes: int
    modules: dict[str, dict[str, Any]]
    sensitivity: str = "reconstruction"
    rare_expert_ptq_audit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "status": "ok", "output": self.output_path,
            "calibration_mode": "contrast", "calibration_steps": self.calibration_steps,
            "candidate_formats": list(self.candidate_formats),
            "estimated_bytes": self.estimated_bytes, "weighted_error": self.weighted_error,
            "model_output_mse": self.model_output_mse,
            "contrast_exponent": self.contrast_exponent,
            "source_snapshot_bytes": self.source_snapshot_bytes,
            "sensitivity": self.sensitivity,
            "modules": self.modules,
        }
        if self.rare_expert_ptq_audit is not None:
            payload["rare_expert_ptq_audit"] = self.rare_expert_ptq_audit
        return payload


def run_contrast_precision_calibration_session(
    session: Any, *, output_path: str | Path, calibration_steps: int,
    max_accumulator_gib: float, budget_bytes: int, allowed_formats: Sequence[str],
    rows_per_expert: int = 32, max_frontier_states: int = 4096,
    beam_width: int = 16, max_model_evaluations: int = 512,
    sensitivity: str = "reconstruction",
    overwrite: bool = False,
) -> ContrastPrecisionReport:
    """Produce a lineage-bound plan after bounded measurement and model replay."""
    if torch is None:  # pragma: no cover
        raise RuntimeError("Expert precision calibration requires torch.")
    from mirai.core.training.calibration.expert_precision import _normalize_targets, _source_tensors

    config = session.config
    if str(getattr(config.model.params, "expert_precision_calibration", "off")).strip().lower() != "contrast":
        raise ValueError("Contrast calibration requires model.params.expert_precision_calibration='contrast'.")
    steps = int(calibration_steps)
    workspace_limit = int(float(max_accumulator_gib) * (1024**3))
    formats = tuple(dict.fromkeys(str(value).strip().lower() for value in allowed_formats))
    sensitivity_mode = str(sensitivity).strip().lower()
    if sensitivity_mode not in {"reconstruction", "task_gradient"}:
        raise ValueError("Contrast sensitivity must be 'reconstruction' or 'task_gradient'.")
    if steps <= 0 or budget_bytes <= 0 or workspace_limit <= 0:
        raise ValueError("Contrast calibration requires positive steps and byte bounds.")
    if not formats or any(value not in EXPERT_TENSOR_PRECISION_FORMATS for value in formats):
        raise ValueError("Contrast calibration candidate format is unsupported.")
    if rows_per_expert <= 0 or max_frontier_states <= 0 or beam_width <= 0 or max_model_evaluations <= 0:
        raise ValueError("Contrast calibration search bounds must be positive.")
    if str(config.memory.frozen_weight_quantization).strip().lower() not in {"", "none", "off", "disabled"}:
        raise ValueError("Contrast calibration requires floating-point source weights.")
    if str(config.memory.frozen_weight_packed_state_path).strip() or str(config.memory.expert_precision_plan_path).strip():
        raise ValueError("Contrast calibration cannot consume a packed state or precision plan.")
    if int(getattr(config.training, "blocks_to_swap", 0)) != 0:
        raise ValueError("Contrast calibration replay requires resident expert weights; set training.blocks_to_swap=0.")
    if str(getattr(config.memory, "weight_residency_strategy", "disabled")).strip().lower() not in {"", "disabled", "off", "none"}:
        raise ValueError("Contrast calibration replay requires memory.weight_residency_strategy='disabled'.")
    if float(getattr(config.model.params, "expert_precision_router_norm_fraction", 0.0)) != 0.0:
        raise ValueError("Contrast calibration does not combine with router-norm precision floors.")
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise ValueError(f"Expert precision output already exists: {output}.")
    provider = get_model_family_provider(str(config.model.type))
    if provider is None or not provider.supports_expert_precision_calibration(config):
        raise ValueError("The configured provider does not support expert precision calibration.")
    trainer = session.trainer
    if sensitivity_mode == "task_gradient":
        if (
            bool(getattr(config.training, "compile", False))
            or bool(getattr(config.training, "activation_compression", False))
            or bool(getattr(config.training, "activation_cpu_offload", False))
            or bool(getattr(config.model.params, "moe_fused_qkv_linear", False))
            or bool(getattr(config.model.params, "inference_bf16_fastmath", False))
            or str(getattr(config.memory, "activation_checkpointing_policy", "none")).strip().lower() != "none"
        ):
            raise ValueError("Task-gradient contrast requires eager execution without saved-activation or fused-weight policies.")
        if getattr(getattr(trainer, "training_policies", None), "active_names", ()):
            raise ValueError("Task-gradient contrast requires inactive training policies.")
    targets = _normalize_targets(provider.build_expert_precision_calibration_targets(trainer.pipeline))
    model = trainer.pipeline.get_training_model()
    if model is None:
        raise ValueError("Contrast calibration requires an exposed training model.")
    if sensitivity_mode == "task_gradient" and any(
        bool(getattr(module, "gradient_checkpointing", False)) for module in model.modules()
    ):
        raise ValueError("Task-gradient contrast requires gradient checkpointing to be disabled.")
    registered_storage = {
        (str(value.device), value.untyped_storage().data_ptr())
        for value in (*model.parameters(), *model.buffers())
        if value.device.type != "meta"
    }
    samples = {}
    storage_ids = set()
    snapshot_bytes = 0
    for name, target in targets.items():
        if target.router_weight is None:
            raise ValueError(f"Contrast calibration target {name!r} must expose its router for lineage.")
        if target.supported_formats is not None and not set(formats) <= target.supported_formats:
            raise ValueError(f"Contrast calibration target {name!r} does not support all requested formats.")
        if target.joint_expert_reference is None and getattr(provider, "expert_mlp_execution_spec", None) is None:
            raise ValueError(f"Contrast calibration target {name!r} has no declared expert reference.")
        getter = getattr(target.host, "get_importance_calibration_observer", None)
        if not callable(getter) or getter() is not None:
            raise ValueError(f"Contrast calibration target {name!r} requires an unused observable host.")
        if sensitivity_mode == "task_gradient":
            output_getter = getattr(target.host, "get_expert_output_observer", None)
            output_setter = getattr(target.host, "set_expert_output_observer", None)
            if not callable(output_getter) or not callable(output_setter) or output_getter() is not None:
                raise ValueError(f"Task-gradient contrast target {name!r} requires an unused routed-output host.")
        for projection in PROJECTIONS:
            weight = torch.as_tensor(target.weights[projection])
            if weight.requires_grad or not weight.is_floating_point() or weight.device.type == "meta":
                raise ValueError(f"Contrast calibration requires frozen, materialized weights: {name}.{projection}.")
            identity = (str(weight.device), weight.untyped_storage().data_ptr())
            if identity not in registered_storage:
                raise ValueError("Contrast calibration requires registered source-weight storage.")
            if identity in storage_ids:
                raise ValueError("Contrast calibration requires non-overlapping expert projection storage.")
            storage_ids.add(identity)
            snapshot_bytes += int(weight.numel()) * int(weight.element_size())
        samples[name] = RoutedExpertSamples(
            num_experts=target.num_experts,
            input_dim=int(torch.as_tensor(target.weights["w1"]).shape[-1]),
            rows_per_expert=rows_per_expert,
        )
    sample_limit = sum(observer.max_bytes for observer in samples.values())
    candidate_limit = sum(target.num_experts for target in targets.values()) * len(formats) ** 3 * 512
    if snapshot_bytes + sample_limit + candidate_limit >= workspace_limit:
        raise ValueError(
            f"Contrast calibration needs more than {snapshot_bytes + sample_limit + candidate_limit} bytes "
            "for source snapshots, routed samples and candidate metadata; increase --max-accumulator-gib."
        )
    source_fingerprint = router_tensor_fingerprint(_source_tensors(targets, include_router=True))
    rng = getattr(session, "rng", None)
    rng_state = rng.getstate() if rng is not None else None
    generators = {generator: generator.get_state() for target in targets.values() for generator in target.replay_generators}
    sampling_context = resolve_step_sampling_context(session)
    build_batch = _build_training_batch_factory(session=session, sampling_context=sampling_context)

    def prepare_inputs(batch: Any) -> Any:
        if sensitivity_mode == "task_gradient":
            return trainer.prepare_objective_calibration_inputs(batch, training=False)
        return trainer.prepare_calibration_inputs(batch, training=False)

    observation_prefixes = ("last_", "training_", "_last_", "_training_")
    runtime_observations = (
        [
            (module, {key: value for key, value in vars(module).items() if key.startswith(observation_prefixes)})
            for module in model.modules()
        ]
        if sensitivity_mode == "task_gradient" else []
    )
    validation_state = trainer.begin_validation()
    attached = []
    snapshots = {}
    mutated = False
    teacher_outputs = []
    try:
        for name, target in targets.items():
            target.host.set_importance_calibration_observer(samples[name])
            attached.append(target)
        with torch.no_grad():
            for step in range(steps):
                inputs = prepare_inputs(build_batch(step))
                prediction = trainer.predict_calibration_inputs(inputs)
                if not isinstance(prediction, torch.Tensor) or not prediction.numel() or not bool(torch.isfinite(prediction).all().item()):
                    raise ValueError("Contrast calibration requires finite tensor model predictions.")
                existing_bytes = sum(int(value.numel()) * int(value.element_size()) for value in teacher_outputs)
                if snapshot_bytes + sample_limit + candidate_limit + existing_bytes + prediction.numel() * 4 >= workspace_limit:
                    raise ValueError("Contrast calibration predictions exceed --max-accumulator-gib.")
                teacher_outputs.append(prediction.detach().to(device="cpu", dtype=torch.float32).clone())
        for observer in samples.values():
            observer.recording = False
        min_calibration_tokens = int(
            getattr(config.memory, "expert_ptq_min_calibration_tokens", 0)
        )
        rare_audit_enabled = bool(
            getattr(config.memory, "expert_ptq_rare_audit", False)
        ) or min_calibration_tokens > 0
        unobserved_fallback_format = (
            highest_precision_candidate_format(formats)
            if min_calibration_tokens > 0
            else None
        )
        missing = {name: [i for i, count in enumerate(observer.counts) if not count] for name, observer in samples.items()}
        missing = {name: ids for name, ids in missing.items() if ids}
        if missing and unobserved_fallback_format is None:
            raise ValueError(f"Contrast calibration lacks routed samples for {missing}; increase steps or improve dataset coverage.")
        teacher_bytes = sum(int(value.numel()) * int(value.element_size()) for value in teacher_outputs)
        available = workspace_limit - sample_limit - snapshot_bytes - candidate_limit - teacher_bytes
        if available <= 0:
            raise ValueError("Contrast calibration predictions exceed --max-accumulator-gib.")
        gradient_observers = {}
        if sensitivity_mode == "task_gradient":
            from mirai.core.training.calibration.contrast_gradient import (
                ResidentSavedTensorGuard,
                RoutedOutputGradientObserver,
            )

            trainer.end_validation(validation_state)
            if rng is not None and rng_state is not None:
                rng.setstate(rng_state)
            for generator, state in generators.items():
                generator.set_state(state)
            validation_state = trainer.begin_validation()
            gradient_observers = {
                name: RoutedOutputGradientObserver(target.num_experts)
                for name, target in targets.items()
            }
            parameters = list(model.parameters())
            objective = getattr(trainer, "objective", None)
            objective_parameters = getattr(objective, "get_named_trainable_parameters", None)
            if callable(objective_parameters):
                parameters.extend(parameter for _name, parameter in objective_parameters())
            parameters = list({id(parameter): parameter for parameter in parameters}.values())
            parameter_state = [(parameter, bool(parameter.requires_grad)) for parameter in parameters]
            output_attached = []
            try:
                for parameter, _requires_grad in parameter_state:
                    parameter.requires_grad_(False)
                for name, target in targets.items():
                    target.host.set_expert_output_observer(gradient_observers[name])
                    output_attached.append(target)
                for step in range(steps):
                    batch = build_batch(step)
                    inputs = trainer.prepare_objective_calibration_inputs(batch, training=False)
                    if not isinstance(inputs.noisy_latents, torch.Tensor) or not inputs.noisy_latents.is_floating_point():
                        raise TypeError("Task-gradient contrast requires floating tensor noisy latents.")
                    inputs.noisy_latents = inputs.noisy_latents.detach().requires_grad_(True)
                    guard = ResidentSavedTensorGuard(
                        (*model.parameters(), *model.buffers(), *parameters), max_saved_bytes=available,
                    )
                    for observer in gradient_observers.values():
                        observer.begin_batch(guard)
                    try:
                        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(guard.pack, guard.unpack):
                            prediction = trainer.predict_objective_calibration_inputs(inputs, training=False)
                            teacher = teacher_outputs[step]
                            if not isinstance(prediction, torch.Tensor) or prediction.shape != teacher.shape:
                                raise ValueError("Task-gradient contrast requires a single compatible objective prediction.")
                            if teacher.numel() * 24 >= available:
                                raise ValueError("Task-gradient prediction workspace exceeds --max-accumulator-gib.")
                            difference = prediction.detach().to(device="cpu", dtype=torch.float32) - teacher
                            if not bool(torch.isfinite(difference).all().item()):
                                raise ValueError("Task-gradient contrast produced a non-finite prediction.")
                            mse = float(difference.double().square().mean().item())
                            magnitude = float(teacher.double().square().mean().item())
                            if mse > 1e-10 * max(1.0, magnitude):
                                raise ValueError("Task-gradient objective prediction differs from the reference replay.")
                            result = trainer.evaluate_calibration_task_loss(batch=batch, inputs=inputs, prediction=prediction)
                            weighted = result.weighted_loss
                            if not isinstance(weighted, torch.Tensor) or weighted.ndim != 1 or not weighted.numel():
                                raise ValueError("Task-gradient contrast requires per-sample tensor losses.")
                            loss = weighted.sum()
                            if not bool(torch.isfinite(loss).item()):
                                raise ValueError("Task-gradient contrast requires finite task loss.")
                            torch.autograd.grad(loss, inputs.noisy_latents)
                        for observer in gradient_observers.values():
                            observer.finish_batch()
                    except BaseException:
                        for observer in gradient_observers.values():
                            observer.abort_batch()
                        raise
            finally:
                try:
                    for target in reversed(output_attached):
                        target.host.set_expert_output_observer(None)
                finally:
                    for parameter, requires_grad in parameter_state:
                        parameter.requires_grad_(requires_grad)
        measured = {
            name: measure_joint_candidates(
                target, samples[name], formats=formats,
                execution_spec=getattr(provider, "expert_mlp_execution_spec", None),
                max_workspace_bytes=available,
                unobserved_fallback_format=unobserved_fallback_format,
            )
            for name, target in targets.items()
        }
        fallback_promotions: dict[str, list[dict[str, Any]]] = {}
        if min_calibration_tokens > 0:
            for name in targets:
                counts = {
                    expert_id: int(samples[name].counts[expert_id])
                    for expert_id in range(samples[name].num_experts)
                }
                fallback = apply_min_calibration_coverage_fallback(
                    {name: counts},
                    min_calibration_tokens=min_calibration_tokens,
                    candidate_formats=formats,
                    module_name=name,
                )
                highest = str(fallback["highest_precision_format"])
                fallback_promotions[name] = list(fallback["fallback_promoted_experts"])
                for row in fallback_promotions[name]:
                    expert_id = int(row["expert_id"])
                    restricted = tuple(
                        candidate for candidate in measured[name][expert_id]
                        if all(quant_format == highest for quant_format in candidate.formats)
                    )
                    if not restricted:
                        raise ValueError(
                            "Minimum-calibration fallback requires the highest-precision "
                            "candidate tuple for every projection."
                        )
                    measured[name][expert_id] = restricted
        keys = [(name, expert_id) for name, rows in measured.items() for expert_id in rows]
        if sensitivity_mode == "task_gradient":
            gradient_values = {name: observer.sensitivity() for name, observer in gradient_observers.items()}
            scores = [gradient_values[name][expert_id] for name, expert_id in keys]
            mean_score = sum(scores) / len(scores)
            if mean_score <= 0:
                raise ValueError("Task-gradient contrast has no positive gradient support.")
            scores = [value / mean_score for value in scores]
        else:
            scores = [
                max(item.distortion for item in measured[name][expert_id])
                - min(item.distortion for item in measured[name][expert_id])
                for name, expert_id in keys
            ]
        raw_weights, exponent = contrast_calibrated_weights(scores)
        weights = dict(zip(keys, raw_weights, strict=True))
        frontiers = []
        frontier_bytes = 0
        for name in targets:
            frontier = block_pareto_frontier(
                measured[name], {expert_id: weights[(name, expert_id)] for expert_id in measured[name]},
                budget_bytes=budget_bytes, max_states=max_frontier_states,
                max_workspace_bytes=available - frontier_bytes,
            )
            frontier_bytes += len(frontier) * (128 + 8 * len(measured[name]))
            if frontier_bytes >= available:
                raise ValueError("Block frontiers exceed --max-accumulator-gib.")
            frontiers.append(frontier)
        snapshots = {
            (name, projection): torch.as_tensor(target.weights[projection]).detach().to(device="cpu").clone()
            for name, target in targets.items() for projection in PROJECTIONS
        }

        def replay_model() -> float:
            nonlocal validation_state
            with torch.no_grad():
                trainer.end_validation(validation_state)
                if rng is not None and rng_state is not None:
                    rng.setstate(rng_state)
                for generator, state in generators.items():
                    generator.set_state(state)
                validation_state = trainer.begin_validation()
                squared_sum = 0.0
                total_elements = 0
                for step, teacher in enumerate(teacher_outputs):
                    if teacher.numel() * 24 >= available - frontier_bytes:
                        raise ValueError("Model replay output workspace exceeds --max-accumulator-gib.")
                    inputs = prepare_inputs(build_batch(step))
                    prediction = trainer.predict_calibration_inputs(inputs)
                    if not isinstance(prediction, torch.Tensor) or tuple(prediction.shape) != tuple(teacher.shape):
                        raise ValueError("Model replay prediction shape differs from the reference.")
                    difference = prediction.detach().to(device="cpu", dtype=torch.float32) - teacher
                    if not bool(torch.isfinite(difference).all().item()):
                        raise ValueError("Model replay produced a non-finite prediction.")
                    squared_sum += float(difference.double().square().sum().item())
                    total_elements += int(difference.numel())
            return squared_sum / total_elements

        control_mse = replay_model()
        teacher_magnitude = sum(float(value.double().square().sum().item()) for value in teacher_outputs) / sum(value.numel() for value in teacher_outputs)
        if control_mse > 1e-10 * max(1.0, teacher_magnitude):
            raise ValueError("Unmodified model replay is not deterministic enough for contrast calibration.")

        def score_model(blocks: tuple[Any, ...]) -> float:
            nonlocal mutated
            mutated = True
            with torch.no_grad():
                for block in blocks:
                    target = targets[block.module_name]
                    for expert in block.experts:
                        for projection, quant_format in zip(PROJECTIONS, expert.formats, strict=True):
                            destination = torch.as_tensor(target.weights[projection])[expert.expert_id]
                            source_cpu = snapshots[(block.module_name, projection)][expert.expert_id]
                            if target_projection_workspace_bytes(target, source_cpu.numel(), quant_format) > available - frontier_bytes:
                                raise ValueError("Contrast replay projection packing exceeds --max-accumulator-gib.")
                            source = (
                                source_cpu if target.reconstruct_projection is None
                                else source_cpu.to(destination.device)
                            )
                            restored, _size = reconstruct_projection_format(
                                source, quant_format=quant_format, projection=projection,
                                reconstruct_projection=target.reconstruct_projection,
                            )
                            destination.copy_(restored.to(device=destination.device, dtype=destination.dtype))
            return replay_model()

        selected, output_mse = coupled_model_search(
            frontiers, budget_bytes=budget_bytes, score_model=score_model,
            beam_width=beam_width, max_model_evaluations=max_model_evaluations,
        )
        manifest = session.manifest
        plan = precision_plan_from_blocks(
            selected, budget_bytes=budget_bytes,
            dataset_snapshot_id=str(manifest.dataset_snapshot_id),
            model_snapshot_id=str(manifest.model_snapshot_id),
            config_snapshot_id=str(manifest.config_snapshot_id),
            source_weight_fingerprint=source_fingerprint, weights=weights,
        )
        modules = {}
        for name in targets:
            module_sensitivity = [scores[keys.index((name, expert_id))] for expert_id in measured[name]]
            modules[name] = {
                "num_experts": len(measured[name]),
                "formats": {projection: list(plan.formats_for_module(name)[projection]) for projection in PROJECTIONS},
                "routed_counts": list(samples[name].counts),
                "frequency_sensitivity_agreement": frequency_sensitivity_agreement(samples[name].counts, module_sensitivity),
                "pareto_candidates": len(frontiers[list(targets).index(name)]),
            }
            if rare_audit_enabled:
                selected_rows = {
                    expert.expert_id: expert
                    for block in selected if block.module_name == name
                    for expert in block.experts
                }
                if selected_rows:
                    token_counts = {
                        expert_id: int(samples[name].counts[expert_id])
                        for expert_id in range(samples[name].num_experts)
                    }
                    audit = audit_rare_expert_ptq_degradation(
                        {
                            expert_id: selected_rows[expert_id].distortion
                            for expert_id in selected_rows
                        },
                        token_counts,
                        gate_weighted_quant_error={
                            expert_id: selected_rows[expert_id].distortion * weights[(name, expert_id)]
                            for expert_id in selected_rows
                        },
                        selected_formats={
                            expert_id: selected_rows[expert_id].formats
                            for expert_id in selected_rows
                        },
                        rare_token_threshold=(
                            float(min_calibration_tokens) if min_calibration_tokens > 0 else None
                        ),
                    )
                    audit["fallback_promoted_experts"] = fallback_promotions.get(name, [])
                    modules[name]["rare_expert_ptq_audit"] = audit
            if sensitivity_mode == "task_gradient":
                modules[name]["gradient_route_counts"] = gradient_observers[name].counts.tolist()
                modules[name]["gradient_sensitivity"] = module_sensitivity
    finally:
        try:
            try:
                if mutated:
                    with torch.no_grad():
                        for name, target in targets.items():
                            for projection in PROJECTIONS:
                                destination = torch.as_tensor(target.weights[projection])
                                source = snapshots[(name, projection)]
                                for expert_id in range(target.num_experts):
                                    restored = source[expert_id].to(device=destination.device, dtype=destination.dtype)
                                    destination[expert_id].copy_(restored)
                                    if not torch.equal(destination[expert_id], restored):
                                        raise RuntimeError("Contrast calibration could not restore expert weights exactly.")
            finally:
                for target in reversed(attached):
                    target.host.clear_importance_calibration_observer()
        finally:
            try:
                trainer.end_validation(validation_state)
                if rng is not None and rng_state is not None:
                    rng.setstate(rng_state)
                for generator, state in generators.items():
                    generator.set_state(state)
            finally:
                for module, observations in runtime_observations:
                    for key in tuple(vars(module)):
                        if key.startswith(observation_prefixes) and key not in observations:
                            delattr(module, key)
                    for key, value in observations.items():
                        setattr(module, key, value)
    if router_tensor_fingerprint(_source_tensors(targets, include_router=True)) != source_fingerprint:
        raise RuntimeError("Contrast calibration changed its source-weight fingerprint.")
    plan.save(output)
    audit_summary = None
    if rare_audit_enabled:
        module_audits = {
            name: row["rare_expert_ptq_audit"]
            for name, row in modules.items()
            if "rare_expert_ptq_audit" in row
        }
        audit_summary = {
            "modules": module_audits,
            "fallback_promoted_experts": [
                row for rows in fallback_promotions.values() for row in rows
            ],
        }
    return ContrastPrecisionReport(
        str(output), steps, formats, plan.estimated_bytes, plan.weighted_error,
        output_mse, exponent, snapshot_bytes, modules, sensitivity_mode,
        audit_summary,
    )
