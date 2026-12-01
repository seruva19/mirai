"""Bounded graph-free fitting of post-router expert input scales."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from mirai.core.models.providers import get_model_family_provider
from mirai.core.models.compressed_weights.quantization.sensitivity import projection_pack_workspace_bytes
from mirai.core.moe.calibration.expert_input_scale import (
    ExpertInputScale,
    ExpertInputScaleArtifact,
    FINGERPRINT_WORKSPACE_BYTES,
    precision_plan_fingerprint,
    target_fingerprints,
    validate_scale_lineage,
)
from mirai.core.moe.calibration.precision import TensorPrecisionPlan, load_precision_plan
from mirai.core.training.calibration.router_repair import _inputs_payload, _payload_inputs
from mirai.core.training.lifecycle.session_state import capture_torch_rng_state, restore_torch_rng_state
from mirai.core.training.lifecycle.training_step_pre import _build_training_batch_factory, resolve_step_sampling_context


def _copy_tree(value: Any, *, device: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device).clone()
    if isinstance(value, dict):
        return {key: _copy_tree(child, device=device) for key, child in value.items()}
    if isinstance(value, list):
        return [_copy_tree(child, device=device) for child in value]
    if isinstance(value, tuple):
        return tuple(_copy_tree(child, device=device) for child in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported calibration input value {type(value).__name__}.")


def _tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, dict):
        return sum(_tensor_bytes(child) for child in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(child) for child in value)
    return 0


@dataclass(frozen=True)
class ExpertInputScaleFitReport:
    artifact: ExpertInputScaleArtifact
    train_examples: int
    holdout_examples: int
    evaluations: int
    workspace_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_examples": self.train_examples,
            "holdout_examples": self.holdout_examples,
            "evaluations": self.evaluations,
            "workspace_bytes": self.workspace_bytes,
            "baseline_mse": self.artifact.baseline_mse,
            "fitted_mse": self.artifact.fitted_mse,
        }


def fit_expert_input_scale_session(
    session: Any, *, plan_path: str | Path, train_examples: int, holdout_examples: int,
    iterations: int, max_evaluations: int, step_size: float, max_workspace_bytes: int,
    seed: int = 0,
) -> ExpertInputScaleFitReport:
    """Fit packed expert replay against paired floating-model predictions.

    Resident source experts are restored on every exit. The workspace bound
    covers retained CPU examples and packed replay buffers; model activations
    remain bounded by a single graph-free model forward.
    """
    if train_examples <= 0 or holdout_examples <= 0 or iterations <= 0:
        raise ValueError("Expert input scale requires positive train, holdout and iteration counts.")
    if max_evaluations < 4 + 2 * iterations or not 0.0 < step_size <= 1.0 or max_workspace_bytes <= FINGERPRINT_WORKSPACE_BYTES:
        raise ValueError("Expert input scale evaluation or workspace bounds are invalid.")
    config = session.config
    memory = config.memory
    policies = getattr(session.trainer, "training_policies", None)
    if tuple(getattr(policies, "active_names", ())):
        raise ValueError("Expert input scale fitting does not support active training policies.")
    if str(memory.frozen_weight_quantization).strip().lower() not in {"", "none", "off", "disabled"}:
        raise ValueError("Expert input scale fitting requires a floating source model.")
    if (str(memory.frozen_weight_packed_state_path).strip() or str(memory.expert_precision_plan_path).strip()
            or str(getattr(memory, "expert_input_scale_path", "")).strip() or bool(memory.quantize_experts_on_load)):
        raise ValueError("Expert input scale fitting cannot load packed or pre-scaled weights.")
    if str(memory.router_quantization).strip().lower() not in {"", "disabled", "off", "none"}:
        raise ValueError("Expert input scale fitting requires an unquantized router.")
    if int(config.training.blocks_to_swap) or str(memory.weight_residency_strategy).strip().lower() not in {"", "disabled", "off", "none"}:
        raise ValueError("Expert input scale fitting requires resident source weights.")
    if str(getattr(memory, "nvfp4_scale_rule", "standard")).strip().lower() != "standard":
        raise ValueError("Expert input scale fitting requires standard NVFP4 scaling.")
    provider = get_model_family_provider(str(config.model.type))
    if provider is None or not provider.expert_input_scale:
        raise ValueError("The model provider does not support expert input scales.")
    plan = load_precision_plan(plan_path)
    if not isinstance(plan, TensorPrecisionPlan):
        raise ValueError("Expert input scale fitting requires a schema-v2 tensor precision plan.")
    if not any(item.quant_format in {"gguf_iq1", "gguf_iq2", "gguf_iq3"} for item in plan.assignments):
        raise ValueError("Expert input scale fitting requires a sub-4-bit expert allocation.")
    targets = provider.build_expert_input_scale_targets(session.trainer.pipeline)
    if set(plan.module_names()) != set(targets):
        raise ValueError("Expert input scale plan topology does not match the model.")
    for name, target in targets.items():
        if any(len(values) != int(target.weights["w1"].shape[0]) for values in plan.formats_for_module(name).values()):
            raise ValueError("Expert input scale plan expert counts do not match the model.")
    packed_upper = sum(
        int(weight.numel()) * 8 + int(weight.shape[0]) * 4096
        for target in targets.values() for weight in target.weights.values()
    )
    packing_scratch = max(
        projection_pack_workspace_bytes(
            targets[item.module_name].weights[item.projection][item.expert_id].numel(), item.quant_format,
        )
        for item in plan.assignments
    )
    minimum_workspace = FINGERPRINT_WORKSPACE_BYTES + 2 * packed_upper + packing_scratch
    if minimum_workspace >= max_workspace_bytes:
        raise ValueError("Expert input scale packed construction exceeds the workspace bound.")
    source, _plan_source, topology = target_fingerprints(targets)
    manifest = session.manifest
    initial = ExpertInputScaleArtifact(
        plan_fingerprint=precision_plan_fingerprint(plan), source_fingerprint=source,
        topology_fingerprint=topology, dataset_snapshot_id=str(manifest.dataset_snapshot_id),
        model_snapshot_id=str(manifest.model_snapshot_id), config_snapshot_id=str(manifest.config_snapshot_id),
        scales={name: (1.0,) * target.width for name, target in targets.items()},
        baseline_mse=0.0, fitted_mse=0.0,
    )
    validate_scale_lineage(initial, plan, targets)
    if int(plan.estimated_bytes) + minimum_workspace >= max_workspace_bytes:
        raise ValueError("Expert input scale packed plan exceeds its workspace bound.")
    trainer = session.trainer
    rng = getattr(session, "rng", None)
    rng_state = rng.getstate() if rng is not None else None
    validation_state = trainer.begin_validation()
    examples = []
    example_bytes = 0
    evaluations = 0
    workspace_bytes = 0
    try:
        build_batch = _build_training_batch_factory(
            session=session, sampling_context=resolve_step_sampling_context(session),
        )
        with torch.no_grad():
            for index in range(train_examples + holdout_examples):
                inputs = trainer.prepare_calibration_inputs(build_batch(index), training=False)
                raw_payload = _inputs_payload(inputs)
                state = capture_torch_rng_state()
                if example_bytes + _tensor_bytes(raw_payload) + _tensor_bytes(state) + int(plan.estimated_bytes) + minimum_workspace >= max_workspace_bytes:
                    raise ValueError("Expert input scale examples exceed the workspace bound.")
                payload = _copy_tree(raw_payload, device="cpu")
                prediction = trainer.predict_calibration_inputs(inputs)
                if not isinstance(prediction, torch.Tensor) or not prediction.numel() or not bool(torch.isfinite(prediction).all()):
                    raise ValueError("Expert input scale teacher prediction must be finite and nonempty.")
                if example_bytes + _tensor_bytes(payload) + prediction.numel() * 4 + _tensor_bytes(state) + int(plan.estimated_bytes) + minimum_workspace >= max_workspace_bytes:
                    raise ValueError("Expert input scale predictions exceed the workspace bound.")
                teacher = prediction.detach().to(device="cpu", dtype=torch.float32).clone()
                example_bytes += _tensor_bytes(payload) + _tensor_bytes(teacher) + _tensor_bytes(state)
                if example_bytes + int(plan.estimated_bytes) + minimum_workspace >= max_workspace_bytes:
                    raise ValueError("Expert input scale examples exceed the workspace bound.")
                examples.append((payload, teacher, state))

            with ExitStack() as stack:
                scales = {}
                packed_bytes = 0
                for name, target in sorted(targets.items()):
                    scale = ExpertInputScale(torch.ones(target.width)).to(target.weights["w1"].device)
                    target.host.set_expert_input_scale(scale)
                    stack.callback(target.host.set_expert_input_scale, None)
                    restore = target.begin_replay(plan.formats_for_module(name))
                    stack.callback(restore)
                    packed_bytes += int(target.replay_bytes())
                    workspace_bytes = minimum_workspace + example_bytes + sum(item.scale.numel() * 4 for item in (*scales.values(), scale))
                    if packed_bytes > packed_upper:
                        raise ValueError("Expert input scale packed output exceeds its preflight bound.")
                    if workspace_bytes > max_workspace_bytes:
                        raise ValueError("Expert input scale replay exceeds the workspace bound.")
                    scales[name] = scale

                def evaluate(rows):
                    nonlocal evaluations
                    evaluations += 1
                    if evaluations > max_evaluations:
                        raise RuntimeError("Expert input scale exhausted its evaluation bound.")
                    total = 0.0
                    count = 0
                    for payload, teacher, state in rows:
                        restore_torch_rng_state(state)
                        device_inputs = _payload_inputs(_copy_tree(payload, device=session.compute_device))
                        prediction = trainer.predict_calibration_inputs(device_inputs)
                        if not isinstance(prediction, torch.Tensor) or tuple(prediction.shape) != tuple(teacher.shape):
                            raise ValueError("Expert input scale replay prediction shape changed.")
                        delta = prediction.detach().to(device="cpu", dtype=torch.float32) - teacher
                        if not bool(torch.isfinite(delta).all()):
                            raise ValueError("Expert input scale replay produced non-finite predictions.")
                        total += sum(float(chunk.double().square().sum()) for chunk in delta.reshape(-1).split(1 << 16))
                        count += int(delta.numel())
                    return total / count

                train_rows = examples[:train_examples]
                holdout_rows = examples[train_examples:]
                current = evaluate(train_rows)
                repeated = evaluate(train_rows)
                if abs(current - repeated) > 1e-10 * max(1.0, current):
                    raise ValueError("Expert input scale replay is not deterministic enough to fit.")
                baseline = evaluate(holdout_rows)
                generator = torch.Generator(device="cpu").manual_seed(int(seed))
                names = tuple(scales)
                for iteration in range(iterations):
                    scale = scales[names[iteration % len(names)]].scale
                    original = scale.clone()
                    direction = (torch.randint(0, 2, original.shape, generator=generator, dtype=torch.int64).float() * 2 - 1).to(original.device)
                    best = current
                    chosen = original
                    for sign in (1.0, -1.0):
                        proposal = (original.log() + sign * float(step_size) * direction).exp().clamp_(0.25, 4.0)
                        scale.copy_(proposal)
                        score = evaluate(train_rows)
                        if score < best:
                            best, chosen = score, proposal.clone()
                    scale.copy_(chosen)
                    current = best
                fitted = evaluate(holdout_rows)
                if fitted > baseline + 1e-12:
                    for scale in scales.values():
                        scale.scale.fill_(1.0)
                    fitted = baseline
                values = {name: tuple(float(value) for value in scale.scale.cpu().tolist()) for name, scale in scales.items()}
        if target_fingerprints(targets)[0] != source:
            raise RuntimeError("Expert input scale replay changed source weights or router state.")
        artifact = ExpertInputScaleArtifact(
            plan_fingerprint=initial.plan_fingerprint, source_fingerprint=source,
            topology_fingerprint=topology, dataset_snapshot_id=initial.dataset_snapshot_id,
            model_snapshot_id=initial.model_snapshot_id, config_snapshot_id=initial.config_snapshot_id,
            scales=values, baseline_mse=baseline, fitted_mse=fitted,
        ).validate()
        return ExpertInputScaleFitReport(artifact, train_examples, holdout_examples, evaluations, workspace_bytes)
    finally:
        trainer.end_validation(validation_state)
        if rng is not None and rng_state is not None:
            rng.setstate(rng_state)
