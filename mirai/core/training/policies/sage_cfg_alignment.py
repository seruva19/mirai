"""Training-only SAGE alignment of paired MoE writes.

Implements equations 8--10 of https://arxiv.org/abs/2609.34525.  Conditional
columns are detached; unconditional writes and their norm remain learnable.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
from typing import Any, Callable, Mapping

import torch

from mirai.core.training.training_policy import PredictionContext, TrainingPolicy
from mirai.core.training.training_policy import register_training_policy
from mirai.core.training.strategies.base import TrainingInputs


POLICY_NAME = "sage_cfg_alignment"


def sage_alignment_loss(
    conditional: torch.Tensor,
    unconditional: torch.Tensor,
    *,
    split_factor: int,
    epsilon: float = 1e-12,
    columns: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize the squared residual to a sampled conditional subspace.

    Both operands use [batch, token, hidden] layout.  Only the unconditional
    branch receives gradients from this term; rank-deficient QR is rejected.
    """
    if conditional.ndim != 3 or conditional.shape != unconditional.shape:
        raise ValueError("SAGE requires paired [batch, token, hidden] writes.")
    if conditional.device != unconditional.device:
        raise ValueError("SAGE paired writes must share a device.")
    if isinstance(split_factor, bool) or int(split_factor) != split_factor or split_factor < 2:
        raise ValueError("SAGE split_factor must be an integer >= 2.")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("SAGE epsilon must be finite and positive.")
    d = int(conditional.shape[-1])
    n = int(conditional.shape[0] * conditional.shape[1])
    m = min(n, d // int(split_factor))
    if m < 1:
        raise ValueError("SAGE needs nonempty writes and hidden width >= split_factor.")
    if columns is None:
        columns = torch.randperm(n, device=conditional.device)[:m]
    if columns.ndim != 1 or columns.numel() != m or columns.dtype != torch.long:
        raise ValueError("SAGE column indices must contain exactly m int64 entries.")
    if columns.device != conditional.device:
        raise ValueError("SAGE column indices must share the activation device.")
    if bool(((columns < 0) | (columns >= n)).any()) or int(torch.unique(columns).numel()) != m:
        raise ValueError("SAGE column indices must be distinct and in range.")
    fc = conditional.detach().reshape(n, d).T.float().index_select(1, columns)
    fu = unconditional.reshape(n, d).T.float()
    q, r = torch.linalg.qr(fc, mode="reduced")
    tolerance = torch.finfo(r.dtype).eps * max(fc.shape) * torch.linalg.vector_norm(fc)
    if bool((torch.abs(torch.diagonal(r)) <= tolerance).any()):
        raise ValueError("SAGE conditional columns are rank deficient; reduce split size.")
    residual = fu - q @ (q.T @ fu)
    return residual.square().sum() / fu.square().sum().clamp_min(float(epsilon))


def _options(config: Any) -> Mapping[str, Any]:
    return getattr(config.training, "policy_options", {}).get(POLICY_NAME, {})


def _validate_config(config: Any) -> list[str]:
    options = _options(config)
    if not options.get("enabled", False):
        return []
    errors = []
    unknown = set(options) - {"enabled", "weight", "split_factor", "epsilon"}
    if unknown:
        errors.append("unknown option(s): " + ", ".join(sorted(unknown)))
    weight = float(options.get("weight", 0.0))
    epsilon = float(options.get("epsilon", 1e-12))
    split = options.get("split_factor", 4)
    if not math.isfinite(weight) or weight <= 0:
        errors.append("weight must be finite and > 0")
    if not math.isfinite(epsilon) or epsilon <= 0:
        errors.append("epsilon must be finite and > 0")
    if isinstance(split, bool) or not isinstance(split, int) or split < 2:
        errors.append("split_factor must be an integer >= 2")
    if str(config.strategy.type).lower() != "text_to_video":
        errors.append("requires strategy.type='text_to_video'")
    if float(config.strategy.params.get("conditioning_dropout_p", 0.0)) != 0:
        errors.append("requires conditioning_dropout_p=0")
    if not math.isfinite(float(config.strategy.params.get("empty_text_embed", 0.0))):
        errors.append("empty_text_embed must be finite")
    if str(config.training.objective).lower() != "flow_matching":
        errors.append("requires training.objective='flow_matching'")
    from mirai.core.models.providers import get_model_family_provider

    provider = get_model_family_provider(config.model.type)
    checkpoint = str(config.training.gradient_checkpointing).lower()
    if config.training.compile or (checkpoint != "off" and not (
        provider and provider.sage_checkpointing and checkpoint in {"standard", "on", "true"}
    )):
        errors.append("requires supported checkpointing and compile off")
    if str(config.memory.activation_checkpointing_policy).lower() != "none":
        errors.append("requires memory.activation_checkpointing_policy='none'")
    strategy = str(config.memory.weight_residency_strategy).lower()
    if int(config.training.blocks_to_swap) or (strategy != "disabled" and not (
        provider and provider.sage_layer_pingpong and strategy == "layer_pingpong"
    )):
        errors.append("requires resident weights")
    if str(config.model.params.moe_balance_scope).lower() != "microbatch" or float(config.model.params.moe_bias_update_rate) != 0:
        errors.append("requires microbatch routing balance and moe_bias_update_rate=0")
    if str(config.training.backward_compaction_mode).lower() != "off":
        errors.append("requires backward compaction off")
    if (int(config.training.moe_token_chunk_size) != 0
            or bool(config.model.params.moe_routing_health)
            or str(config.dataset.moe_routing.specialization_mode).lower() != "emergent"
            or config.training.policy_modules):
        errors.append("requires token chunking, routing-health, dataset routing, and custom policies off")
    if (float(config.model.params.lora_dropout) != 0
            or float(config.adapter.rank_dropout) != 0
            or float(config.adapter.lora_parameter_dropout) != 0):
        errors.append("requires LoRA activation, rank, and parameter dropout off")
    if any(name != POLICY_NAME and bool(value.get("enabled", False))
           for name, value in config.training.policy_options.items()):
        errors.append("cannot combine with another enabled training policy")
    return errors


@contextmanager
def _capture(layers: tuple[tuple[str, Any], ...]):
    outputs: dict[str, torch.Tensor] = {}
    handles = []
    try:
        for name, module in layers:
            def save(_module: Any, _args: Any, output: Any, *, key: str = name) -> None:
                if key in outputs or not isinstance(output, torch.Tensor):
                    raise RuntimeError("SAGE requires one tensor write per named MoE layer.")
                outputs[key] = output
            handles.append(module.register_forward_hook(save))
        yield outputs
    finally:
        for handle in handles:
            handle.remove()


class SageCfgAlignmentPolicy(TrainingPolicy):
    name = POLICY_NAME
    priority = 140

    def __init__(self, *, weight: float, split_factor: int, epsilon: float, empty_value: float,
                 runtime_config: Any = None):
        self.weight, self.split_factor, self.epsilon = weight, split_factor, epsilon
        self.empty_value = empty_value
        self.runtime_config = runtime_config
        self.runtime = None
        self.layers: tuple[tuple[str, Any], ...] = ()
        self._active = False
        self._loss: torch.Tensor | None = None

    def claims_prediction(self) -> bool:
        return True

    def configure_pipeline(self, pipeline: Any) -> None:
        build_runtime = getattr(pipeline, "build_sage_alignment_runtime", None)
        if callable(build_runtime):
            self.runtime = build_runtime(
                config=self.runtime_config, split_factor=self.split_factor, epsilon=self.epsilon,
            )
        if self.runtime is not None:
            return
        self.layers = tuple(pipeline.sage_alignment_layers())
        if not self.layers or len({name for name, _ in self.layers}) != len(self.layers):
            raise ValueError("SAGE requires provider-declared, uniquely named MoE layers.")

    def before_forward(self, pipeline: Any, batch: Mapping[str, Any], *, training: bool) -> None:
        self._active = bool(training) and str(batch.get("source_type", "")).lower() != "regularization"
        self._loss = None

    def predict(self, *, pipeline: Any, inputs: Any, predict: Callable[[Any], Any], training: bool) -> Any:
        if not training or not self._active:
            return predict(inputs)
        if self.runtime is not None:
            prediction, loss = self.runtime.predict(inputs, predict)
            self._loss = self.weight * loss
            return prediction
        if not isinstance(inputs, TrainingInputs) or not isinstance(inputs.text_embeds.get("t5"), torch.Tensor):
            raise TypeError("SAGE requires standard tensor text-to-video training inputs.")
        if inputs.extra_forward_kwargs:
            raise ValueError("SAGE does not support extra forward conditioning.")
        uncond_text = dict(inputs.text_embeds)
        uncond_text["t5"] = torch.full_like(uncond_text["t5"], self.empty_value)
        uncond_inputs = replace(inputs, text_embeds=uncond_text)
        with _capture(self.layers) as unconditional:
            predict(uncond_inputs)
        with _capture(self.layers) as conditional:
            prediction = predict(inputs)
        names = {name for name, _ in self.layers}
        if set(conditional) != names or set(unconditional) != names:
            raise RuntimeError("SAGE did not capture every provider-declared layer in both branches.")
        terms = [sage_alignment_loss(conditional[name], unconditional[name],
                                     split_factor=self.split_factor, epsilon=self.epsilon)
                 for name, _ in self.layers]
        self._loss = self.weight * torch.stack(terms).sum()
        return prediction

    def prediction_auxiliary_losses(self, context: PredictionContext) -> Mapping[str, Any]:
        if not context.training or not self._active:
            self._loss = None
            return {}
        value, self._loss = self._loss, None
        if value is None:
            raise RuntimeError("SAGE paired writes were not captured.")
        return {POLICY_NAME: value}

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        metadata = {"weight": self.weight, "split_factor": self.split_factor,
                    "epsilon": self.epsilon, "empty_text_embed": self.empty_value}
        if self.runtime is not None:
            metadata["provider_runtime"] = dict(self.runtime.checkpoint_metadata())
        return metadata

    def state_dict(self) -> Mapping[str, Any]:
        return {} if self.runtime is None else dict(self.runtime.state_dict())

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if self.runtime is None:
            super().load_state_dict(state)
        else:
            self.runtime.load_state_dict(state)


@register_training_policy(POLICY_NAME, validate_config=_validate_config)
def build_sage_cfg_alignment_policy(config: Any) -> SageCfgAlignmentPolicy | None:
    options = _options(config)
    if not options.get("enabled", False):
        return None
    errors = _validate_config(config)
    if errors:
        raise ValueError("SAGE: " + "; ".join(errors))
    return SageCfgAlignmentPolicy(weight=float(options["weight"]),
                                  split_factor=int(options.get("split_factor", 4)),
                                  epsilon=float(options.get("epsilon", 1e-12)),
                                  empty_value=float(config.strategy.params.get("empty_text_embed", 0.0)),
                                  runtime_config=config)
