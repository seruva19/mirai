"""Selected-expert ALTO lifecycle for the materialized hybrid FP4 reference.

ALTO follows https://arxiv.org/abs/2610.32229; quantization uses the same
per-matrix tile reference as the hybrid expert projection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

from mirai.core.training.optim.optimizer import SELECTED_EXPERT_OPTIMIZER_TYPES
from mirai.core.training.optim.selected_expert_plan import SelectedExpertRegionOwner
from mirai.core.training.training_policy import TrainingPolicy, register_training_policy


_NAME = "alto_deoscillation"
_OPTIONS = frozenset({"enabled", "warmup_steps", "period", "threshold", "max_state_mib"})


def _options(config: Any) -> Mapping[str, Any]:
    return getattr(config.training, "policy_options", {}).get(_NAME, {})


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class AltoPolicySpec:
    format: str
    optimizer_type: str
    warmup_steps: int = 2000
    period: int = 200
    threshold: float = 4.0
    max_state_mib: int = 256

    def __post_init__(self) -> None:
        if self.format not in {"mxfp4", "nvfp4"}:
            raise ValueError("requires an mxfp4_hybrid or nvfp4_hybrid training recipe")
        if self.optimizer_type not in SELECTED_EXPERT_OPTIMIZER_TYPES:
            raise ValueError("requires a selected-expert optimizer")
        _integer(self.warmup_steps, "warmup_steps", 0)
        _integer(self.period, "period", 1)
        _integer(self.max_state_mib, "max_state_mib", 1)
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and > 0")


def _spec(config: Any) -> AltoPolicySpec:
    options = _options(config)
    mode = str(config.training.fp4_training_recipe).strip().lower()
    return AltoPolicySpec(
        format=mode.removesuffix("_hybrid") if mode.endswith("_hybrid") else "",
        optimizer_type=str(config.optimizer.type).strip().lower(),
        warmup_steps=_integer(options.get("warmup_steps", 2000), "warmup_steps", 0),
        period=_integer(options.get("period", 200), "period", 1),
        threshold=float(options.get("threshold", 4.0)),
        max_state_mib=_integer(options.get("max_state_mib", 256), "max_state_mib", 1),
    )


def _validate_config(config: Any) -> list[str]:
    options = _options(config)
    if not bool(options.get("enabled", False)):
        return []
    errors = []
    unknown = sorted(set(options) - _OPTIONS)
    if unknown:
        errors.append("unknown option(s): " + ", ".join(str(key) for key in unknown))
    try:
        _spec(config)
    except (ValueError, TypeError, OverflowError) as exc:
        errors.append(str(exc))
    if bool(config.optimizer.in_backward_expert_step):
        errors.append("requires deferred optimizer updates")
    if bool(config.training.optimizer_cpu_offload):
        errors.append("requires device-resident optimizer state")
    return errors


class AltoDeoscillationTrainingPolicy(TrainingPolicy):
    name = _NAME
    priority = 1000

    def __init__(self, spec: AltoPolicySpec) -> None:
        self.spec = spec
        self._controller: Any | None = None
        self._deferred_state: Mapping[str, Any] | None = None

    def bind_optimizer(self, optimizer: Any) -> None:
        if self._controller is not None:
            if optimizer is not self._controller.optimizer:
                raise ValueError("ALTO optimizer identity changed")
            return
        if not isinstance(optimizer, SelectedExpertRegionOwner):
            raise ValueError("ALTO requires an optimizer with selected expert regions")
        from mirai.core.training.objectives.fp4_training_recipe import (
            AltoDeoscillation,
            dequantize_weight_tiles,
        )

        controller = AltoDeoscillation(
            optimizer,
            lambda value: dequantize_weight_tiles(value, format=self.spec.format),
            warmup=self.spec.warmup_steps,
            period=self.spec.period,
            threshold=self.spec.threshold,
            selected_regions=optimizer.selected_expert_regions(),
        )
        limit = self.spec.max_state_mib * 1024**2
        if controller.state_bytes > limit:
            raise ValueError(
                f"ALTO selected-row state requires {controller.state_bytes} bytes; "
                f"max_state_mib permits {limit} bytes"
            )
        if self._deferred_state is not None:
            controller.load_state_dict(dict(self._deferred_state))
        self._controller = controller
        self._deferred_state = None

    def before_optimizer_step(self, optimizer: Any) -> None:
        self.bind_optimizer(optimizer)
        self._controller.before_step()

    def after_optimizer_step(self, optimizer: Any, *, applied: bool) -> None:
        if self._controller is None:
            if applied:
                raise RuntimeError("ALTO optimizer was not bound before the update")
            return
        if optimizer is not self._controller.optimizer:
            raise ValueError("ALTO optimizer identity changed")
        self._controller.after_step(applied=applied)

    def state_dict(self) -> Mapping[str, Any]:
        if self._controller is None:
            if self._deferred_state is None:
                raise RuntimeError("ALTO requires an optimizer binding before checkpointing")
            controller = self._deferred_state
        else:
            controller = self._controller.state_dict()
        return {"schema_version": 1, "policy": asdict(self.spec), "controller": controller}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != 1 or state.get("policy") != asdict(self.spec):
            raise ValueError("ALTO checkpoint policy mismatch")
        controller = state.get("controller")
        if not isinstance(controller, Mapping):
            raise ValueError("ALTO checkpoint requires selected expert state")
        if self._controller is None:
            self._deferred_state = controller
        else:
            self._controller.load_state_dict(dict(controller))

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return asdict(self.spec)


@register_training_policy(_NAME, validate_config=_validate_config)
def build_alto_deoscillation_training_policy(config: Any) -> AltoDeoscillationTrainingPolicy | None:
    if not bool(_options(config).get("enabled", False)):
        return None
    return AltoDeoscillationTrainingPolicy(_spec(config))
