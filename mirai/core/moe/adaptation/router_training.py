"""Router-adapter trainability policy independent of model-family layout."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging
from typing import Any, Iterable


@dataclass(frozen=True)
class RouterAdapterBinding:
    weight: Any
    adapter: Any

    def freeze(self) -> None:
        self.weight.requires_grad_(False)
        for parameter in self.adapter.parameters():
            parameter.requires_grad_(False)


@dataclass(frozen=True)
class RouterTrainingResult:
    adapted_count: int
    frozen_count: int
    override: bool | None


@dataclass(frozen=True)
class RouterTrainingPolicy:
    override: bool | None

    def apply(
        self,
        bindings: Iterable[RouterAdapterBinding],
        *,
        target_preset: str,
        logger: logging.Logger | None = None,
    ) -> RouterTrainingResult:
        resolved = tuple(bindings)
        adapted_count = len(resolved)
        frozen_count = 0
        if self.override is False:
            for binding in resolved:
                binding.freeze()
            frozen_count = adapted_count
            if logger is not None and frozen_count:
                logger.info(
                    "adapter.train_router=false: froze %d router adapter(s).",
                    frozen_count,
                )
        elif self.override is True and not adapted_count:
            if logger is not None:
                logger.warning(
                    "adapter.train_router=true but target_preset '%s' does not "
                    "adapt the router; no router parameters are trainable.",
                    target_preset,
                )
        elif self.override is None and adapted_count and logger is not None:
            logger.warning(
                "target_preset '%s' adapts the MoE router; set "
                "adapter.train_router=false to freeze it explicitly.",
                target_preset,
            )
        return RouterTrainingResult(
            adapted_count=adapted_count,
            frozen_count=frozen_count,
            override=self.override,
        )


_LIVE_LOGITS = ContextVar("router_training_logits", default=None)


def record_router_logits(logits):
    buffer = _LIVE_LOGITS.get()
    if buffer is not None and logits.requires_grad:
        buffer.append(logits)


@contextmanager
def collect_router_logits():
    logits = []
    token = _LIVE_LOGITS.set(logits)
    try:
        yield logits
    finally:
        _LIVE_LOGITS.reset(token)


def add_drift_loss(result, control, logits, accumulation, *, width=1):
    from dataclasses import replace

    if not logits:
        raise ValueError("Router drift control requires live trainable router logits.")
    penalties, metrics = [], {}
    for i, tensor in enumerate(logits):
        for microbatch in tensor.reshape(width, -1, tensor.shape[-1]):
            loss, stats = control.observe(microbatch, step=control.step, layer=str(i))
            penalties.append(loss)
            for key, value in stats.items():
                metrics[key] = metrics.get(key, 0.) + value / (width * len(logits))
    control.metrics = metrics
    penalty = sum(penalties) / len(penalties)
    return replace(result, loss=result.loss + penalty / accumulation,
                   loss_pre_accum=result.loss_pre_accum + penalty,
                   auxiliary_losses={**(result.auxiliary_losses or {}), "router_drift": penalty})
