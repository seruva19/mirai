"""Event-bus and callback dispatch helpers for training loops."""

from __future__ import annotations

import logging

from mirai.core.training.observability.callbacks import CheckpointSaver
from mirai.core.training.observability.events import TrainingEvent, TrainingEventBus


def dispatch_step_callbacks(
    callbacks: list[object],
    *,
    step: int,
    metrics: dict[str, object],
    preview: bool = False,
) -> None:
    for cb in callbacks:
        if isinstance(cb, CheckpointSaver):
            if not preview:
                cb.on_step(step=step, metrics=metrics)
            continue
        on_step = getattr(cb, "on_step", None)
        if callable(on_step):
            try:
                on_step(step=step, metrics=metrics)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Callback %s.on_step failed at step %d: %s",
                    type(cb).__name__,
                    step,
                    exc,
                )


def flush_checkpoints(callbacks: list[object]) -> None:
    for cb in callbacks:
        if isinstance(cb, CheckpointSaver):
            cb.flush()


def close_step_callbacks(callbacks: list[object]) -> None:
    first_error = None
    for cb in callbacks:
        close = getattr(cb, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                if isinstance(cb, CheckpointSaver):
                    if first_error is None:
                        first_error = exc
                    continue
                logging.getLogger(__name__).exception("Callback %s.close failed", type(cb).__name__)
    if first_error is not None:
        raise first_error


def dispatch_event_callbacks(callbacks: list[object], *, event: TrainingEvent) -> None:
    for cb in callbacks:
        on_event = getattr(cb, "on_event", None)
        if callable(on_event):
            try:
                on_event(event=event)
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Callback %s.on_event failed: %s",
                    type(cb).__name__,
                    exc,
                )


def emit_event(
    event_bus: TrainingEventBus,
    callbacks: list[object],
    *,
    event_type: str,
    step: int | None = None,
    payload: dict[str, object] | None = None,
) -> TrainingEvent:
    event = event_bus.emit(
        event_type=event_type,
        step=step,
        payload=(payload or {}),
    )
    dispatch_event_callbacks(callbacks, event=event)
    return event
