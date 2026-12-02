"""Typed trainer boundary for optimizers that prepare gradient storage."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class GradientBuffer(Protocol):
    def prepare_backward(self) -> None: ...
    def finish_backward(self) -> None: ...
    def discard(self) -> None: ...
    def owns(self, parameter: Any) -> bool: ...
    def raw_norm(self, parameter: Any) -> Any | None: ...


@runtime_checkable
class GradientBufferOwner(Protocol):
    @property
    def gradient_buffer(self) -> GradientBuffer: ...


def optimizer_gradient_buffer(optimizer: Any) -> GradientBuffer | None:
    return optimizer.gradient_buffer if isinstance(optimizer, GradientBufferOwner) else None
