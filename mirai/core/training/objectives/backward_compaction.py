"""Experimental backward selection for expert projections and velocity losses.

Inspired by LRMoE (https://arxiv.org/abs/2610.37720) and Token Hypothesis
(https://arxiv.org/abs/2611.40111). This single-device reference neither
implements expert placement nor claims the papers' performance results.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Iterator

import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout


@dataclass
class BackwardCompaction:
    mode: str
    fraction: float
    warmup_steps: int = 0
    step: int = 0
    projections: int = 0

    def __post_init__(self) -> None:
        if self.mode not in {"off", "lrmoe", "token_hypothesis"}:
            raise ValueError("unsupported backward compaction mode")
        if not math.isfinite(self.fraction) or not 0 <= self.fraction <= 1:
            raise ValueError("backward compaction fraction must be in [0, 1]")
        if self.warmup_steps < 0 or self.step < 0:
            raise ValueError("backward compaction steps must be non-negative")

    @property
    def effective_fraction(self) -> float:
        return 1.0 if self.step < self.warmup_steps else self.fraction


_ACTIVE: ContextVar[BackwardCompaction | None] = ContextVar(
    "mirai_backward_compaction", default=None
)


@contextmanager
def active_backward_compaction(policy: BackwardCompaction) -> Iterator[None]:
    token = _ACTIVE.set(policy)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_backward_compaction() -> BackwardCompaction | None:
    return _ACTIVE.get()


def grouped_weight_gradient(
    activation: torch.Tensor,
    grad_output: torch.Tensor,
    layout: RoutedGroupLayout,
    fraction: float,
) -> torch.Tensor:
    """Sum retained outer products in each group, in ``[group, out, in]``.

    The score is the Frobenius norm of the actual per-row outer product.
    Equal scores prefer the lower canonical assignment slot. Dropped products
    are not rescaled. Selection is independent for each projection/factor.
    """
    layout.validate(device=activation.device)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    rows = layout.token_count * layout.top_k
    if (activation.ndim != 2 or grad_output.ndim != 2
            or activation.shape[0] != rows or grad_output.shape[0] != rows):
        raise ValueError("grouped activation and grad_output must have routed rows")
    if activation.device != grad_output.device:
        raise ValueError("projection operands must be on one device")
    result = activation.new_zeros((layout.group_count, grad_output.shape[1], activation.shape[1]))
    if not rows or fraction == 0:
        return result
    scores = (activation.detach().float().norm(dim=1)
              * grad_output.detach().float().norm(dim=1))
    start = 0
    for group, value in enumerate(layout.boundaries.detach().cpu().tolist()):
        stop = int(value)
        count = stop - start
        keep = min(count, math.ceil(count * fraction))
        if keep:
            ids = layout.assignment_rows[start:stop].to(torch.int64)
            canonical = torch.argsort(ids, stable=True)
            ranking = torch.argsort(scores[start:stop][canonical], descending=True, stable=True)
            chosen = canonical[ranking[:keep]] + start
            x = activation.index_select(0, chosen)
            dy = grad_output.index_select(0, chosen)
            result[group] = dy.transpose(0, 1) @ x
        start = stop
    return result


class _ParameterGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, activation, weight, fraction):
        # Autocast chooses the operation dtype in forward; backward can run
        # outside its context and must use the same effective activation.
        ctx.save_for_backward(activation.to(dtype=output.dtype))
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.fraction = fraction
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (activation,) = ctx.saved_tensors
        dtype = torch.float64 if activation.dtype == torch.float64 else torch.float32
        x = activation.reshape(-1, activation.shape[-1]).to(dtype=dtype)
        dy = grad_output.reshape(-1, grad_output.shape[-1]).to(dtype=dtype)
        rows = x.shape[0]
        layout = RoutedGroupLayout(
            torch.tensor([rows], device=x.device, dtype=torch.int64),
            torch.arange(rows, device=x.device, dtype=torch.int64), rows, 1, 1,
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            grad_weight = grouped_weight_gradient(x, dy, layout, ctx.fraction)[0]
        return grad_output, None, grad_weight.reshape(ctx.weight_shape).to(ctx.weight_dtype), None


def compacted_linear(activation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Linear projection with full dX and independently selected parameter dW."""
    policy = current_backward_compaction()
    if policy is None or policy.mode != "lrmoe" or not torch.is_grad_enabled():
        return F.linear(activation, weight)
    policy.projections += 1
    fraction = policy.effective_fraction
    if fraction == 1 or not weight.requires_grad:
        return F.linear(activation, weight)
    output = F.linear(activation, weight.detach())
    return _ParameterGradient.apply(output, activation, weight, fraction)


class _TokenGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, mask):
        ctx.save_for_backward(mask)
        return prediction

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        return torch.where(mask, grad_output, torch.zeros_like(grad_output)), None


def select_velocity_tokens(prediction: torch.Tensor, fraction: float) -> torch.Tensor:
    """Preserve the forward tensor while retaining evenly spaced loss positions."""
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    if prediction.ndim < 3:
        raise ValueError("token selection requires prediction [batch, channels, ...positions]")
    if fraction == 1:
        return prediction
    positions = math.prod(prediction.shape[2:])
    keep = min(positions, math.ceil(positions * fraction))
    mask = torch.zeros((positions,), device=prediction.device, dtype=torch.bool)
    if keep:
        indices = torch.arange(keep, device=prediction.device) * positions // keep
        mask[indices] = True
    mask = mask.reshape((1, 1, *prediction.shape[2:]))
    return _TokenGradient.apply(prediction, mask)


__all__ = ["BackwardCompaction", "active_backward_compaction", "compacted_linear",
           "current_backward_compaction", "grouped_weight_gradient", "select_velocity_tokens"]
