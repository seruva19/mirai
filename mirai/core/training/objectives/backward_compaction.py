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
from typing import Iterator, Mapping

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


@dataclass(frozen=True)
class NativeExpertBank:
    """The three physical projection parameters and optimizer-selected rows."""

    weights: tuple[torch.nn.Parameter, torch.nn.Parameter, torch.nn.Parameter]
    selected_ids: tuple[int, ...]


def _validate_native_weight(weight: torch.Tensor) -> None:
    if (not isinstance(weight, torch.nn.Parameter) or not weight.is_leaf
            or not weight.requires_grad or weight.ndim != 3
            or weight.layout != torch.strided or not weight.is_contiguous()
            or weight.numel() == 0 or weight.device.type == "meta"):
        raise ValueError("LRMoE requires resident contiguous trainable expert parameters")
    if getattr(weight, "_backward_hooks", None) or getattr(weight, "_post_accumulate_grad_hooks", None):
        raise ValueError("LRMoE does not support expert parameter gradient hooks")


def _storage_key(weight: torch.Tensor) -> tuple[torch.device, int]:
    return weight.device, weight.untyped_storage().data_ptr()


class NativeExpertCompaction:
    """Bounded native loop reference; only selected expert dW is compacted."""

    requires_native_loop = True
    requires_stable_route_sort = True
    max_routed_rows = 1_048_576
    max_rows_per_expert = 131_072

    def __init__(self, bank: NativeExpertBank) -> None:
        self.bank = bank
        self._locations = tuple((w.device, w.dtype, _storage_key(w)) for w in bank.weights)

    def _validate_owner(self, owner) -> None:
        weights = tuple(getattr(owner, name, None) for name in ("w1", "w2", "w3"))
        if any(actual is not expected for actual, expected in zip(weights, self.bank.weights)):
            raise RuntimeError("LRMoE expert parameter ownership changed")
        for weight, location in zip(weights, self._locations):
            _validate_native_weight(weight)
            if (weight.device, weight.dtype, _storage_key(weight)) != location:
                raise RuntimeError("LRMoE expert parameter residency or dtype changed")

    def run_for_loop(self, owner, tokens, counts, *, route_token_indices=None):
        del route_token_indices
        self._validate_owner(owner)
        if (tokens.ndim != 2 or counts.ndim != 1 or counts.device != tokens.device
                or tokens.device != self.bank.weights[0].device
                or counts.numel() != int(owner.num_experts)
                or counts.dtype not in (torch.int32, torch.int64)):
            raise ValueError("LRMoE native loop requires valid routed expert counts")
        count_list = counts.detach().cpu().tolist()
        if (any(count < 0 or count > self.max_rows_per_expert for count in count_list)
                or sum(count_list) != tokens.shape[0]
                or tokens.shape[0] > self.max_routed_rows):
            raise ValueError("LRMoE native routed row limit or counts exceeded")
        policy = current_backward_compaction()
        training = owner.training and torch.is_grad_enabled()
        if training:
            if policy is None or policy.mode != "lrmoe":
                raise RuntimeError("LRMoE native experts require the training-step context")
            policy.projections += 1
        fraction = policy.effective_fraction if training else 1.0
        selected = frozenset(self.bank.selected_ids)

        def linear(x, weight, expert):
            row = weight[expert]
            if expert not in selected or fraction == 1:
                return x @ row.transpose(-2, -1)
            output = x @ row.detach().transpose(-2, -1)
            return _ParameterGradient.apply(output, x, row, fraction)

        outputs = []
        for expert, rows in enumerate(torch.split(tokens, count_list, dim=0)):
            if rows.numel() == 0:
                continue
            hidden = F.silu(linear(rows, owner.w1, expert))
            hidden = hidden * linear(rows, owner.w3, expert)
            outputs.append(linear(hidden, owner.w2, expert))
        return torch.cat(outputs, dim=0) if outputs else tokens.new_zeros(tokens.shape)


def bind_native_expert_compaction(
    optimizer, banks: Mapping[str, NativeExpertBank],
) -> dict[str, NativeExpertCompaction]:
    """Bind every optimizer expert region to one native bank without aliases."""
    from mirai.core.training.optim.gradient_buffer import optimizer_gradient_buffer
    from mirai.core.training.optim.selected_expert_plan import SelectedExpertRegionOwner

    if not isinstance(optimizer, SelectedExpertRegionOwner):
        raise ValueError("LRMoE native experts require a selected-expert optimizer")
    if optimizer_gradient_buffer(optimizer) is not None:
        raise ValueError("LRMoE native experts do not support prepared gradient buffers")
    regions = optimizer.selected_expert_regions()
    region_map = {id(region.parameter): region for region in regions}
    if not banks or not regions or len(region_map) != len(regions):
        raise ValueError("LRMoE native expert optimizer regions must be unique and nonempty")
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise ValueError("LRMoE optimizer parameters must be unique")
    by_storage = {}
    for parameter in parameters:
        if parameter.numel() and parameter.device.type != "meta":
            key = _storage_key(parameter)
            by_storage.setdefault(key, []).append(parameter)
    seen = set()
    executors = {}
    for name, bank in banks.items():
        ids = bank.selected_ids
        if (not name or not ids or tuple(sorted(set(ids))) != ids
                or len(bank.weights) != 3):
            raise ValueError("LRMoE native bank has an invalid expert selection")
        for weight in bank.weights:
            _validate_native_weight(weight)
            region = region_map.get(id(weight))
            if (region is None or region.parameter is not weight
                    or tuple(region.expert_ids) != ids or ids[0] < 0
                    or ids[-1] >= weight.shape[0] or id(weight) in seen
                    or len(by_storage.get(_storage_key(weight), ())) != 1):
                raise ValueError("LRMoE native bank disagrees with optimizer ownership or aliases")
            seen.add(id(weight))
        if len({(weight.device, weight.dtype) for weight in bank.weights}) != 1:
            raise ValueError("LRMoE native bank parameters must share device and dtype")
        w1, w2, w3 = bank.weights
        if w1.shape != w3.shape or tuple(w2.shape) != (w1.shape[0], w1.shape[2], w1.shape[1]):
            raise ValueError("LRMoE native expert projection dimensions do not match")
        executors[name] = NativeExpertCompaction(bank)
    if seen != set(region_map):
        raise ValueError("LRMoE native banks must cover every optimizer expert region")
    return executors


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


__all__ = ["BackwardCompaction", "NativeExpertBank", "NativeExpertCompaction",
           "active_backward_compaction", "bind_native_expert_compaction", "compacted_linear",
           "current_backward_compaction", "grouped_weight_gradient", "select_velocity_tokens"]
