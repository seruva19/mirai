"""Single-device per-expert replay for a stable routed assignment layout.

The provider supplies the expert operation and its frozen packed generation.
Only compact inputs, routing metadata, and the packed generation survive the
forward. RelayMoE's replay principle: https://arxiv.org/abs/2610.07333.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

import torch
from torch.autograd.function import once_differentiable

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout


class RelayExpertExecutor(Protocol):
    """Provider-owned projection, activation, and immutable replay state."""

    def run(self, expert: int, rows: torch.Tensor, factors: dict[int, torch.Tensor]) -> torch.Tensor: ...

    def validate(self) -> None: ...


def snapshot_packed_buffers(
    module: torch.nn.Module, *, attributes: tuple[str, ...], buffer_prefixes: tuple[str, ...],
    submodules: tuple[str, ...] = (),
) -> tuple[torch.nn.Module, tuple[torch.Tensor, ...]]:
    """Retain this packed generation even if the original module is moved.

    The copied buffer mapping shares the original packed tensors. Saving those
    tensors through autograd detects in-place mutation; no dense weight is kept.
    """
    snapshot = type(module).__new__(type(module))
    torch.nn.Module.__init__(snapshot)
    for name in attributes:
        if hasattr(module, name):
            setattr(snapshot, name, deepcopy(getattr(module, name)))
    for name in submodules:
        setattr(snapshot, name, getattr(module, name))
    snapshot._buffers = {
        name: value for name, value in module._buffers.items()
        if name.startswith(buffer_prefixes)
    }
    tensors = tuple(value for value in snapshot._buffers.values() if value is not None)
    if not tensors:
        raise ValueError("Relay requires resident packed expert buffers.")
    return snapshot, tensors


@dataclass(frozen=True)
class RelayAdapterState:
    """Guard the supported deterministic expert-LoRA state during replay."""

    adapters: tuple[torch.nn.Module, ...]
    parameters: tuple[torch.Tensor, ...]
    frozen_parameters: tuple[torch.Tensor, ...]
    buffers: tuple[torch.Tensor, ...]
    signatures: tuple[tuple[object, ...], ...]

    @staticmethod
    def _signature(adapter: torch.nn.Module) -> tuple[object, ...]:
        return (
            adapter.training,
            adapter._lora_scale,
            adapter._rank_schedule_scale,
            adapter._expert_selection_active,
            adapter._alpha(),
        )

    @classmethod
    def capture(cls, adapters, *, allowed_types=None) -> "RelayAdapterState":
        from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA

        allowed_types = (ActiveExpertLoRA,) if allowed_types is None else allowed_types
        values = tuple(adapters)
        for adapter in values:
            if type(adapter) not in allowed_types or getattr(adapter, "_expert_rows", None) is not None:
                raise ValueError("Relay supports only non-compact ActiveExpertLoRA adapters.")
            if (
                adapter._rank_dropout or adapter._lora_parameter_dropout
                or adapter._timestep_mask_uniform is not None
                or adapter._tc_gate_hypernet is not None
                or adapter._activation_calibration_observer is not None
                or adapter._lora_fa_enabled or adapter.has_condenser()
            ):
                raise ValueError("Relay requires deterministic expert LoRA without auxiliary gates or observers.")
        parameters = tuple(p for adapter in values for p in adapter.parameters() if p.requires_grad)
        frozen_parameters = tuple(p for adapter in values for p in adapter.parameters() if not p.requires_grad)
        if len({id(p) for p in parameters + frozen_parameters}) != len(parameters + frozen_parameters):
            raise ValueError("Relay does not support shared expert LoRA factors.")
        buffers = tuple(b for adapter in values for b in adapter.buffers())
        return cls(values, parameters, frozen_parameters, buffers, tuple(cls._signature(a) for a in values))

    def validate(self) -> None:
        if self.signatures != tuple(self._signature(a) for a in self.adapters):
            raise RuntimeError("Expert LoRA state changed between relay forward and backward.")
        parameters = tuple(p for a in self.adapters for p in a.parameters() if p.requires_grad)
        frozen_parameters = tuple(p for a in self.adapters for p in a.parameters() if not p.requires_grad)
        buffers = tuple(b for a in self.adapters for b in a.buffers())
        if (tuple(map(id, parameters)) != tuple(map(id, self.parameters))
                or tuple(map(id, frozen_parameters)) != tuple(map(id, self.frozen_parameters))
                or tuple(map(id, buffers)) != tuple(map(id, self.buffers))):
            raise RuntimeError("Expert LoRA tensors changed between relay forward and backward.")


def relay_lora(adapter, expert: int, rows: torch.Tensor, factors: dict[int, torch.Tensor]) -> torch.Tensor:
    """Evaluate deterministic ActiveExpertLoRA with optional row-local factors."""
    import torch.nn.functional as F

    from mirai.core.models.adapters.lora_allocation import lora_scale

    a = factors[id(adapter.lora_a)] if id(adapter.lora_a) in factors else adapter.lora_a[expert]
    b = factors[id(adapter.lora_b)] if id(adapter.lora_b) in factors else adapter.lora_b[expert]
    a = a.to(device=rows.device, dtype=rows.dtype)
    b = b.to(device=rows.device, dtype=rows.dtype)
    scale = lora_scale(adapter._alpha(), adapter.rank, use_rslora=adapter.use_rslora)
    output = F.linear(F.linear(rows, a), b) * (scale * adapter._lora_scale * adapter._rank_schedule_scale)
    if adapter._expert_selection_active:
        output = output * adapter.active_expert_mask[expert].to(device=output.device, dtype=output.dtype)
    return output


def relay_per_expert(
    tokens: torch.Tensor,
    scores: torch.Tensor,
    layout: RoutedGroupLayout,
    assignment_tokens: torch.Tensor,
    executor: RelayExpertExecutor,
    *,
    trainable: tuple[torch.Tensor, ...] = (),
    frozen_state: tuple[torch.Tensor, ...] = (),
    accumulate_float32: bool = False,
    multiply_in_expert_dtype: bool = False,
    _check_layout_values: bool = True,
) -> torch.Tensor:
    """Replay each active expert independently, retaining canonical slot IDs."""
    layout.validate(device=tokens.device, check_values=_check_layout_values)
    if tokens.ndim != 2 or tokens.shape[0] != layout.token_count:
        raise ValueError("Relay tokens must be [token_count, hidden].")
    if scores.numel() != layout.token_count * layout.top_k or scores.device != tokens.device:
        raise ValueError("Relay scores must contain one value per assignment on the input device.")
    if assignment_tokens.ndim != 1 or assignment_tokens.numel() != scores.numel():
        raise ValueError("Relay assignment_tokens must map every canonical assignment to a token row.")
    if assignment_tokens.dtype not in (torch.int32, torch.int64) or assignment_tokens.device != tokens.device:
        raise ValueError("Relay assignment_tokens must be integer indices on the input device.")
    if assignment_tokens.numel() and (int(assignment_tokens.min()) < 0 or int(assignment_tokens.max()) >= layout.token_count):
        raise ValueError("Relay assignment token is out of range.")
    if torch.are_deterministic_algorithms_enabled() and tokens.is_cuda:
        raise ValueError("Relay CUDA reduction does not support deterministic algorithms.")
    if tokens.device.type not in {"cpu", "cuda"}:
        raise ValueError("Relay supports CPU reference and CUDA execution only.")
    if any(p.ndim < 1 or p.shape[0] != layout.group_count for p in trainable):
        raise ValueError("Relay trainable factors must have one row per expert group.")
    return _RelayFunction.apply(
        tokens, scores, layout.assignment_rows, layout.boundaries, assignment_tokens,
        executor, bool(accumulate_float32), bool(multiply_in_expert_dtype), len(trainable),
        *trainable, *frozen_state,
    )


class _RelayFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, scores, order, boundaries, assignment_tokens, executor, accumulate_float32, multiply_in_expert_dtype, trainable_count, *state):
        ctx.save_for_backward(tokens, scores, order, boundaries, assignment_tokens, *state)
        ctx.executor = executor
        ctx.accumulate_float32 = accumulate_float32
        ctx.multiply_in_expert_dtype = multiply_in_expert_dtype
        ctx.autocast_enabled = torch.is_autocast_enabled(tokens.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(tokens.device.type)
        ctx.device_type = tokens.device.type
        ctx.trainable_count = trainable_count
        ctx.bounds = (0, *[int(v) for v in boundaries.detach().cpu().tolist()])
        result = torch.zeros_like(tokens, dtype=torch.float32 if accumulate_float32 else tokens.dtype)
        flat_scores = scores.reshape(-1)
        for expert, (start, stop) in enumerate(zip(ctx.bounds[:-1], ctx.bounds[1:])):
            if start == stop:
                continue
            slots = order[start:stop].long()
            token_ids = assignment_tokens.index_select(0, slots).long()
            rows = tokens.index_select(0, token_ids)
            output = executor.run(expert, rows, {})
            product_dtype = output.dtype if multiply_in_expert_dtype else result.dtype
            weighted = output.to(product_dtype) * flat_scores.index_select(0, slots).to(product_dtype).unsqueeze(-1)
            result.index_add_(0, token_ids, weighted.to(result.dtype))
        return result.to(tokens.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        tokens, scores, order, _boundaries, assignment_tokens, *state = ctx.saved_tensors
        ctx.executor.validate()
        trainable = tuple(state[:ctx.trainable_count])
        grad_tokens = (
            torch.zeros(tokens.shape, device=tokens.device, dtype=torch.float32)
            if ctx.needs_input_grad[0] else None
        )
        grad_scores = scores.new_zeros(scores.numel()) if ctx.needs_input_grad[1] else None
        grad_params = [None] * len(trainable)
        for expert, (start, stop) in enumerate(zip(ctx.bounds[:-1], ctx.bounds[1:])):
            if start == stop:
                continue
            slots = order[start:stop].long()
            token_ids = assignment_tokens.index_select(0, slots).long()
            with torch.enable_grad():
                rows = tokens.index_select(0, token_ids).detach().requires_grad_(True)
                local_scores = scores.reshape(-1).index_select(0, slots).detach().requires_grad_(True)
                local_params = tuple(p[expert].detach().requires_grad_(True) for p in trainable)
                factors = {id(p): local for p, local in zip(trainable, local_params)}
                with torch.autocast(
                    device_type=ctx.device_type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype,
                ):
                    output = ctx.executor.run(expert, rows, factors)
                    dtype = torch.float32 if ctx.accumulate_float32 else tokens.dtype
                    product_dtype = output.dtype if ctx.multiply_in_expert_dtype else dtype
                    weighted = (output.to(product_dtype) * local_scores.to(product_dtype).unsqueeze(-1)).to(dtype)
                grads = torch.autograd.grad(
                    weighted, (rows, local_scores, *local_params),
                    grad_output.index_select(0, token_ids).to(dtype), allow_unused=True,
                )
            if grad_tokens is not None:
                grad_tokens.index_add_(0, token_ids, grads[0].to(grad_tokens.dtype))
            if grad_scores is not None:
                grad_scores.index_copy_(0, slots, grads[1])
            for index, value in enumerate(grads[2:]):
                if value is not None:
                    if grad_params[index] is None:
                        grad_params[index] = torch.zeros_like(trainable[index])
                    grad_params[index][expert].add_(value)
        return (None if grad_tokens is None else grad_tokens.to(tokens.dtype),
                None if grad_scores is None else grad_scores.reshape_as(scores), None, None, None,
                None, None, None, None, *grad_params, *(None for _ in state[ctx.trainable_count:]))


__all__ = ["RelayAdapterState", "RelayExpertExecutor", "relay_lora", "relay_per_expert", "snapshot_packed_buffers"]
