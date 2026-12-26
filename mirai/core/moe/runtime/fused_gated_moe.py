"""Reference and capability contract for routed gated expert MLPs.

Fused expert projections are motivated by https://arxiv.org/abs/2609.04244.
PDL requires same-stream launch and a device-side dependency wait before the
secondary reads producer data; see NVIDIA's programming guide:
https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout
from mirai.core.moe.runtime.specs import ExpertMLPExecutionSpec


def gated_activation(
    gate: torch.Tensor, up: torch.Tensor, activation: str, *, output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply the model's gated activation, including MAGI-2's FP32 SwiGLU7."""
    if gate.shape != up.shape:
        raise ValueError("gate and up shapes must match")
    if activation == "swiglu7":
        raw_g = gate.float()
        raw_u = up.float()
        # Preserve inclusive boundary derivatives at +-7.0 across PyTorch versions.
        g = torch.where(raw_g > 7.0, 7.0, raw_g)
        u = torch.where(raw_u > 7.0, 7.0, torch.where(raw_u < -7.0, -7.0, raw_u))
        value = (g * torch.sigmoid(1.702 * g)) * (u + 1.0)
    elif activation == "silu":
        value = F.silu(gate) * up
    elif activation == "gelu":
        value = F.gelu(gate) * up
    else:
        raise ValueError(f"unsupported gated activation {activation!r}")
    return value.to(output_dtype if output_dtype is not None else gate.dtype)


@dataclass(frozen=True)
class GatedLoRA:
    """Deterministic fixed-scale LoRA with group-major A and B factors.

    Dropout, rank schedules, gates, and expert masks belong to the provider's
    adapter execution and cannot be represented by this reference contract.
    """

    a: torch.Tensor
    b: torch.Tensor
    scale: float = 1.0


class FrozenGatedSource(Protocol):
    """Immutable compressed generation capable of materializing one projection.

    The source owns only its persistent packed representation, never transient
    dequantized BF16 matrices. ``packed_tensors`` enumerates that representation
    for autograd's version checks.
    """

    def projection_shape(self, name: str) -> tuple[int, int, int]: ...

    def packed_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def validate(self) -> None: ...

    def materialize(self, name: str, group: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor: ...


@dataclass(frozen=True)
class DenseGatedSource:
    """Frozen dense projections for reference calculations only."""

    names: tuple[str, str, str]
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor]

    def projection_shape(self, name: str) -> tuple[int, int, int]:
        return tuple(self.weights[self.names.index(name)].shape)  # type: ignore[return-value]

    def materialize(self, name: str, group: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return self.weights[self.names.index(name)][group].to(device=device, dtype=dtype)


def _validate(
    tokens: torch.Tensor,
    scores: torch.Tensor,
    layout: RoutedGroupLayout,
    mask: torch.Tensor,
    spec: ExpertMLPExecutionSpec,
    source: FrozenGatedSource | DenseGatedSource,
    loras: tuple[GatedLoRA | None, GatedLoRA | None, GatedLoRA | None],
    widths: tuple[int, ...] | None,
    *, check_values: bool = True,
) -> tuple[tuple[str, str, str], tuple[int, ...], int]:
    layout.validate(device=tokens.device, check_values=check_values)
    if not spec.uses_gated_product or spec.activation not in {"silu", "gelu", "swiglu7"}:
        raise ValueError("gated MLP requires gated_product with silu, gelu, or swiglu7")
    if tokens.ndim != 2 or not tokens.is_floating_point() or tokens.shape[0] != layout.token_count:
        raise ValueError("tokens must be a floating point [token_count, hidden] matrix")
    shape = (layout.token_count, layout.top_k)
    if scores.shape != shape or scores.device != tokens.device or not scores.is_floating_point():
        raise ValueError("scores must be floating point [token_count, top_k] on the input device")
    if mask.shape != shape or mask.device != tokens.device or mask.dtype != torch.bool:
        raise ValueError("mask must be bool [token_count, top_k] on the input device")
    names = tuple(spec.tensor_for_role(role) for role in ("gate", "up", "down"))
    shapes = tuple(source.projection_shape(name) for name in names)
    if any(len(s) != 3 or s[0] != layout.group_count for s in shapes):
        raise ValueError("projection shapes must be [groups, output, input]")
    gate, up, down = shapes
    if gate != up or gate[2] != tokens.shape[1] or down[2] != gate[1]:
        raise ValueError("gate/up/down projection dimensions do not match")
    if any(int(v) <= 0 for s in shapes for v in s[1:]):
        raise ValueError("projection dimensions must be positive")
    if isinstance(source, DenseGatedSource):
        if any(t.requires_grad or not t.is_floating_point() for t in source.weights):
            raise ValueError("dense reference bases must be frozen floating point weights")
    for lora, projection in zip(loras, shapes):
        if lora is None:
            continue
        a, b = lora.a, lora.b
        if (a.ndim != 3 or b.ndim != 3 or a.shape[0] != layout.group_count
                or b.shape[0] != layout.group_count or a.shape[2] != projection[2]
                or b.shape[1] != projection[1] or b.shape[2] != a.shape[1]
                or a.shape[1] <= 0 or not a.is_floating_point() or not b.is_floating_point()):
            raise ValueError("LoRA factors do not match their projection")
    actual_widths = (gate[1],) * layout.group_count if widths is None else tuple(widths)
    if len(actual_widths) != layout.group_count or any(
        isinstance(w, bool) or not isinstance(w, int) or w <= 0 or w > gate[1]
        for w in actual_widths
    ):
        raise ValueError("intermediate widths must have one positive in-range value per group")
    return names, actual_widths, down[1]  # type: ignore[return-value]


def _evaluate_group(rows, group, width, names, spec, source, loras, native_activation_backward):
    def project(index, value):
        weight = source.materialize(names[index], group, dtype=value.dtype, device=value.device)
        if weight.requires_grad or tuple(weight.shape) != source.projection_shape(names[index])[1:]:
            raise ValueError("materialized base must be frozen and match its declared shape")
        weight = weight[:width] if index < 2 else weight[:, :width]
        result = F.linear(value, weight)
        lora = loras[index]
        if lora is not None:
            a = lora.a.to(device=value.device, dtype=value.dtype)
            b = lora.b.to(device=value.device, dtype=value.dtype)
            a, b = (a, b[:width]) if index < 2 else (a[:, :width], b)
            result = result + F.linear(F.linear(value, a), b) * lora.scale
        return result

    gate, up = project(0, rows), project(1, rows)
    if native_activation_backward:
        from mirai.core.moe.runtime.triton_gated_moe import gated_activation_with_triton_backward

        hidden = gated_activation_with_triton_backward(
            gate, up, spec.activation, output_dtype=rows.dtype,
        )
    else:
        hidden = gated_activation(gate, up, spec.activation, output_dtype=rows.dtype)
    return project(2, hidden)


def _segments(boundaries):
    start = 0
    for group, stop in enumerate(boundaries.detach().cpu().tolist()):
        if stop > start:
            yield group, start, stop
        start = stop


def _evaluate(tokens, scores, layout, mask, spec, source, loras, metadata, *,
              native_activation_backward=False, active_segments=None):
    names, widths, output_width = metadata
    accumulation_dtype = torch.float64 if tokens.dtype == torch.float64 else torch.float32
    output = torch.zeros((layout.token_count, output_width), device=tokens.device, dtype=accumulation_dtype)
    # Empty slices provide zero derivatives without reading masked or NaN values.
    anchor = tokens.reshape(-1)[:0].sum().float() + scores.reshape(-1)[:0].sum().float()
    for lora in loras:
        if lora is not None:
            anchor = anchor + lora.a.reshape(-1)[:0].sum().to(anchor) + lora.b.reshape(-1)[:0].sum().to(anchor)
    output = output + anchor
    flat_mask, flat_scores = mask.reshape(-1), scores.reshape(-1)
    for group, start, stop in _segments(layout.boundaries):
        slots = layout.assignment_rows[start:stop].long()
        slots = slots[flat_mask.index_select(0, slots)]
        if not slots.numel():
            continue
        if active_segments is not None:
            active_segments.append((group, start, stop))
        token_ids = torch.div(slots, layout.top_k, rounding_mode="floor")
        rows = tokens.index_select(0, token_ids)
        width = widths[group]

        local = tuple(None if lora is None else GatedLoRA(lora.a[group], lora.b[group], lora.scale)
                      for lora in loras)
        value = _evaluate_group(rows, group, width, names, spec, source, local, native_activation_backward)
        weighted = value.to(accumulation_dtype) * flat_scores.index_select(0, slots).to(accumulation_dtype).unsqueeze(1)
        output = output.index_add(0, token_ids, weighted)
    return output.to(tokens.dtype)


def gated_moe_reference(
    tokens: torch.Tensor, scores: torch.Tensor, layout: RoutedGroupLayout, spec: ExpertMLPExecutionSpec,
    source: DenseGatedSource, *, mask: torch.Tensor | None = None,
    loras: tuple[GatedLoRA | None, GatedLoRA | None, GatedLoRA | None] = (None, None, None),
    widths: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Dense differentiable reference for tokens, scores, and adapter factors."""
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    metadata = _validate(tokens, scores, layout, mask, spec, source, loras, widths)
    return _evaluate(tokens, scores, layout, mask, spec, source, loras, metadata)


def gated_moe_recompute(
    tokens: torch.Tensor, scores: torch.Tensor, layout: RoutedGroupLayout, spec: ExpertMLPExecutionSpec,
    source: FrozenGatedSource, *, mask: torch.Tensor | None = None,
    loras: tuple[GatedLoRA | None, GatedLoRA | None, GatedLoRA | None] = (None, None, None),
    widths: tuple[int, ...] | None = None,
    _native_activation_backward: bool = False,
    _check_layout_values: bool = True,
) -> torch.Tensor:
    """Recompute the expert MLP in backward from a frozen packed generation."""
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    source.validate()
    metadata = _validate(tokens, scores, layout, mask, spec, source, loras, widths,
                         check_values=_check_layout_values)
    packed = tuple(source.packed_tensors())
    if not packed or any(t.requires_grad or (t.dtype == torch.bfloat16 and t.ndim >= 2) for t in packed):
        raise ValueError("recompute requires frozen packed tensors without dense BF16 bases")
    factors = tuple(t for lora in loras for t in ((None, None) if lora is None else (lora.a, lora.b)))
    scales = tuple(None if lora is None else float(lora.scale) for lora in loras)
    return _GatedRecompute.apply(tokens, scores, layout.boundaries, layout.assignment_rows, mask,
                                 bool(_native_activation_backward), *factors,
                                 layout, spec, source, metadata, scales, *packed)


class _GatedRecompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, scores, boundaries, order, mask, native_activation_backward, *args):
        factors, layout, spec, source, metadata, scales, packed = args[:6], *args[6:11], args[11:]
        ctx.save_for_backward(tokens, scores, boundaries, order, mask, *factors, *packed)
        ctx.layout, ctx.spec, ctx.source, ctx.group_metadata, ctx.scales = layout, spec, source, metadata, scales
        ctx.native_activation_backward = bool(native_activation_backward)
        ctx.packed_ids = tuple(id(t) for t in packed)
        ctx.autocast_enabled = torch.is_autocast_enabled(tokens.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(tokens.device.type)
        loras = tuple(None if s is None else GatedLoRA(factors[2*i], factors[2*i+1], s)
                      for i, s in enumerate(scales))
        ctx.active_segments = []
        return _evaluate(tokens, scores, layout, mask, spec, source, loras, metadata,
                         native_activation_backward=ctx.native_activation_backward,
                         active_segments=ctx.active_segments)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        tokens, scores, _boundaries, order, mask, *state = ctx.saved_tensors
        factors = state[:6]
        ctx.source.validate()
        if tuple(id(t) for t in ctx.source.packed_tensors()) != ctx.packed_ids:
            raise RuntimeError("packed expert generation changed between forward and backward")
        inputs = (tokens, scores, *factors)
        grads = [torch.zeros_like(t, memory_format=torch.contiguous_format)
                 if t is not None and t.requires_grad else None for t in inputs]
        names, widths, _ = ctx.group_metadata
        flat_mask, flat_scores = mask.reshape(-1), scores.reshape(-1)
        dtype = torch.float64 if tokens.dtype == torch.float64 else torch.float32
        for group, start, stop in ctx.active_segments:
            slots = order[start:stop].long()
            slots = slots[flat_mask.index_select(0, slots)]
            ids = torch.div(slots, ctx.layout.top_k, rounding_mode="floor")
            # Slice before enabling autograd so factor gradients stay group-local.
            local = (tokens.index_select(0, ids), flat_scores.index_select(0, slots),
                     *(None if t is None else t[group] for t in factors))
            replay = tuple(None if v is None else v.detach().requires_grad_(t.requires_grad)
                           for v, t in zip(local, inputs, strict=True))
            loras = tuple(None if s is None else GatedLoRA(replay[2+2*i], replay[3+2*i], s)
                          for i, s in enumerate(ctx.scales))
            with torch.enable_grad(), torch.autocast(
                device_type=tokens.device.type, enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype,
            ):
                value = _evaluate_group(replay[0], group, widths[group], names, ctx.spec, ctx.source,
                                        loras, ctx.native_activation_backward)
                weighted = value.to(dtype) * replay[1].to(dtype).unsqueeze(1)
                wanted = tuple(t for t in replay if t is not None and t.requires_grad)
                values = torch.autograd.grad(weighted, wanted, grad_output.index_select(0, ids).to(dtype))
            iterator = iter(values)
            for index, target in enumerate(grads):
                if target is None:
                    continue
                gradient = next(iterator)
                if index == 0:
                    target.index_add_(0, ids, gradient)
                elif index == 1:
                    target.view(-1).index_copy_(0, slots, gradient)
                else:
                    target[group].copy_(gradient)
        return (grads[0], grads[1], None, None, None, None, *grads[2:],
                None, None, None, None, None, *(None for _ in state[6:]))


class GatedKernelMode(str, Enum):
    FUSED = "fused"
    SPLIT = "split"


@dataclass(frozen=True)
class GatedKernelCapabilities:
    """An explicit implementation declaration, including PDL safety properties."""

    modes: frozenset[GatedKernelMode]
    activations: frozenset[str]
    supports_backward: bool
    supports_mask: bool
    supports_ragged: bool
    supported_compute_capabilities: frozenset[tuple[int, int]]
    pdl_same_stream: bool = False
    pdl_producer_trigger: bool = False
    pdl_consumer_wait: bool = False


class GatedKernel(Protocol):
    capabilities: GatedKernelCapabilities

    def run(self, *, mode: GatedKernelMode, pdl: bool, **kwargs: object) -> torch.Tensor: ...


def run_gated_kernel(
    implementation: GatedKernel, *, mode: GatedKernelMode, activation: str,
    device: torch.device, training: bool, masked: bool, ragged: bool, pdl: bool = False,
    **kwargs: object,
) -> torch.Tensor:
    """Run only an explicitly declared compatible provider implementation."""
    mode = GatedKernelMode(mode)
    cap = implementation.capabilities
    if not isinstance(cap, GatedKernelCapabilities):
        raise TypeError("gated kernel must declare GatedKernelCapabilities")
    if device.type != "cuda":
        raise RuntimeError("fused gated kernels require CUDA SM90+")
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability[0] < 9:
        raise RuntimeError("fused gated kernels require CUDA SM90+")
    if capability not in cap.supported_compute_capabilities:
        raise RuntimeError(f"gated kernel does not declare support for compute capability {capability}")
    if (mode not in cap.modes or activation not in cap.activations
            or (training and not cap.supports_backward) or (masked and not cap.supports_mask)
            or (ragged and not cap.supports_ragged)):
        raise RuntimeError("gated kernel does not support the requested execution contract")
    if pdl and (mode is not GatedKernelMode.SPLIT or not all((
        cap.pdl_same_stream, cap.pdl_producer_trigger, cap.pdl_consumer_wait,
    ))):
        raise RuntimeError("PDL requires a same-stream producer trigger and consumer dependency wait")
    return implementation.run(mode=mode, pdl=pdl, **kwargs)
