"""Per-axis split-half rotary embeddings for flattened video grids."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .ops import _triton_enabled, tl, triton


class RotaryPhases(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    widths: tuple[int, ...]


def _video_widths(dim):
    if dim >= 16 and dim % 16 == 0:
        return dim // 4, 3 * dim // 8, 3 * dim // 8
    return (dim,)


def _axis_angles(positions, width, mode, theta=256.0):
    index = torch.arange(width // 2, device=positions.device, dtype=torch.float32)
    exponent = 2.0 * index / width
    if mode == "pow":
        frequency = 1.0 / (theta**exponent)
    elif mode == "exp":
        frequency = (-exponent * math.log(theta)).exp()
    elif mode == "exp2":
        frequency = (-2.0 * math.log2(theta) * index / width).exp2()
    else:
        raise ValueError(f"Unknown RoPE frequency mode: {mode}")
    return positions[..., None] * frequency


def build_video_rope_freqs(
    t_coords, h_coords, w_coords, head_dim, *, mode="pow", theta=256.0, device=None
):
    """Return one cosine and sine per pair for broadcastable T/H/W coordinates."""
    if head_dim < 2 or head_dim % 2 or theta <= 0:
        raise ValueError("RoPE requires positive theta and an even head dimension")
    coordinates = torch.broadcast_tensors(
        *(
            torch.as_tensor(axis, dtype=torch.float32, device=device)
            for axis in (t_coords, h_coords, w_coords)
        )
    )
    phase = torch.cat(
        [
            _axis_angles(axis, width, mode, theta)
            for axis, width in zip(coordinates, _video_widths(head_dim))
        ],
        dim=-1,
    )
    return phase.cos(), phase.sin()


def build_video_rope_phases(
    grids, start, head_dim, device=None, *, mode="pow", pinned=False
) -> RotaryPhases:
    """Concatenate phases in raster order, restarting coordinates for each grid."""
    coords = [
        tuple(
            axis.flatten()
            for axis in torch.meshgrid(
                torch.zeros(t, device=device, dtype=torch.float32)
                if pinned
                else torch.arange(t, device=device, dtype=torch.float32) + start,
                torch.arange(h, device=device, dtype=torch.float32),
                torch.arange(w, device=device, dtype=torch.float32),
                indexing="ij",
            )
        )
        for t, h, w in grids
    ]
    axes = (
        tuple(torch.cat(axis) for axis in zip(*coords))
        if coords
        else (torch.empty(0, device=device),) * 3
    )
    return RotaryPhases(
        *build_video_rope_freqs(*axes, head_dim, device=device, mode=mode),
        _video_widths(head_dim),
    )


def build_temporal_rope_freqs(
    start, length, dim, *, mode="pow", interpolation=1.0, device=None, dtype=torch.float32
):
    if dim < 2 or dim % 2 or interpolation <= 0:
        raise ValueError("Temporal RoPE requires even width and positive interpolation")
    positions = (torch.arange(length, device=device, dtype=torch.float32) + start) / interpolation
    phase = _axis_angles(positions, dim, mode)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def build_temporal_rope_phases(
    start, length, dim, device=None, *, mode="pow", dtype=torch.float32
) -> RotaryPhases:
    return RotaryPhases(
        *build_temporal_rope_freqs(start, length, dim, mode=mode, device=device, dtype=dtype),
        (dim,),
    )


def _grid_rope(grid, head_dim, device, *, time_offset=0):
    return build_video_rope_phases((grid,), time_offset, head_dim, device)[:2]


if triton is not None:

    @triton.jit
    def _rope_kernel(
        X,
        C,
        S,
        Y,
        TOTAL: tl.constexpr,
        HEADS: tl.constexpr,
        SEQ: tl.constexpr,
        ROWS: tl.constexpr,
        HALF: tl.constexpr,
        WIDTHS: tl.constexpr,
        LOW_PRECISION: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lane = pair % HALF
        token = pair // (HEADS * HALF) % SEQ if ROWS != 1 else 0
        start = 0
        first_lane = lane
        span = HALF
        for width in tl.static_range(len(WIDTHS)):
            size = WIDTHS[width] // 2
            active = (lane >= start) & (lane < start + size)
            first_lane = tl.where(active, lane + start, first_lane)
            span = tl.where(active, size, span)
            start += size
        first = (pair // HALF) * (2 * HALF) + first_lane
        valid = pair < TOTAL
        left = tl.load(X + first, valid, 0).to(tl.float32)
        right = tl.load(X + first + span, valid, 0).to(tl.float32)
        cos = tl.load(C + token * HALF + lane, valid, 0)
        sin = tl.load(S + token * HALF + lane, valid, 0)
        lc, rs, rc, ls = left * cos, right * sin, right * cos, left * sin
        if LOW_PRECISION and X.dtype.element_ty != tl.float32:
            lc = lc.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            rs = rs.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            rc = rc.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            ls = ls.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(Y + first, lc - rs, valid)
        tl.store(Y + first + span, rc + ls, valid)


def _launch_rotary(x, cos, sin, widths, low_precision):
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    _rope_kernel[(triton.cdiv(x.numel() // 2, 256),)](
        x.contiguous(),
        cos.float().contiguous(),
        sin.float().contiguous(),
        result,
        x.numel() // 2,
        x.shape[2],
        x.shape[1],
        cos.shape[0],
        x.shape[-1] // 2,
        widths,
        low_precision,
        256,
        enable_fp_fusion=False,
    )
    return result


class _TritonRotaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, widths, low_precision):
        ctx.save_for_backward(cos, sin)
        ctx.widths = widths
        return _launch_rotary(x, cos, sin, widths, low_precision)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        # Forward rounds products in low_precision mode. In PyTorch backward
        # the casts round the incoming gradient (already in x.dtype), then
        # the transposed products accumulate in FP32 before the final cast.
        dx = apply_rotary_emb_3d(grad, cos, -sin, widths=ctx.widths, low_precision=False)
        return dx, None, None, None, None


def apply_rotary_emb_3d(x, cos, sin=None, *, widths=None, low_precision=False, use_triton=None):
    """Rotate BSHD activations with shared or batched phases and optional one-row broadcast."""
    if sin is None:
        if not isinstance(cos, tuple) or len(cos) not in {2, 3}:
            raise ValueError("Supply both RoPE frequencies or a tuple of rotary phases")
        phases = cos
        cos, sin = phases[:2]
        if widths is None and len(phases) == 3:
            widths = phases[2]
    dim = x.shape[-1]
    widths = _video_widths(dim) if widths is None else tuple(widths)
    if sum(widths) != dim or any(w < 2 or w % 2 for w in widths):
        raise ValueError("RoPE widths must partition the head into even, positive slices")
    if (
        x.ndim != 4
        or cos.ndim not in {2, 3}
        or cos.shape != sin.shape
        or cos.shape[-1] != dim // 2
        or cos.shape[-2] not in {1, x.shape[1]}
    ):
        raise ValueError("RoPE frequencies must match the sequence and half-head dimensions")
    if cos.ndim == 3 and cos.shape[0] != x.shape[0]:
        raise ValueError("Batched RoPE frequencies must match the activation batch size")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE frequencies must be on the activation device")
    if (
        x.numel()
        and cos.ndim == 2
        and x.dtype in {torch.float32, torch.float16, torch.bfloat16}
        and _triton_enabled(x, use_triton)
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        if torch.is_grad_enabled() and x.requires_grad:
            return _TritonRotaryFunction.apply(x, cos, sin, widths, low_precision)
        return _launch_rotary(x, cos, sin, widths, low_precision)
    half_widths = [w // 2 for w in widths]
    cos = cos.float().unsqueeze(-2).split(half_widths, dim=-1)
    sin = sin.float().unsqueeze(-2).split(half_widths, dim=-1)
    results = []
    for axis, c, s in zip(x.float().split(widths, dim=-1), cos, sin):
        left, right = axis.chunk(2, dim=-1)
        lc, rs, rc, ls = left * c, right * s, right * c, left * s
        if low_precision:
            lc, rs, rc, ls = (term.to(x.dtype).float() for term in (lc, rs, rc, ls))
        results.extend((lc - rs, rc + ls))
    return torch.cat(results, dim=-1).to(x.dtype)
