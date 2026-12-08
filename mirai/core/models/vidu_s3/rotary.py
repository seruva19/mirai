"""Split-half rotary embeddings for flattened video grids."""

from __future__ import annotations

import math

import torch

from .ops import _triton_enabled, tl, triton


def build_video_rope_freqs(
    t_coords,
    h_coords,
    w_coords,
    head_dim,
    *,
    mode="exp",
    theta=10000.0,
    device=None,
):
    """Return cosine and sine with one lane per split-half pair.

    Coordinates broadcast together. Negative temporal positions pin references
    in a distinct range, and adding a temporal offset selects a stream segment.
    """
    if head_dim < 2 or head_dim % 2 or theta <= 0:
        raise ValueError("RoPE requires positive theta and an even head dimension")
    if mode not in {"exp", "exp2", "pow"}:
        raise ValueError(f"Unknown RoPE frequency mode: {mode}")
    coordinates = torch.broadcast_tensors(
        *(
            torch.as_tensor(axis, dtype=torch.float32, device=device)
            for axis in (t_coords, h_coords, w_coords)
        )
    )
    half = head_dim // 2
    spatial = half // 3
    angles = []
    for axis, pairs in zip(coordinates, (half - 2 * spatial, spatial, spatial)):
        if not pairs:
            continue
        exponent = -torch.arange(pairs, device=axis.device, dtype=torch.float32) / pairs
        if mode == "exp":
            inv_freq = (math.log(theta) * exponent).exp()
        elif mode == "exp2":
            inv_freq = (math.log2(theta) * exponent).exp2()
        else:
            inv_freq = theta**exponent
        angles.append(axis[..., None] * inv_freq)
    phase = torch.cat(angles, dim=-1)
    return phase.cos(), phase.sin()


def _grid_rope(grid, head_dim, device, *, time_offset=0):
    frames, height, width = grid
    times, rows, columns = torch.meshgrid(
        torch.arange(frames, device=device) + time_offset,
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    return build_video_rope_freqs(
        times.flatten(),
        rows.flatten(),
        columns.flatten(),
        head_dim,
    )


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
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lane = pair % HALF
        token = pair // (HEADS * HALF) % SEQ
        first = (pair // HALF) * (2 * HALF) + lane
        valid = pair < TOTAL
        left = tl.load(X + first, valid, 0).to(tl.float32)
        right = tl.load(X + first + HALF, valid, 0).to(tl.float32)
        cos = tl.load(C + token * HALF + lane, valid, 0)
        sin = tl.load(S + token * HALF + lane, valid, 0)
        rotated_left = left * cos - right * sin
        rotated_right = right * cos + left * sin
        if Y.dtype.element_ty == tl.bfloat16:
            rotated_left = rotated_left.to(tl.bfloat16, fp_downcast_rounding="rtne")
            rotated_right = rotated_right.to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(Y + first, rotated_left, valid)
        tl.store(Y + first + HALF, rotated_right, valid)


def apply_rotary_emb_3d(x, cos, sin=None, *, use_triton=None):
    """Rotate BSHD activations using shared [S, D/2] or batched [B, S, D/2] frequencies."""
    if sin is None:
        cos, sin = cos
    if x.ndim != 4 or cos.shape != sin.shape or cos.shape[-2:] != (x.shape[1], x.shape[-1] // 2):
        raise ValueError("RoPE frequencies must match the sequence and half-head dimensions")
    if x.shape[-1] % 2 or cos.ndim not in {2, 3}:
        raise ValueError("RoPE requires an even head dimension and shared or batched frequencies")
    if cos.ndim == 3 and cos.shape[0] != x.shape[0]:
        raise ValueError("Batched RoPE frequencies must match the activation batch size")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE frequencies must be on the activation device")
    if (
        x.numel()
        and cos.ndim == 2
        and _triton_enabled(x, use_triton)
        and not (
            torch.is_grad_enabled() and (x.requires_grad or cos.requires_grad or sin.requires_grad)
        )
    ):
        result = torch.empty_like(x, memory_format=torch.contiguous_format)
        _rope_kernel[(triton.cdiv(x.numel() // 2, 256),)](
            x.contiguous(),
            cos.float().contiguous(),
            sin.float().contiguous(),
            result,
            x.numel() // 2,
            x.shape[2],
            x.shape[1],
            x.shape[-1] // 2,
            256,
            enable_fp_fusion=False,
        )
        return result
    left, right = x.float().chunk(2, dim=-1)
    cos, sin = cos.float().unsqueeze(-2), sin.float().unsqueeze(-2)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(x.dtype)
