"""Per-axis split-half rotary embeddings for flattened video grids."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from mirai.core.models.rotary import _video_widths, apply_rotary_emb_3d as apply_rotary_emb_3d


class RotaryPhases(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    widths: tuple[int, ...]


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
