"""Bounded Triton assignment for HVA anchor refreshes.

Each token compares only the valid centers in its one-cell 3D neighborhood.
The caller retains ownership of the reference path and decides when this
optional CUDA kernel is used.
"""

from __future__ import annotations

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _triton_kernel():
    try:
        import triton
        import triton.language as tl
    except ModuleNotFoundError as exc:
        if exc.name == "triton" or (exc.name and exc.name.startswith("triton.")):
            raise RuntimeError("HVA anchor assignment requires Triton.") from exc
        raise

    @triton.jit
    def kernel(
        data_ptr,
        centers_ptr,
        labels_ptr,
        nearest_ptr,
        second_ptr,
        N_TOKENS: tl.constexpr,
        N_CENTERS: tl.constexpr,
        FEATURES: tl.constexpr,
        GRID_T: tl.constexpr,
        GRID_H: tl.constexpr,
        GRID_W: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        CELLS_T: tl.constexpr,
        CELLS_H: tl.constexpr,
        CELLS_W: tl.constexpr,
        BLOCK_TOKENS: tl.constexpr,
        BLOCK_FEATURES: tl.constexpr,
    ):
        token = (tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)).to(tl.int64)
        token_mask = token < N_TOKENS
        token_t = token // (GRID_H * GRID_W)
        token_h = (token // GRID_W) % GRID_H
        token_w = token % GRID_W
        home_t = token_t // BLOCK_T
        home_h = token_h // BLOCK_H
        home_w = token_w // BLOCK_W

        best_distance_sq = tl.full((BLOCK_TOKENS,), float("inf"), tl.float32)
        second_distance_sq = tl.full((BLOCK_TOKENS,), float("inf"), tl.float32)
        best_center = tl.full((BLOCK_TOKENS,), -1, tl.int64)
        has_best = tl.full((BLOCK_TOKENS,), False, tl.int1)

        for delta_t in tl.static_range(-1, 2):
            center_t = home_t + delta_t
            for delta_h in tl.static_range(-1, 2):
                center_h = home_h + delta_h
                for delta_w in tl.static_range(-1, 2):
                    center_w = home_w + delta_w
                    valid_center = (
                        token_mask
                        & (center_t >= 0)
                        & (center_t < CELLS_T)
                        & (center_h >= 0)
                        & (center_h < CELLS_H)
                        & (center_w >= 0)
                        & (center_w < CELLS_W)
                    )
                    center_index = (center_t * CELLS_H + center_h) * CELLS_W + center_w
                    safe_center_index = tl.minimum(tl.maximum(center_index, 0), N_CENTERS - 1)
                    distance_sq = tl.full((BLOCK_TOKENS,), 0.0, tl.float32)
                    for feature_start in range(0, FEATURES, BLOCK_FEATURES):
                        feature = feature_start + tl.arange(0, BLOCK_FEATURES)
                        feature_mask = feature < FEATURES
                        data_value = tl.load(
                            data_ptr + token[:, None] * FEATURES + feature[None, :],
                            mask=token_mask[:, None] & feature_mask[None, :],
                            other=0.0,
                        )
                        center_value = tl.load(
                            centers_ptr + safe_center_index[:, None] * FEATURES + feature[None, :],
                            mask=valid_center[:, None] & feature_mask[None, :],
                            other=0.0,
                        )
                        delta = data_value - center_value
                        distance_sq += tl.sum(delta * delta, axis=1)

                    # Preserve a valid center choice when every squared distance
                    # overflows to +inf; masked neighbors can never win the tie.
                    candidate = tl.where(valid_center, distance_sq, float("inf"))
                    candidate_valid = valid_center & (candidate == candidate)
                    better = candidate_valid & (
                        (~has_best)
                        | (candidate < best_distance_sq)
                        | ((candidate == best_distance_sq) & (center_index < best_center))
                    )
                    second_from_best = better & has_best
                    second_from_candidate = (
                        candidate_valid & has_best & (~better) & (candidate < second_distance_sq)
                    )
                    second_distance_sq = tl.where(
                        second_from_best,
                        best_distance_sq,
                        tl.where(second_from_candidate, candidate, second_distance_sq),
                    )
                    best_distance_sq = tl.where(better, candidate, best_distance_sq)
                    best_center = tl.where(better, center_index, best_center)
                    has_best = has_best | better

        nearest = tl.sqrt(best_distance_sq)
        second = tl.sqrt(second_distance_sq)
        tl.store(labels_ptr + token, best_center, mask=token_mask)
        tl.store(nearest_ptr + token, nearest, mask=token_mask)
        tl.store(second_ptr + token, second, mask=token_mask)

    return triton, kernel


def _triplet(name: str, value: tuple[int, int, int]) -> tuple[int, int, int]:
    if (type(value) is not tuple or len(value) != 3
            or any(type(item) is not int or item < 1 for item in value)):
        raise ValueError(f"HVA {name} must contain three positive integers.")
    return value


def hva_anchor_assign(
    data: torch.Tensor,
    centers: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign row-major FP32 CUDA tokens to their nearest local HVA centers.

    Returns ``(labels, nearest_distance, second_distance)`` with dtypes
    ``int64``, ``float32`` and ``float32``. Distances use FP32 squared
    differences followed by a square root; their reduction can differ from
    ``torch.cdist`` near ties. Equal nearest distances select the smallest
    flattened center index. A missing second local center yields ``+inf``.
    """
    if not isinstance(data, torch.Tensor) or not isinstance(centers, torch.Tensor):
        raise TypeError("HVA anchor assignment requires tensor inputs.")
    if data.ndim != 2 or centers.ndim != 2 or data.shape[1] < 1 or centers.shape[1] != data.shape[1]:
        raise ValueError("HVA anchor inputs must have matching [tokens, features] and [centers, features] layouts.")
    if data.dtype != torch.float32 or centers.dtype != torch.float32:
        raise ValueError("HVA anchor inputs must be FP32.")
    if not data.is_contiguous() or not centers.is_contiguous():
        raise ValueError("HVA anchor inputs must be contiguous.")
    if data.device.type != "cuda" or centers.device != data.device:
        raise RuntimeError("HVA anchor assignment requires same-device CUDA tensors.")

    grid = _triplet("grid", grid)
    block = _triplet("block", block)
    n_tokens, features = (int(data.shape[0]), int(data.shape[1]))
    if n_tokens != grid[0] * grid[1] * grid[2]:
        raise ValueError("HVA token count must match the row-major 3D grid.")
    cell_grid = tuple((size + tile - 1) // tile for size, tile in zip(grid, block))
    n_centers = cell_grid[0] * cell_grid[1] * cell_grid[2]
    if int(centers.shape[0]) != n_centers:
        raise ValueError("HVA centers must match the row-major ceil(grid / block) cell grid.")

    labels = torch.empty((n_tokens,), device=data.device, dtype=torch.long)
    nearest = torch.empty((n_tokens,), device=data.device, dtype=torch.float32)
    second = torch.empty((n_tokens,), device=data.device, dtype=torch.float32)
    if n_tokens == 0:
        return labels, nearest, second

    try:
        capability = torch.cuda.get_device_capability(data.device)
    except Exception as exc:
        raise RuntimeError("HVA anchor assignment could not resolve the CUDA device capability.") from exc
    if capability[0] < 8:
        raise RuntimeError("HVA anchor assignment requires CUDA SM80 or newer.")

    triton, kernel = _triton_kernel()
    block_tokens = min(4, triton.next_power_of_2(n_tokens))
    block_features = min(128, triton.next_power_of_2(features))
    kernel[(triton.cdiv(n_tokens, block_tokens),)](
        data,
        centers,
        labels,
        nearest,
        second,
        n_tokens,
        n_centers,
        features,
        *grid,
        *block,
        *cell_grid,
        block_tokens,
        block_features,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return labels, nearest, second
