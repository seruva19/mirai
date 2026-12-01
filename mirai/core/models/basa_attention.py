"""Shifted-window attention for packed joint video and conditioning tokens.

This implements the local shifted-window component of BASA
(https://arxiv.org/abs/2610.08772), without pooled memory or window retrieval.
Provider layouts identify each sample's visual grid and its other valid tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch

from mirai.core.models.attention_backends import dispatch_attention, dispatch_varlen_attention


@dataclass(frozen=True)
class BasaPolicy:
    mode: str = "dense"
    layout: str = "3d"
    window: tuple[int, int, int] = (0, 8, 8)
    window_1d: int = 256

    def __post_init__(self) -> None:
        if self.mode not in {"dense", "basa"}:
            raise ValueError("inference.sparse_attention_mode must be 'dense' or 'basa'.")
        if self.layout not in {"3d", "1d"}:
            raise ValueError("inference.sparse_attention_layout must be '3d' or '1d'.")
        if (len(self.window) != 3 or any(type(v) is not int for v in self.window)
                or self.window[0] < 0 or min(self.window[1:]) < 1):
            raise ValueError("inference.sparse_attention_window must be [T,H,W] with T >= 0 and H,W > 0.")
        if type(self.window_1d) is not int or self.window_1d < 1:
            raise ValueError("inference.sparse_attention_window_1d must be a positive integer.")


@dataclass(frozen=True)
class BasaSample:
    video: torch.Tensor
    global_queries: torch.Tensor
    global_keys: torch.Tensor
    grid: tuple[int, int, int]


@dataclass(frozen=True)
class BasaLayout:
    samples: tuple[BasaSample, ...]
    tokens: int
    _plans: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class BasaPlan:
    query_indices: torch.Tensor
    key_indices: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


class BasaWindowBackend(Protocol):
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int, max_seqlen_k: int,
    ) -> torch.Tensor: ...


def coordinate_sample(
    coordinates: torch.Tensor, modalities: torch.Tensor, *, start: int, end: int,
    video_modality: int = 0,
) -> BasaSample:
    """Validate one provider's row-major rectangular visual grid."""
    local_modality = modalities[start:end]
    video = torch.nonzero(local_modality == video_modality, as_tuple=False).flatten() + start
    other = torch.nonzero(local_modality != video_modality, as_tuple=False).flatten() + start
    if not video.numel():
        raise ValueError("BASA requires one nonempty visual grid per sample.")
    visual_coords = coordinates.index_select(0, video)
    if visual_coords.ndim != 2 or visual_coords.shape[1] < 6:
        raise ValueError("BASA requires visual coordinates and grid dimensions.")
    grid = tuple(int(v) for v in visual_coords[0, 3:6].tolist())
    if min(grid) < 1 or grid[0] * grid[1] * grid[2] != video.numel():
        raise ValueError("BASA requires exactly one complete rectangular video grid per sample.")
    axes = [torch.arange(size, device=video.device) for size in grid]
    expected = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    actual = visual_coords[:, :3]
    expected = expected + actual[0]
    if (not torch.equal(actual, expected.to(actual.dtype))
            or not torch.all(visual_coords[:, 3:6] == visual_coords[0, 3:6])):
        raise ValueError("BASA requires row-major visual coordinates with consistent dimensions.")
    return BasaSample(video, other, other, grid)


def coordinate_layout(coordinates: torch.Tensor, modalities: torch.Tensor,
                      cu_seqlens: torch.Tensor, *, video_modality: int = 0) -> BasaLayout:
    if coordinates.shape[0] != modalities.numel() or modalities.ndim != 1:
        raise ValueError("BASA coordinate and modality metadata must cover every token.")
    bounds = cu_seqlens.tolist()
    if (len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != modalities.numel()
            or any(a >= b for a, b in zip(bounds, bounds[1:]))):
        raise ValueError("BASA sample boundaries must partition all tokens into nonempty samples.")
    samples = tuple(coordinate_sample(coordinates, modalities, start=a, end=b,
                                      video_modality=video_modality)
                    for a, b in zip(bounds, bounds[1:]))
    return BasaLayout(samples, int(modalities.numel()))


def _windows(sample: BasaSample, policy: BasaPolicy, layer: int) -> list[torch.Tensor]:
    if policy.layout == "1d":
        size = min(policy.window_1d, int(sample.video.numel()))
        shifted = torch.roll(sample.video, shifts=-(size // 2 if layer % 2 else 0), dims=0)
        return list(shifted.split(size))
    shape = sample.grid
    window = tuple(min(shape[i], policy.window[i] or shape[i]) for i in range(3))
    grid = sample.video.reshape(shape)
    shift = tuple(-(size // 2) if layer % 2 and size < shape[i] else 0
                  for i, size in enumerate(window))
    shifted = torch.roll(grid, shifts=shift, dims=(0, 1, 2))
    return [shifted[t:t + window[0], h:h + window[1], w:w + window[2]].reshape(-1)
            for t in range(0, shape[0], window[0])
            for h in range(0, shape[1], window[1])
            for w in range(0, shape[2], window[2])]


def _segments(layout: BasaLayout, policy: BasaPolicy, layer: int):
    queries, keys = [], []
    for sample in layout.samples:
        for window in _windows(sample, policy, layer):
            queries.append(window)
            keys.append(torch.cat((window, sample.global_keys)))
        if sample.global_queries.numel():
            queries.append(sample.global_queries)
            keys.append(torch.cat((sample.video, sample.global_keys)))
    return queries, keys


def _plan(layout: BasaLayout, policy: BasaPolicy, layer: int) -> BasaPlan:
    cache_key = (policy, layer % 2)
    cached = layout._plans.get(cache_key)
    if cached is not None:
        return cached
    queries, keys = _segments(layout, policy, layer)
    if not queries:
        raise ValueError("BASA requires a nonempty layout.")
    q_index, k_index = torch.cat(queries), torch.cat(keys)
    if q_index.numel() != layout.tokens or torch.unique(q_index).numel() != layout.tokens:
        raise ValueError("BASA layout must cover every query exactly once.")
    q_lengths = [int(x.numel()) for x in queries]
    k_lengths = [int(x.numel()) for x in keys]

    def offsets(lengths):
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        return torch.tensor(cumulative, dtype=torch.int32, device=q_index.device)

    plan = BasaPlan(q_index, k_index, offsets(q_lengths), offsets(k_lengths),
                    max(q_lengths), max(k_lengths))
    layout._plans[cache_key] = plan
    return plan


def basa_reference_mask(layout: BasaLayout, policy: BasaPolicy, layer: int, *, device) -> torch.Tensor:
    """Materialize the visibility contract for small reference inputs."""
    mask = torch.zeros((layout.tokens, layout.tokens), dtype=torch.bool, device=device)
    queries, keys = _segments(layout, policy, layer)
    for query, key in zip(queries, keys):
        mask[query[:, None], key[None, :]] = True
    return mask


def basa_attention_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                             layout: BasaLayout, policy: BasaPolicy, layer: int) -> torch.Tensor:
    """Torch reference for the same mask and grouped-query semantics."""
    mask = basa_reference_mask(layout, policy, layer, device=query.device)
    repeats = query.shape[1] // key.shape[1]
    k = key.repeat_interleave(repeats, dim=1)
    v = value.repeat_interleave(repeats, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.float(), k.float()) * query.shape[-1] ** -0.5
    probabilities = torch.softmax(scores.masked_fill(~mask.unsqueeze(0), float("-inf")), dim=-1)
    return torch.einsum("hqk,khd->qhd", probabilities, v.float()).to(query.dtype)


def dispatch_basa_windows(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                          cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
                          max_seqlen_q: int, max_seqlen_k: int, backend: str) -> torch.Tensor:
    """Execute independent dense windows through the configured backend."""
    if backend in {"auto", "flash", "cudnn"} and query.shape[1] != key.shape[1]:
        repeats = query.shape[1] // key.shape[1]
        key, value = key.repeat_interleave(repeats, dim=1), value.repeat_interleave(repeats, dim=1)
    if backend in {"auto", "flash3", "flash4", "flex", "sage", "sage2"}:
        return dispatch_varlen_attention(
            query, key, value, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, backend=backend,
        )
    q_bounds, k_bounds = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    return torch.cat([dispatch_attention(query[qa:qb].unsqueeze(0), key[ka:kb].unsqueeze(0),
                                         value[ka:kb].unsqueeze(0), backend=backend).squeeze(0)
                      for qa, qb, ka, kb in zip(q_bounds, q_bounds[1:], k_bounds, k_bounds[1:])])


def basa_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                   layout: BasaLayout, policy: BasaPolicy, layer: int,
                   backend: str = "auto", window_backend: BasaWindowBackend | None = None) -> torch.Tensor:
    """Attend packed THD tensors and restore the original query order."""
    if policy.mode != "basa":
        raise ValueError("BASA execution requires sparse_attention_mode='basa'.")
    if (query.ndim != 3 or key.ndim != 3 or value.ndim != 3 or key.shape != value.shape
            or query.shape[0] != layout.tokens or key.shape[0] != layout.tokens
            or query.shape[-1] != key.shape[-1] or key.shape[1] == 0
            or query.shape[1] == 0 or query.shape[1] % key.shape[1]):
        raise ValueError("BASA requires compatible packed THD self-attention tensors.")
    plan = _plan(layout, policy, layer)
    packed_q = query.index_select(0, plan.query_indices)
    packed_k = key.index_select(0, plan.key_indices)
    packed_v = value.index_select(0, plan.key_indices)
    kwargs = dict(cu_seqlens_q=plan.cu_seqlens_q, cu_seqlens_k=plan.cu_seqlens_k,
                  max_seqlen_q=plan.max_seqlen_q, max_seqlen_k=plan.max_seqlen_k)
    result = (window_backend(packed_q, packed_k, packed_v, **kwargs) if window_backend is not None
              else dispatch_basa_windows(packed_q, packed_k, packed_v, backend=backend, **kwargs))
    if result.shape != packed_q.shape:
        raise RuntimeError("BASA window backend returned an unexpected output shape.")
    return torch.empty_like(query).index_copy_(0, plan.query_indices, result)
