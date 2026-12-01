"""Temporal page admission and the optional device page-table boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCacheKey
from mirai.core.moe.runtime.temporal_expert_cache import (
    TemporalExpertLineage,
    rank_temporal_weight_requests,
)
from mirai.core.training.residency.unified_paged_pool import PageHandle, PageKind, UnifiedPagedPool


@dataclass(frozen=True)
class GraphPageSpec:
    """Fixed device table shape and arena layout required by a graph executor."""

    max_handles: int
    max_pages_per_handle: int
    page_bytes: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (
            self.max_handles, self.max_pages_per_handle, self.page_bytes,
        )):
            raise ValueError("Graph page-table dimensions must be positive integers.")


class PagedGraphExecutor(Protocol):
    """Device implementation of ordered transfer, publication, and replay.

    Implementations own a fixed device page table and a pool-backed gather
    workspace or a documented direct page-aware operator. Publication must be
    ordered after transfers and earlier graph readers on the consuming stream.
    """

    def queue(self, handle: PageHandle, source: tuple[Any, ...], *, stream: Any) -> None: ...

    def publish(self, handles: tuple[PageHandle, ...], *, stream: Any) -> None: ...

    def capture(self, handles: tuple[PageHandle, ...], workspace: PageHandle, *, stream: Any) -> Any: ...

    def replay(self, graph: Any, handles: tuple[PageHandle, ...], *, stream: Any) -> Any: ...

    def invalidate(self, graph: Any, *, stream: Any) -> None: ...


def require_paged_graph_executor(pool: UnifiedPagedPool, spec: GraphPageSpec) -> PagedGraphExecutor:
    """Fail closed until an implementation supports device-table publication."""
    raise RuntimeError("No graph-compatible paged device executor is available.")


class TemporalPagedReference:
    """CPU reference using the temporal cache's physical-key ordering."""

    def __init__(self, pool: UnifiedPagedPool, *, max_prefetch: int) -> None:
        if pool.device.type != "cpu":
            raise ValueError("The temporal paged reference requires a CPU pool.")
        if type(max_prefetch) is not int or max_prefetch <= 0:
            raise ValueError("Temporal prefetch bound must be positive.")
        self.pool = pool
        self.max_prefetch = max_prefetch
        self._clip = ""
        self._lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]] = {}
        self._handles: dict[ExpertDeviceCacheKey, PageHandle] = {}

    def begin_clip(self, clip: str) -> None:
        if not isinstance(clip, str) or not clip.strip():
            raise ValueError("A non-empty clip identity is required.")
        handles = []
        for key, expected in self._handles.items():
            current = self.pool.current_handle(key)
            if current is not None and current != expected:
                raise ValueError("Temporal weight page generation changed outside its owner.")
            if current is not None:
                handles.append(current)
        self.pool.invalidate_many(handles)
        self._lineage.clear()
        self._handles.clear()
        self._clip = clip

    def schedule(
        self,
        predictions: dict[TemporalExpertLineage, tuple[tuple[int, int], ...]],
        *,
        projections: tuple[str, ...],
        key_for: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheKey],
        source: Callable[[TemporalExpertLineage, int, str], tuple[Any, ...]],
    ) -> int:
        import torch

        if not self._clip or any(lineage.clip != self._clip for lineage in predictions):
            raise ValueError("Temporal prefetch clip lineage does not match.")
        for key, expected in tuple(self._handles.items()):
            current = self.pool.current_handle(key)
            if current is None:
                del self._handles[key]
                del self._lineage[key]
            elif current != expected:
                raise ValueError("Temporal weight page generation changed outside its owner.")
        selected, lineage_for = rank_temporal_weight_requests(
            predictions, projections=projections, key_for=key_for,
            known_lineage=self._lineage, limit=self.max_prefetch,
        )
        forecast = tuple(key for key, _value in selected)
        queued = 0
        for key, (_score, lineage, expert, projection) in selected:
            current = self.pool.current_handle(key)
            if current is not None:
                if key not in self._handles or self._handles[key] != current:
                    raise ValueError("Temporal page key is owned by a different producer.")
                continue
            tensors = source(lineage, expert, projection)
            if not tensors or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu"
                                  or not t.is_contiguous() for t in tensors):
                raise ValueError("Reference sources must be contiguous CPU tensors.")
            chunks = tuple(t.detach().reshape(-1).view(torch.uint8) for t in tensors)
            size = sum(chunk.numel() for chunk in chunks)
            handle, created = self.pool.request(key, size, kind=PageKind.WEIGHT, forecast=forecast)
            if created:
                self.pool.write_reference(handle, chunks)
                queued += 1
            self._lineage[key] = lineage_for[key]
            self._handles[key] = handle
        return queued


__all__ = ["GraphPageSpec", "PagedGraphExecutor", "TemporalPagedReference", "require_paged_graph_executor"]
