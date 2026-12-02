"""Temporal page admission and the optional device page-table boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol
from uuid import uuid4

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCacheKey
from mirai.core.moe.runtime.temporal_expert_cache import (
    TemporalExpertLineage,
    rank_temporal_weight_requests,
)
from mirai.core.training.residency.unified_paged_pool import (
    PageHandle, PageKind, PageReadLease, PageWriteLease, UnifiedPagedPool,
)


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

    def capture(
        self, handles: tuple[PageHandle, ...], workspace: PageHandle, *, stream: Any,
        compute: Callable[[tuple[Any, ...]], Any] | None = None,
    ) -> Any: ...

    def replay(self, graph: Any, handles: tuple[PageHandle, ...], *, stream: Any) -> Any: ...

    def invalidate(self, graph: Any, *, stream: Any) -> None: ...

    def close(self) -> None: ...


@dataclass
class _CapturedPages:
    owner: Any
    graph: Any
    workspace: PageHandle
    workspace_lease: PageWriteLease
    output: Any
    sizes: tuple[int, ...]
    computation: Any = None
    valid: bool = True
    failed: bool = False


class PagedGraphOutput:
    """A replay result consumed on the replay stream before release."""

    def __init__(self, owner: DevicePagedGraphExecutor, capture: _CapturedPages, stream: Any) -> None:
        self._owner, self._capture, self._stream = owner, capture, stream
        self._released = False

    def bytes_for(self, index: int) -> Any:
        if self._released or not self._capture.valid:
            raise RuntimeError("The paged graph output is no longer leased.")
        if type(index) is not int or not 0 <= index < len(self._capture.sizes):
            raise IndexError("Paged graph output index is out of range.")
        return self._capture.output[index].reshape(-1)[:self._capture.sizes[index]]

    def result(self) -> Any:
        if self._released or not self._capture.valid:
            raise RuntimeError("The paged graph output is no longer leased.")
        if self._capture.computation is None:
            raise RuntimeError("The paged graph has no captured computation.")
        return self._capture.computation

    def release(self) -> None:
        if self._released:
            raise RuntimeError("The paged graph output has already been released.")
        self._owner._release_output(self)
        self._released = True


class DevicePagedGraphExecutor:
    """One fixed CUDA page table and one captured gather with explicit leases.

    The gather workspace must be a contiguous suffix obtained using
    ``pool.request_contiguous_workspace(..., suffix=True)`` before those pages
    are occupied. Its bytes and the table are both charged to the pool. Calls
    are serialized by the owner; outputs must be consumed on the replay stream.
    """

    def __init__(self, pool: UnifiedPagedPool, spec: GraphPageSpec) -> None:
        import torch

        if pool.device.type != "cuda":
            raise RuntimeError("A graph-compatible paged device executor requires a CUDA pool.")
        if pool.page_bytes != spec.page_bytes or pool.page_bytes % 8:
            raise ValueError("The pool page size must match the spec and be divisible by eight.")
        self.pool, self.spec = pool, spec
        self._rows = spec.max_handles * spec.max_pages_per_handle
        table, _ = pool.request_contiguous_workspace(("paged-graph-table", uuid4().hex), self._rows * 8)
        try:
            table_lease = pool.acquire_workspace(table)
            start = table.pages[0]
            device_table = pool._storage[start:start + len(table.pages)].reshape(-1)[:self._rows * 8].view(torch.int64)
            host_tables = tuple(torch.empty(self._rows, dtype=torch.int64, pin_memory=True) for _ in range(2))
        except BaseException:
            if "table_lease" in locals():
                # No device operations have been submitted by this constructor.
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(pool.device))
                table_lease.release(event)
                event.synchronize()
                pool.reap()
            pool.invalidate(table)
            raise
        self._table, self._table_lease = table, table_lease
        self._device_table, self._host_tables = device_table, host_tables
        self._host_table_events: list[Any | None] = [None, None]
        self._published: tuple[PageHandle, ...] | None = None
        self._last_use = None
        self._capture: _CapturedPages | None = None
        self._active_output: PagedGraphOutput | None = None
        self._retired: list[tuple[Any, Any]] = []
        self._failed_graphs: list[Any] = []
        self._quarantined: list[PageReadLease | PageWriteLease] = []
        self._broken = self._closed = False

    def _check(self, stream: Any | None = None) -> None:
        if self._closed:
            raise RuntimeError("Paged graph executor is closed.")
        if self._broken:
            raise RuntimeError("Paged graph executor completion could not be verified.")
        if stream is not None and getattr(stream, "device", None) != self.pool.device:
            raise ValueError("The CUDA stream must belong to the pool device.")

    @staticmethod
    def _event(stream: Any) -> Any:
        import torch

        event = torch.cuda.Event()
        event.record(stream)
        return event

    def _finish(self, stream: Any, leases: list[Any]) -> Any:
        try:
            event = self._event(stream)
            while leases:
                leases[-1].release(event)
                leases.pop()
        except BaseException:
            self._broken = True
            self._quarantined.extend(leases)
            leases.clear()
            raise
        self._last_use = event
        return event

    def _wait_last(self, stream: Any) -> None:
        if self._last_use is not None:
            stream.wait_event(self._last_use)

    def _validate_handles(self, handles: tuple[PageHandle, ...]) -> None:
        if not isinstance(handles, tuple) or not 1 <= len(handles) <= self.spec.max_handles:
            raise ValueError("The number of published handles exceeds the graph bound.")
        if len({handle.key for handle in handles}) != len(handles):
            raise ValueError("Published handles must be unique.")
        for handle in handles:
            self.pool._entry(handle)
            if handle.kind is not PageKind.WEIGHT or len(handle.pages) > self.spec.max_pages_per_handle:
                raise ValueError("A published weight exceeds the per-handle page bound.")
        if self._capture is not None and tuple(h.size_bytes for h in handles) != self._capture.sizes:
            raise ValueError("Published weights must preserve the captured byte sizes.")

    def _acquire(self, handles: tuple[PageHandle, ...], stream: Any, leases: list[PageReadLease]) -> None:
        for handle in handles:
            leases.append(self.pool.acquire_ordered(handle, stream=stream))

    def queue(self, handle: PageHandle, source: tuple[Any, ...], *, stream: Any) -> None:
        """Queue immutable pinned CPU sources, retaining them until transfer completion."""
        import torch

        self._check(stream)
        self.pool._entry(handle)
        if (not isinstance(source, tuple) or not source
                or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu"
                       or not t.is_contiguous() or not t.is_pinned() for t in source)):
            raise ValueError("Transfer sources must be contiguous pinned CPU tensors.")
        chunks = tuple(t.detach().reshape(-1).view(torch.uint8) for t in source)
        if sum(chunk.numel() for chunk in chunks) != handle.size_bytes:
            raise ValueError("Transfer source length must match the requested size.")
        self.pool.begin_transfer(handle, source=(source, chunks), stream=stream)
        try:
            with torch.cuda.stream(stream):
                page_index = offset = 0
                for chunk in chunks:
                    position = 0
                    while position < chunk.numel():
                        count = min(self.pool.page_bytes - offset, chunk.numel() - position)
                        self.pool._storage[handle.pages[page_index], offset:offset + count].copy_(
                            chunk[position:position + count], non_blocking=True,
                        )
                        position += count
                        offset += count
                        if offset == self.pool.page_bytes:
                            page_index += 1
                            offset = 0
                if offset:
                    self.pool._storage[handle.pages[page_index], offset:].zero_()
                event = self._event(stream)
            self.pool.finish_transfer(handle, event, source=source)
        except BaseException:
            try:
                fence = self._event(stream)
            except BaseException:
                fence = None
            self.pool.fail_transfer(handle, fence)
            raise

    def publish(self, handles: tuple[PageHandle, ...], *, stream: Any) -> None:
        import torch

        self._check(stream)
        if self._active_output is not None:
            raise RuntimeError("Release the previous graph output before publication.")
        self._validate_handles(handles)
        if self._capture is not None:
            limit = self._capture.workspace.pages[0]
            if any(page >= limit for handle in handles for page in handle.pages):
                raise ValueError("Published weights overlap the gather workspace.")
        # A fixed staging ring provides nonblocking backpressure while H2D is in flight.
        try:
            slot = next((index for index, event in enumerate(self._host_table_events)
                         if event is None or event.query()), None)
        except BaseException:
            self._broken = True
            raise
        if slot is None:
            raise RuntimeError("All pinned page-table staging slots are busy; retry after completion.")
        host_table = self._host_tables[slot]
        leases: list[PageReadLease] = []
        submitted = False
        try:
            self._wait_last(stream)
            self._acquire(handles, stream, leases)
            first = handles[0].pages[0]
            pages = []
            for index in range(self.spec.max_handles):
                selected = handles[index].pages if index < len(handles) else ()
                pages.extend(selected)
                pages.extend([first] * (self.spec.max_pages_per_handle - len(selected)))
            for index, page in enumerate(pages):
                host_table[index] = page
            with torch.cuda.stream(stream):
                submitted = True
                self._device_table.copy_(host_table, non_blocking=True)
                event = self._finish(stream, leases)
            self._host_table_events[slot] = event
            self._published = handles
        except BaseException:
            self._published = None
            if leases and not self._broken:
                event = self._finish(stream, leases)
                if submitted:
                    self._host_table_events[slot] = event
            raise

    def capture(
        self, handles: tuple[PageHandle, ...], workspace: PageHandle, *, stream: Any,
        compute: Callable[[tuple[Any, ...]], Any] | None = None,
    ) -> Any:
        import torch

        self._check(stream)
        if self._capture is not None:
            raise RuntimeError("Invalidate the existing paged graph before capturing another.")
        if self._published != handles:
            raise ValueError("Capture handles must match the latest publication.")
        self._validate_handles(handles)
        self.pool._entry(workspace)
        total = self.pool.capacity_bytes // self.pool.page_bytes
        if (workspace.kind is not PageKind.WORKSPACE
                or workspace.size_bytes < self._rows * self.pool.page_bytes
                or workspace.pages != tuple(range(workspace.pages[0], total))):
            raise ValueError("Graph gather requires a sufficiently large contiguous suffix workspace.")
        limit = workspace.pages[0]
        if self._table.pages[-1] >= limit or any(page >= limit for h in handles for page in h.pages):
            raise ValueError("Graph table, weights, and gather workspace must be disjoint.")
        if stream.cuda_stream == torch.cuda.default_stream(self.pool.device).cuda_stream:
            raise ValueError("CUDA graph capture requires a non-default stream.")
        leases: list[Any] = []
        workspace_lease = self.pool.acquire_workspace(workspace)
        graph = None
        try:
            self._wait_last(stream)
            self._acquire(handles, stream, leases)
            source = self.pool._storage[:limit]
            output = self.pool._storage[limit:limit + self._rows]
            views = output.view(self.spec.max_handles, self.spec.max_pages_per_handle, self.pool.page_bytes)
            payload = tuple(views[index].reshape(-1)[:handle.size_bytes] for index, handle in enumerate(handles))
            with torch.cuda.stream(stream):
                torch.index_select(source, 0, self._device_table, out=output)
                if compute is not None:
                    warm_result = compute(payload)
                    if not isinstance(warm_result, torch.Tensor) or warm_result.device != self.pool.device:
                        raise ValueError("Paged graph computation must return a tensor on the pool device.")
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    torch.index_select(source, 0, self._device_table, out=output)
                    computation = compute(payload) if compute is not None else None
                finally:
                    graph.capture_end()
                if compute is not None and (
                    not isinstance(computation, torch.Tensor)
                    or computation.device != warm_result.device
                    or computation.dtype != warm_result.dtype
                    or computation.shape != warm_result.shape
                ):
                    raise ValueError("Captured paged graph computation must match its warm-up tensor.")
            result = _CapturedPages(self, graph, workspace, workspace_lease,
                                    views, tuple(handle.size_bytes for handle in handles), computation)
            self._finish(stream, leases)
        except BaseException:
            leases.append(workspace_lease)
            if not self._broken:
                try:
                    event = self._finish(stream, leases)
                except BaseException:
                    if graph is not None:
                        self._failed_graphs.append(graph)
                    raise
                if graph is not None:
                    self._retired.append((graph, event))
            else:
                self._quarantined.extend(leases)
                if graph is not None:
                    self._failed_graphs.append(graph)
            raise
        self._capture = result
        return result

    def _check_graph(self, graph: Any, *, allow_failed: bool = False) -> _CapturedPages:
        if not isinstance(graph, _CapturedPages) or graph.owner is not self or graph is not self._capture or not graph.valid:
            raise ValueError("Paged graph is stale or belongs to another executor.")
        if graph.failed and not allow_failed:
            raise RuntimeError("Paged graph replay failed; invalidate the capture.")
        self.pool._entry(graph.workspace)
        return graph

    def replay(self, graph: Any, handles: tuple[PageHandle, ...], *, stream: Any) -> PagedGraphOutput:
        import torch

        self._check(stream)
        capture = self._check_graph(graph)
        if self._active_output is not None:
            raise RuntimeError("Release the previous graph output before replay.")
        if self._published != handles:
            raise ValueError("Replay handles must match the latest publication.")
        self._validate_handles(handles)
        leases: list[PageReadLease] = []
        try:
            self._wait_last(stream)
            self._acquire(handles, stream, leases)
            with torch.cuda.stream(stream):
                capture.graph.replay()
                self._finish(stream, leases)
        except BaseException:
            if leases and not self._broken:
                self._finish(stream, leases)
            capture.failed = True
            raise
        result = PagedGraphOutput(self, capture, stream)
        self._active_output = result
        return result

    def _release_output(self, output: PagedGraphOutput) -> None:
        self._check(output._stream)
        if self._active_output is not output:
            raise ValueError("Paged graph output is stale or belongs to another executor.")
        try:
            self._last_use = self._event(output._stream)
        except BaseException:
            self._broken = True
            raise
        self._active_output = None

    def invalidate(self, graph: Any, *, stream: Any) -> None:
        self._check(stream)
        capture = self._check_graph(graph, allow_failed=True)
        if self._active_output is not None:
            raise RuntimeError("Release the previous graph output before invalidation.")
        self._wait_last(stream)
        event = self._finish(stream, [capture.workspace_lease])
        capture.valid = False
        self._capture = None
        self._retired.append((capture, event))
        self._retired = [(item, fence) for item, fence in self._retired if not fence.query()]

    def close(self) -> None:
        import torch

        if self._closed:
            return
        self._check()
        if self._capture is not None or self._active_output is not None:
            raise RuntimeError("Invalidate the paged graph before closing the executor.")
        try:
            if self._last_use is None:
                self._last_use = self._event(torch.cuda.current_stream(self.pool.device))
            self._last_use.synchronize()
            for _capture, fence in self._retired:
                fence.synchronize()
            self._table_lease.release(self._last_use)
            self.pool.reap()
            self.pool.invalidate(self._table)
        except BaseException:
            self._broken = True
            raise
        self._retired.clear()
        self._closed = True


def require_paged_graph_executor(pool: UnifiedPagedPool, spec: GraphPageSpec) -> PagedGraphExecutor:
    """Create the bounded CUDA executor; CPU callers use the reference path."""
    return DevicePagedGraphExecutor(pool, spec)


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


__all__ = ["DevicePagedGraphExecutor", "GraphPageSpec", "PagedGraphExecutor", "PagedGraphOutput",
           "TemporalPagedReference", "require_paged_graph_executor"]
