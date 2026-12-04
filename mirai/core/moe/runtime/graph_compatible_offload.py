"""Temporal page admission and the optional device page-table boundary."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock, get_ident
from typing import TYPE_CHECKING, Any, Callable, Protocol
from uuid import uuid4

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCacheKey
from mirai.core.moe.runtime.temporal_expert_cache import (
    TemporalExpertLineage,
    rank_temporal_weight_requests,
)
from mirai.core.training.residency.unified_paged_pool import (
    PageHandle, PageKind, PageReadLease, PageWriteLease, UnifiedPagedPool,
)

if TYPE_CHECKING:
    import torch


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


@dataclass(frozen=True)
class DirectPageCaptureDescriptor:
    """Fixed arena and page-table addresses for a page-aware graph operator.

    ``page_table[field * max_pages_per_handle + logical_page]`` contains an
    arena page index. Consumers must bound logical offsets by the matching
    ``logical_sizes`` entry before translating them through the table.
    """

    arena_storage: torch.Tensor
    page_table: torch.Tensor
    page_bytes: int
    max_pages_per_handle: int
    logical_sizes: tuple[int, ...]
    capacity_bytes: int


class PagedGraphExecutor(Protocol):
    """Device implementation of ordered transfer, publication, and replay.

    Implementations own a fixed device page table and a pool-backed gather
    workspace or a documented direct page-aware operator. Direct callbacks
    return stable output storage disjoint from the published weight pages and
    page-table storage; a pool-backed output workspace remains leased through
    capture invalidation.
    Publication must be ordered after transfers and earlier graph readers on
    the consuming stream.
    """

    def queue(self, handle: PageHandle, source: tuple[Any, ...], *, stream: Any) -> None: ...

    def publish(self, handles: tuple[PageHandle, ...], *, stream: Any) -> None: ...

    def capture(
        self, handles: tuple[PageHandle, ...], workspace: PageHandle, *, stream: Any,
        compute: Callable[[tuple[Any, ...]], Any] | None = None,
    ) -> Any: ...

    def capture_direct(
        self, handles: tuple[PageHandle, ...], *, stream: Any,
        compute: Callable[[DirectPageCaptureDescriptor], Any],
    ) -> Any: ...

    def replay(self, graph: Any, handles: tuple[PageHandle, ...], *, stream: Any) -> Any: ...

    def invalidate(self, graph: Any, *, stream: Any) -> None: ...

    def close(self) -> None: ...


@dataclass
class _CapturedPages:
    owner: Any
    graph: Any
    workspace: PageHandle | None
    workspace_lease: PageWriteLease | None
    output: Any
    sizes: tuple[int, ...]
    computation: Any = None
    direct_descriptor: DirectPageCaptureDescriptor | None = None
    valid: bool = True
    failed: bool = False


class PagedGraphOutput:
    """A replay result consumed on the replay stream before release.

    For direct captures, the compute callback owns the result storage. That
    storage must remain valid for the capture lifetime and disjoint from the
    published weight pages and page-table storage; a pool-backed output
    workspace stays leased until graph invalidation. Release fences consumers
    of the returned tensor.
    """

    def __init__(self, owner: DevicePagedGraphExecutor, capture: _CapturedPages, stream: Any) -> None:
        self._owner, self._capture, self._stream = owner, capture, stream
        self._released = False

    def bytes_for(self, index: int) -> Any:
        if self._released or not self._capture.valid:
            raise RuntimeError("The paged graph output is no longer leased.")
        if self._capture.direct_descriptor is not None:
            raise RuntimeError("Direct page-aware captures have no gathered output.")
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
    """One fixed CUDA page table and a captured gather or direct operator.

    The gather path uses a contiguous suffix workspace obtained with
    ``pool.request_contiguous_workspace(..., suffix=True)``. The direct path
    passes the fixed arena and page table to its compute callback without a
    gather workspace. The table and any gather workspace are charged to the
    pool. Calls are serialized by the owner; outputs are consumed on the replay
    stream.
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
        self._arena_storage = pool._storage.reshape(-1)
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
        if self._capture is not None and self._capture.workspace is not None:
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

    def capture_direct(
        self, handles: tuple[PageHandle, ...], *, stream: Any,
        compute: Callable[[DirectPageCaptureDescriptor], Any],
    ) -> Any:
        """Capture a page-aware operator without gathering fields to a workspace.

        The callback receives the same frozen descriptor during warmup and
        capture and must return a tensor with stable storage disjoint from the
        published weight pages and page-table storage. If that storage is
        pool-backed, its owner keeps a workspace lease active through graph
        invalidation. Replay returns the same captured tensor; release fences
        consumers before another output is published.
        """
        import torch

        self._check(stream)
        if self._capture is not None:
            raise RuntimeError("Invalidate the existing paged graph before capturing another.")
        if self._published != handles:
            raise ValueError("Capture handles must match the latest publication.")
        self._validate_handles(handles)
        if not callable(compute):
            raise TypeError("Direct paged graph capture requires a compute callback.")
        if stream.cuda_stream == torch.cuda.default_stream(self.pool.device).cuda_stream:
            raise ValueError("CUDA graph capture requires a non-default stream.")

        descriptor = DirectPageCaptureDescriptor(
            arena_storage=self._arena_storage,
            page_table=self._device_table,
            page_bytes=self.pool.page_bytes,
            max_pages_per_handle=self.spec.max_pages_per_handle,
            logical_sizes=tuple(handle.size_bytes for handle in handles),
            capacity_bytes=self.pool.capacity_bytes,
        )
        leases: list[PageReadLease] = []
        graph = None
        try:
            self._wait_last(stream)
            self._acquire(handles, stream, leases)
            with torch.cuda.stream(stream):
                warm_result = compute(descriptor)
                if not isinstance(warm_result, torch.Tensor) or warm_result.device != self.pool.device:
                    raise ValueError("Direct paged graph computation must return a tensor on the pool device.")
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    computation = compute(descriptor)
                finally:
                    graph.capture_end()
                if (not isinstance(computation, torch.Tensor)
                        or computation.device != warm_result.device
                        or computation.dtype != warm_result.dtype
                        or computation.shape != warm_result.shape):
                    raise ValueError("Captured direct paged graph computation must match its warm-up tensor.")
            result = _CapturedPages(
                self, graph, None, None, None,
                tuple(handle.size_bytes for handle in handles), computation,
                direct_descriptor=descriptor,
            )
            self._finish(stream, leases)
        except BaseException:
            if leases and not self._broken:
                try:
                    event = self._finish(stream, leases)
                except BaseException:
                    if graph is not None:
                        self._failed_graphs.append(graph)
                    raise
                if graph is not None:
                    self._retired.append((graph, event))
            elif graph is not None:
                self._failed_graphs.append(graph)
            raise
        self._capture = result
        return result

    def _check_graph(self, graph: Any, *, allow_failed: bool = False) -> _CapturedPages:
        if not isinstance(graph, _CapturedPages) or graph.owner is not self or graph is not self._capture or not graph.valid:
            raise ValueError("Paged graph is stale or belongs to another executor.")
        if graph.failed and not allow_failed:
            raise RuntimeError("Paged graph replay failed; invalidate the capture.")
        if graph.workspace is not None:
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
        leases = [capture.workspace_lease] if capture.workspace_lease is not None else []
        event = self._finish(stream, leases)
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


@dataclass
class _SequentialGraphCapture:
    graph: Any
    outputs: tuple[Any, ...]
    inputs: tuple[Any, ...]
    input_signatures: tuple[tuple[Any, ...], ...]
    callback: Callable[[], Any]
    sequence: tuple[int, ...]


class SequentialGraphStaging:
    """Record sequential pinned-source transfers into one leased CUDA workspace.

    Sources are private snapshots; callers must serialize source mutation with
    construction, capture and replay. Captured input tensors must be supplied in
    ``inputs`` and updated on the owning stream before replay, or preceded by a
    recorded producer event. Capture and replay must be called on that stream.
    Each stage's consumer must enqueue all field reads on the owning stream and
    must not retain workspace views for use after that consumer returns.
    Independent output copies belong to that stream unless an output stream is
    supplied, in which case it is explicitly ordered and registered for use.
    A source change or epoch change requires a new capture owner. Shared-layout
    captures use the same pinned sources and workspace only up to the explicit
    ``max_captures`` bound, with every replay serialized on the owning stream.
    Variable source layouts require an explicit opt-in and share a slot sized for
    the largest layout; identical layouts share the same device tensor views.
    """

    @staticmethod
    def _layout(tensors: tuple[Any, ...]) -> tuple[tuple[int, ...], int]:
        offsets, size = [], 0
        for tensor in tensors:
            alignment = tensor.element_size()
            size = ((size + alignment - 1) // alignment) * alignment
            offsets.append(size)
            size += tensor.numel() * alignment
        return tuple(offsets), size

    @staticmethod
    def _source_signature(tensor: Any) -> tuple[Any, ...]:
        return (id(tensor), tensor.data_ptr(), tensor._version, tensor.dtype,
                tuple(tensor.shape), tuple(tensor.stride()), tensor.device)

    @staticmethod
    def _input_signature(tensor: Any) -> tuple[Any, ...]:
        return (id(tensor), tensor.data_ptr(), tensor.dtype, tuple(tensor.shape),
                tuple(tensor.stride()), tensor.device)

    def __init__(
        self, pool: UnifiedPagedPool, sources: tuple[tuple[Any, ...], ...], *,
        stream: Any, source_epoch: int, max_pinned_bytes: int,
        validate_sources: Callable[[], None] | None = None,
        max_captures: int = 1, variable_layouts: bool = False,
    ) -> None:
        import torch

        if pool.device.type != "cuda":
            raise ValueError("Sequential graph staging requires a CUDA pool.")
        if (getattr(stream, "device", None) != pool.device
                or stream.cuda_stream == torch.cuda.default_stream(pool.device).cuda_stream):
            raise ValueError("Sequential graph staging requires a non-default stream on the pool device.")
        if type(source_epoch) is not int or source_epoch < 0:
            raise ValueError("The source epoch must be a non-negative integer.")
        if type(max_pinned_bytes) is not int or max_pinned_bytes <= 0:
            raise ValueError("The pinned source budget must be positive.")
        if type(max_captures) is not int or max_captures < 1:
            raise ValueError("The sequential graph capture bound must be a positive integer.")
        if type(variable_layouts) is not bool:
            raise ValueError("Variable graph layouts must be explicitly enabled or disabled.")
        if not isinstance(sources, tuple) or not sources or not isinstance(sources[0], tuple) or not sources[0]:
            raise ValueError("Sequential graph staging requires nonempty source tuples.")
        for source in sources:
            if not isinstance(source, tuple) or not source:
                raise ValueError("Sequential graph staging requires nonempty source tuples.")
            if not variable_layouts and len(source) != len(sources[0]):
                raise ValueError("Sequential graph sources must have matching fields.")
            for index, value in enumerate(source):
                if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                        or not value.is_contiguous() or value.requires_grad or value.numel() == 0
                        or value.is_inference()):
                    raise ValueError("Graph sources must be nonempty frozen, versioned contiguous CPU tensors.")
                if not variable_layouts:
                    reference = sources[0][index]
                    if value.dtype != reference.dtype or value.shape != reference.shape:
                        raise ValueError("Sequential graph source field layouts must match.")
                if pool.page_bytes % value.element_size():
                    raise ValueError("Pool pages must preserve packed field alignment.")

        expected = sum(t.numel() * t.element_size() for source in sources for t in source)
        if expected > max_pinned_bytes:
            raise MemoryError("Pinned graph sources exceed the host byte limit.")
        signatures = tuple(tuple(self._source_signature(t) for t in source) for source in sources)
        pinned = []
        for source, signature in zip(sources, signatures, strict=True):
            fields = []
            for value, identity in zip(source, signature, strict=True):
                snapshot = torch.empty_like(value, device="cpu", pin_memory=True)
                snapshot.copy_(value)
                if self._source_signature(value) != identity:
                    raise RuntimeError("A graph source changed while it was being copied.")
                fields.append(snapshot)
            pinned.append(tuple(fields))
        pinned = tuple(pinned)
        host_bytes = sum(t.untyped_storage().nbytes() for source in pinned for t in source)
        if host_bytes > max_pinned_bytes:
            raise MemoryError("Pinned graph source storage exceeds the host byte limit.")

        layouts = tuple(self._layout(source) for source in sources)
        logical_bytes = max(size for _offsets, size in layouts)
        workspace, _ = pool.request_contiguous_workspace(("sequential-graph", uuid4().hex), logical_bytes)
        try:
            lease = pool.acquire_workspace(workspace)
            start = workspace.pages[0]
            storage = pool._storage[start:start + len(workspace.pages)].reshape(-1)
            views_by_layout = {}
            device_bytes, device_fields = [], []
            for source, (offsets, _size) in zip(sources, layouts, strict=True):
                layout_key = tuple((offset, value.dtype, tuple(value.shape))
                                   for offset, value in zip(offsets, source, strict=True))
                if layout_key not in views_by_layout:
                    raw = tuple(storage.narrow(0, offset, value.numel() * value.element_size())
                                for offset, value in zip(offsets, source, strict=True))
                    views = tuple(field.view(value.dtype).reshape(value.shape)
                                  for field, value in zip(raw, source, strict=True))
                    views_by_layout[layout_key] = (raw, views)
                raw, views = views_by_layout[layout_key]
                device_bytes.append(raw)
                device_fields.append(views)
            device_bytes, device_fields = tuple(device_bytes), tuple(device_fields)
            pinned_bytes = tuple(tuple(t.reshape(-1).view(torch.uint8) for t in source) for source in pinned)
        except BaseException:
            if "lease" in locals():
                event = torch.cuda.Event()
                event.record(stream)
                lease.release(event)
                event.synchronize()
                pool.reap()
            pool.invalidate(workspace)
            raise

        self.pool, self._stream, self._epoch = pool, stream, source_epoch
        self.max_pinned_bytes, self.max_captures = max_pinned_bytes, max_captures
        self._sources, self._signatures = sources, signatures
        self._pinned, self._pinned_bytes = pinned, pinned_bytes
        self._device_bytes, self._device_fields = device_bytes, device_fields
        self._workspace, self._lease = workspace, lease
        self._validate_extra = validate_sources
        self.host_bytes = host_bytes
        self.device_bytes = len(workspace.pages) * pool.page_bytes
        self.logical_device_bytes = logical_bytes
        self._captures: list[_SequentialGraphCapture] = []
        self._graph = self._outputs = self._inputs = self._input_signatures = None
        self._callback = self._last_use = self._release_event = None
        self._phase: str | None = None
        self._thread: int | None = None
        self._sequence: list[int] = []
        self._in_consumer = False
        self._failed = self._closed = False
        self._lock = RLock()

    def _check_sources(self, epoch: int) -> None:
        if type(epoch) is not int or epoch != self._epoch:
            raise ValueError("Graph source epoch changed; create a new staging owner.")
        if any(self._source_signature(t) != identity
               for source, identities in zip(self._sources, self._signatures, strict=True)
               for t, identity in zip(source, identities, strict=True)):
            raise RuntimeError("A graph source changed; create a new staging owner.")
        if self._validate_extra is not None:
            self._validate_extra()

    def _check_inputs(self, capture: _SequentialGraphCapture) -> None:
        if any(self._input_signature(t) != identity
               for t, identity in zip(capture.inputs, capture.input_signatures, strict=True)):
            raise RuntimeError("A captured graph input changed storage or layout.")

    def _check_current_stream(self) -> None:
        import torch

        if torch.cuda.current_stream(self.pool.device).cuda_stream != self._stream.cuda_stream:
            raise RuntimeError("Capture and replay must be called on the owning CUDA stream.")

    @property
    def completion_event(self) -> Any:
        """Recorded owner-stream fence to wait on before reusing graph inputs."""
        if self._closed or self._failed or self._last_use is None:
            raise RuntimeError("No completed graph submission is available to order against.")
        return self._last_use

    def _wait_input(self, input_ready: Any | None) -> None:
        import torch

        if input_ready is not None:
            if not isinstance(input_ready, torch.cuda.Event) or input_ready.device != self.pool.device:
                raise ValueError("Input readiness requires a recorded event on the pool device.")
            self._stream.wait_event(input_ready)

    def stage(self, index: int, consume: Callable[[tuple[Any, ...]], Any]) -> Any:
        """Copy one source and immediately enqueue its same-stream consumer."""
        import torch

        if self._phase not in {"warm", "capture"} or self._thread != get_ident():
            raise RuntimeError("Graph staging is only available to the active capture callback.")
        current = torch.cuda.current_stream(self.pool.device)
        if current.cuda_stream != self._stream.cuda_stream:
            raise RuntimeError("Graph staging and its consumers must use the owning stream.")
        if torch.cuda.is_current_stream_capturing() != (self._phase == "capture"):
            raise RuntimeError("Graph staging capture state changed unexpectedly.")
        if type(index) is not int or not 0 <= index < len(self._pinned):
            raise IndexError("Graph staging source index is out of range.")
        if not callable(consume) or self._in_consumer:
            raise RuntimeError("Graph stage consumers must be callable and cannot stage recursively.")
        self._sequence.append(index)
        for destination, source in zip(self._device_bytes[index], self._pinned_bytes[index], strict=True):
            destination.copy_(source, non_blocking=True)
        self._in_consumer = True
        try:
            result = consume(self._device_fields[index])
            if torch.cuda.current_stream(self.pool.device).cuda_stream != self._stream.cuda_stream:
                raise RuntimeError("A graph stage consumer changed the owning stream.")
            outputs = result if isinstance(result, tuple) else (result,)
            if not outputs or any(
                not isinstance(value, torch.Tensor) or value.device != self.pool.device
                or value.untyped_storage().data_ptr() == self.pool._storage.untyped_storage().data_ptr()
                for value in outputs
            ):
                raise ValueError("A graph stage consumer must return device tensors outside the staging pool.")
            return result
        finally:
            self._in_consumer = False

    def capture(
        self, compute: Callable[[], Any], *, inputs: tuple[Any, ...], source_epoch: int,
        input_ready: Any | None = None,
    ) -> None:
        """Warm and capture the sole unshared layout on the owning stream."""
        if self._closed or self._failed or self._captures:
            raise RuntimeError("Graph staging is closed, failed, or already captured.")
        self.capture_shared(compute, inputs=inputs, source_epoch=source_epoch,
                            input_ready=input_ready)

    def capture_shared(
        self, compute: Callable[[], Any], *, inputs: tuple[Any, ...], source_epoch: int,
        input_ready: Any | None = None,
    ) -> int:
        """Warm and capture one layout sharing this owner's bounded staging memory."""
        import torch

        with self._lock:
            if self._phase is not None:
                raise RuntimeError("Graph capture cannot be entered recursively.")
            if self._closed or self._failed:
                raise RuntimeError("Graph staging is closed or failed.")
            if len(self._captures) >= self.max_captures:
                raise MemoryError("Sequential graph captures exceed the configured bound.")
            self._check_current_stream()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Create the sequential capture outside another CUDA capture.")
            if torch.is_grad_enabled():
                raise ValueError("Sequential graph staging requires no-grad execution.")
            if not callable(compute) or not isinstance(inputs, tuple) or any(
                not isinstance(t, torch.Tensor) or t.device != self.pool.device for t in inputs
            ):
                raise ValueError("Captured inputs must be a tuple of tensors on the pool device.")
            self._check_sources(source_epoch)
            input_signatures = tuple(self._input_signature(t) for t in inputs)
            try:
                self._wait_input(input_ready)
                self._thread, self._phase = get_ident(), "warm"
                self._sequence.clear()
                with torch.cuda.stream(self._stream):
                    warm = compute()
                sequence = tuple(self._sequence)
                if not sequence:
                    raise ValueError("The graph callback must stage at least one source.")
                if (not isinstance(warm, tuple) or not warm or any(
                    not isinstance(t, torch.Tensor) or t.device != self.pool.device for t in warm
                )):
                    raise ValueError("The graph callback must return a nonempty tuple of device tensors.")
                self._phase = None
                self._check_sources(source_epoch)
                if any(self._input_signature(t) != identity
                       for t, identity in zip(inputs, input_signatures, strict=True)):
                    raise RuntimeError("A captured graph input changed storage or layout.")
                self._stream.synchronize()
                self._sequence.clear()
                graph = torch.cuda.CUDAGraph()
                self._phase = "capture"
                with torch.cuda.graph(graph, stream=self._stream):
                    outputs = compute()
                if (tuple(self._sequence) != sequence or not isinstance(outputs, tuple)
                        or len(outputs) != len(warm) or any(
                            not isinstance(t, torch.Tensor) or t.device != ref.device
                            or t.dtype != ref.dtype or t.shape != ref.shape
                            for t, ref in zip(outputs, warm, strict=True)
                        )):
                    raise ValueError("Captured graph execution must match its warm-up sequence and outputs.")
                if any(t.untyped_storage().data_ptr() == self.pool._storage.untyped_storage().data_ptr()
                       for t in outputs):
                    raise ValueError("Captured outputs must not alias the staging pool storage.")
                self._phase = None
                self._check_sources(source_epoch)
                if any(self._input_signature(t) != identity
                       for t, identity in zip(inputs, input_signatures, strict=True)):
                    raise RuntimeError("A captured graph input changed storage or layout.")
                capture = _SequentialGraphCapture(
                    graph, outputs, inputs, input_signatures, compute, sequence,
                )
                last_use = torch.cuda.Event()
                last_use.record(self._stream)
                self._captures.append(capture)
                if len(self._captures) == 1:
                    self._graph, self._outputs = graph, outputs
                    self._inputs, self._input_signatures = inputs, input_signatures
                    self._callback = compute
                self._last_use = last_use
                return len(self._captures) - 1
            except BaseException:
                self._failed = True
                raise
            finally:
                self._phase, self._thread = None, None

    def replay(
        self, *, source_epoch: int, input_ready: Any | None = None, output_stream: Any | None = None,
        capture_index: int | None = None,
    ) -> tuple[Any, ...]:
        """Replay on the owning stream, ordering an optional producer and consumer."""
        import torch

        with self._lock:
            if self._phase is not None:
                raise RuntimeError("Graph replay cannot be entered during capture.")
            if self._closed or self._failed or not self._captures:
                raise RuntimeError("Sequential graph staging has no usable capture.")
            if capture_index is None:
                if len(self._captures) != 1:
                    raise ValueError("Shared sequential graph replay requires an explicit capture index.")
                capture_index = 0
            if type(capture_index) is not int or not 0 <= capture_index < len(self._captures):
                raise ValueError("Sequential graph capture index is out of range.")
            capture = self._captures[capture_index]
            self._check_current_stream()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Replay must be submitted outside another CUDA capture.")
            if torch.is_grad_enabled():
                raise ValueError("Sequential graph staging requires no-grad execution.")
            if output_stream is not None and getattr(output_stream, "device", None) != self.pool.device:
                raise ValueError("The output stream must belong to the pool device.")
            self._check_sources(source_epoch)
            self._check_inputs(capture)
            try:
                self._wait_input(input_ready)
                with torch.cuda.stream(self._stream):
                    capture.graph.replay()
                    result = tuple(value.clone() for value in capture.outputs)
                    self._last_use = torch.cuda.Event()
                    self._last_use.record(self._stream)
                if output_stream is not None:
                    output_stream.wait_event(self._last_use)
                    for value in result:
                        value.record_stream(output_stream)
                return result
            except BaseException:
                self._failed = True
                raise

    def close(self) -> None:
        """Drain submitted work before releasing the workspace and pinned snapshots."""
        import torch

        with self._lock:
            if self._phase is not None:
                raise RuntimeError("Graph staging cannot close during capture.")
            if self._closed:
                return
            # A failed record or capture can leave work without a usable event.
            # Synchronizing this stream preserves the lease if completion fails.
            self._stream.synchronize()
            self._captures.clear()
            self._graph = self._outputs = self._inputs = self._input_signatures = None
            self._callback = None
            if self._release_event is None:
                event = torch.cuda.Event()
                event.record(self._stream)
                self._lease.release(event)
                self._release_event = event
            self._release_event.synchronize()
            self.pool.reap()
            self.pool.invalidate(self._workspace)
            self._pinned = self._pinned_bytes = self._sources = None
            self._device_bytes = self._device_fields = None
            self._validate_extra = None
            self._closed = True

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


__all__ = [
    "DevicePagedGraphExecutor", "DirectPageCaptureDescriptor", "GraphPageSpec",
    "PagedGraphExecutor", "PagedGraphOutput", "TemporalPagedReference",
    "require_paged_graph_executor",
]
