"""Immutable module-tensor residency for adapter training."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass
class _TensorSlot:
    owner: Any
    name: str
    kind: str
    cpu_tensor: Any
    alias: bool

    def assign(self, tensor: Any) -> None:
        if self.kind == "parameter":
            parameter = self.owner._parameters[self.name]
            parameter.data = tensor
        else:
            # named_buffers() deduplicates Tensor objects, even for distinct logical slots.
            self.owner._buffers[self.name] = tensor.detach() if self.alias else tensor


_COALESCED_ALIGNMENT = 16


def _align_up(value: int, alignment: int = _COALESCED_ALIGNMENT) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def _release_host_slot(free, address, events, index, device):
    # A tensor view may outlive its pool. Explicit close drains all events
    # before clearing the list. Otherwise wait for this slot's last DMA.
    with torch.cuda.device(device):
        if events and events[index] is not None:
            events[index].synchronize()
        status = free(address)
        if status:
            raise RuntimeError(f"cuMemFreeHost failed with CUDA error {status}.")


def _write_combined_slot(capacity, events, index):
    import ctypes as ct
    import weakref

    device = torch.cuda.current_device()
    # Establish the primary context even if this is the first CUDA allocation.
    torch.empty(0, device=device)
    driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
    allocate = driver.cuMemHostAlloc
    allocate.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint]
    allocate.restype = ct.c_int
    free = driver.cuMemFreeHost
    free.argtypes = [ct.c_void_p]
    free.restype = ct.c_int
    address = ct.c_void_p()
    status = allocate(ct.byref(address), capacity, 4)  # CU_MEMHOSTALLOC_WRITECOMBINED
    if status:
        raise RuntimeError(f"cuMemHostAlloc failed with CUDA error {status}.")
    try:
        owner = (ct.c_ubyte * capacity).from_address(address.value)
        release = weakref.finalize(owner, _release_host_slot, free, address, events, index, device)
    except BaseException:
        free(address)
        raise
    release.atexit = False
    return torch.frombuffer(owner, dtype=torch.uint8)


def _cuda_batch_copy():
    """Resolve the CUDA 12.8 driver ABI, including its failing-index output."""
    import ctypes as ct

    if ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        driver = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        submit = driver.cuMemcpyBatchAsync
    except (AttributeError, OSError):
        return None

    class Attributes(ct.Structure):
        _fields_ = [
            ("src_access_order", ct.c_int), ("src_location", ct.c_int * 2),
            ("dst_location", ct.c_int * 2), ("flags", ct.c_uint),
        ]

    sizes = ct.POINTER(ct.c_size_t)
    submit.restype = ct.c_int
    submit.argtypes = [sizes, sizes, sizes, ct.c_size_t, ct.POINTER(Attributes),
                       sizes, ct.c_size_t, sizes, ct.c_void_p]

    def copy(pairs, stream):
        array = ct.c_size_t * len(pairs)
        dst = array(*(target.data_ptr() for _, target in pairs))
        src = array(*(host.data_ptr() for host, _ in pairs))
        lengths = array(*(host.numel() for host, _ in pairs))
        attrs = Attributes(src_access_order=1)  # CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        first, failed = ct.c_size_t(), ct.c_size_t(-1)
        rc = submit(dst, src, lengths, len(pairs), ct.byref(attrs), ct.byref(first), 1,
                    ct.byref(failed), stream.cuda_stream)
        if rc == 801:  # CUDA_ERROR_NOT_SUPPORTED
            return False
        if rc:
            raise RuntimeError(f"cuMemcpyBatchAsync failed with CUDA error {rc} at copy {failed.value}.")
        return True

    return copy


class PinnedHostStagingPool:
    """Stage contiguous CPU tensor bytes in a bounded, reusable host ring."""

    def __init__(
        self,
        budget_bytes: int,
        *,
        slots: int | None = None,
        write_combined: bool | None = None,
        batch_copy: bool | None = None,
    ) -> None:
        if batch_copy is None:
            mode = os.environ.get("MIRAI_CUDA_BATCH_COPY", "0")
            if mode not in {"0", "1"}:
                raise ValueError("MIRAI_CUDA_BATCH_COPY must be 0 or 1.")
            use_batch_copy = mode == "1"
        else:
            use_batch_copy = bool(batch_copy)
        if slots is None:
            slots = 4 if use_batch_copy and budget_bytes >= 4 else 3
        if slots < 2 or int(budget_bytes) < slots:
            raise ValueError("Pinned staging requires at least two nonempty slots.")
        self._batch_copy = _cuda_batch_copy() if use_batch_copy else None
        self.batch_copy_requested = use_batch_copy
        self.batch_submissions = self.batched_chunks = 0
        # The CUDA host allocator can round each allocation up to a power of
        # two. Size each slot accordingly before applying the aggregate cap.
        capacity = 1 << ((int(budget_bytes) // slots).bit_length() - 1)
        if write_combined is None:
            wc = os.environ.get("MIRAI_CUDA_WRITE_COMBINED", "0")
            if wc not in {"0", "1"}:
                raise ValueError("MIRAI_CUDA_WRITE_COMBINED must be 0 or 1.")
            self.write_combined = wc == "1"
        else:
            self.write_combined = bool(write_combined)
        self._events = [None] * slots
        self._buffers = [
            _write_combined_slot(capacity, self._events, slot) if self.write_combined else
            torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=True)
            for slot in range(slots)
        ]
        self._next_slot = 0
        from .worker_affinity import worker_affinity

        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mirai-host-staging", initializer=worker_affinity("STAGING"),
        )

    @property
    def pinned_bytes(self) -> int:
        return sum(buffer.numel() for buffer in self._buffers)

    def _stage_chunk(self, index: int, source: Any) -> Any:
        event = self._events[index]
        if event is not None:
            event.synchronize()
        staged = self._buffers[index][:source.numel()]
        with torch.inference_mode():
            staged.copy_(source)
        return staged

    h2d_scope = staticmethod(nullcontext)

    @staticmethod
    def _stream_scope(stream):
        if isinstance(torch.cuda.Stream, type) and isinstance(stream, torch.cuda.Stream):
            return torch.cuda.stream(stream)
        return nullcontext()

    def read_aligned_into(self, target, read, *, alignment: int, stream: Any) -> int:
        """Fill aligned pinned slots in place, fencing each slot before its next write."""
        capacity = min(
            (buffer.numel() - (-buffer.data_ptr() % alignment)) // alignment * alignment
            for buffer in self._buffers
        )
        if capacity <= 0 or target.numel() % alignment:
            return 0
        transfers = 0
        for offset in range(0, target.numel(), capacity):
            slot = self._next_slot
            buffer = self._buffers[slot]
            size = min(capacity, target.numel() - offset)
            host = buffer.narrow(0, -buffer.data_ptr() % alignment, size)
            event = self._events[slot]
            if event is not None:
                event.synchronize()
            else:
                event = torch.cuda.Event()
            read(memoryview(host.numpy()), offset)
            try:
                with torch.cuda.stream(stream):
                    with self.h2d_scope(stream):
                        target.narrow(0, offset, size).copy_(host, non_blocking=True)
                    event.record(stream)
            except BaseException:
                stream.synchronize()
                raise
            self._events[slot] = event
            self._next_slot = (slot + 1) % len(self._buffers)
            transfers += 1
        return transfers

    def _stage_coalesced_chunk(
        self,
        index: int,
        segments: list[tuple[Any, int, int, int]],
        chunk_len: int,
    ) -> Any:
        event = self._events[index]
        if event is not None:
            event.synchronize()
        staged = self._buffers[index][:chunk_len]
        with torch.inference_mode():
            for source_bytes, src_start, dst_start, length in segments:
                staged[dst_start:dst_start + length].copy_(
                    source_bytes[src_start:src_start + length]
                )
        return staged

    def _can_batch(self, targets, stream):
        if self._batch_copy is None or not targets or not getattr(stream, "cuda_stream", 0):
            return False
        if any(t.device != stream.device or not t.is_contiguous() or t.requires_grad or t.is_conj() or t.is_neg()
               for t in targets):
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        ranges = sorted((t.data_ptr(), t.nbytes) for t in targets if t.numel())
        return all(a + n <= b for (a, n), (b, _) in zip(ranges, ranges[1:]))

    def _copy_waves(self, plans, stream):
        from itertools import islice

        def stage(slots, wave):
            return [
                (self._stage_coalesced_chunk(index, segments, target.numel()), target)
                for index, (target, segments) in zip(slots, wave, strict=True)
            ]

        # A two-slot pool can batch a pair only after fencing the previous pair.
        count = len(self._buffers)
        width = 2 if count == 2 else count // 2
        overlap = count >= 2 * width

        def submit(start):
            wave = list(islice(plans, width))
            if not wave:
                return (), None
            slots = [(start + i) % count for i in range(len(wave))]
            return slots, self._worker.submit(stage, slots, wave)

        transfers = 0
        with self._stream_scope(stream):
            slots, pending = submit(self._next_slot)
            try:
                while pending is not None:
                    pairs = pending.result()
                    next_slot = (slots[-1] + 1) % count
                    if overlap:
                        next_slots, pending = submit(next_slot)
                    with self.h2d_scope(stream):
                        submitted = False
                        if len(pairs) > 1 and self._batch_copy is not None:
                            submitted = self._batch_copy(pairs, stream)
                            if submitted:
                                for _, target in pairs:
                                    torch.autograd.graph.increment_version(target)
                                self.batch_submissions += 1
                                self.batched_chunks += len(pairs)
                            else:
                                self._batch_copy = None
                        if not submitted:
                            for host, target in pairs:
                                target.copy_(host, non_blocking=True)
                    for index in slots:
                        event = self._events[index]
                        if event is None:
                            event = torch.cuda.Event()
                        event.record(stream)
                        self._events[index] = event
                    transfers += len(slots)
                    self._next_slot = next_slot
                    if overlap:
                        slots = next_slots
                    else:
                        slots, pending = submit(next_slot)
            except BaseException:
                if pending is not None:
                    pending.exception()
                stream.synchronize()
                raise
        return transfers

    def copy_coalesced_into(
        self,
        sources: Sequence[Any],
        flat_target: Any,
        offsets: Sequence[int],
        *,
        stream: Any,
        total_bytes: int | None = None,
    ) -> int:
        """Pack multiple CPU tensors into pinned chunks and issue coalesced H2D copies.

        Returns the number of H2D chunk transfers submitted on ``stream``.
        """

        if not sources:
            return 0
        capacity = self._buffers[0].numel()
        if total_bytes is None:
            end_offsets = [
                int(offset) + int(src.numel()) * int(src.element_size())
                for src, offset in zip(sources, offsets, strict=True)
            ]
            total_bytes = max(end_offsets, default=0)
        if total_bytes <= 0:
            return 0

        # A dense slab already has the destination layout. Skip storage discovery
        # and let copy_into submit multiple capacity-sized chunks together.
        if (
            len(sources) == len(offsets) == 1 and offsets[0] == 0
            and sources[0].is_contiguous() and sources[0].device.type == "cpu"
            and sources[0].nbytes == total_bytes and flat_target.dtype == torch.uint8
            and flat_target.is_contiguous() and flat_target.numel() >= total_bytes
        ):
            self.copy_into([sources[0]], [flat_target[:total_bytes]], stream=stream)
            return (total_bytes + capacity - 1) // capacity

        source_views: list[tuple[Any, int, int]] = []
        run_first: Any = None
        run_storage: Any = None
        run_storage_ptr = 0
        run_storage_end = 0
        run_ptr = 0
        run_nbytes = 0
        run_dst_start = 0
        run_count = 0

        def flush_run() -> None:
            nonlocal run_first, run_storage, run_count
            if run_first is None:
                return
            if run_count == 1:
                view = run_first.view(-1).view(torch.uint8)
            else:
                view = run_first.new_empty(0, dtype=torch.uint8).set_(
                    run_storage, run_ptr - run_storage_ptr, (run_nbytes,), (1,)
                )
            source_views.append((view, run_dst_start, run_dst_start + run_nbytes))
            run_first = None
            run_storage = None
            run_count = 0

        for src, offset in zip(sources, offsets, strict=True):
            dst_start = offset if type(offset) is int else int(offset)
            if isinstance(src, torch.Tensor) and src.device.type == "cpu":
                nbytes = src.nbytes
                if nbytes == 0:
                    continue
                if not src.is_contiguous():
                    src = src.contiguous()
                ptr = src.data_ptr()
                if (
                    run_first is not None
                    and ptr == run_ptr + run_nbytes
                    and dst_start == run_dst_start + run_nbytes
                    and ptr + nbytes <= run_storage_end
                ):
                    run_nbytes += nbytes
                    run_count += 1
                    continue
                flush_run()
                storage = src.untyped_storage()
                storage_ptr = storage.data_ptr()
                storage_end = storage_ptr + storage.nbytes()
                run_first = src
                run_storage = storage
                run_storage_ptr = storage_ptr
                run_storage_end = storage_end
                run_ptr = ptr
                run_nbytes = nbytes
                run_dst_start = dst_start
                run_count = 1
            else:
                flush_run()
                nbytes = int(src.numel()) * int(src.element_size())
                if nbytes == 0:
                    continue
                contig = src if src.is_contiguous() else src.contiguous()
                source_views.append(
                    (contig.view(-1).view(torch.uint8), dst_start, dst_start + nbytes)
                )
        flush_run()
        if not source_views:
            return 0

        def chunk_plans():
            idx = 0
            count = len(source_views)
            for chunk_start in range(0, total_bytes, capacity):
                chunk_end = min(total_bytes, chunk_start + capacity)
                while idx < count and source_views[idx][2] <= chunk_start:
                    idx += 1
                segments: list[tuple[Any, int, int, int]] = []
                scan = idx
                while scan < count and source_views[scan][1] < chunk_end:
                    s_bytes, s_start, s_end = source_views[scan]
                    ov_start = max(chunk_start, s_start)
                    ov_end = min(chunk_end, s_end)
                    if ov_end > ov_start:
                        segments.append(
                            (s_bytes, ov_start - s_start, ov_start - chunk_start, ov_end - ov_start)
                        )
                    scan += 1
                if segments:
                    yield chunk_start, chunk_end - chunk_start, segments

        if (total_bytes > capacity and flat_target.dtype == torch.uint8 and self._can_batch([flat_target], stream)
                and all(source.device.type == "cpu" for source in sources)):
            return self._copy_waves(
                ((flat_target.narrow(0, start, length), segments) for start, length, segments in chunk_plans()),
                stream,
            )
        iterator = iter(chunk_plans())
        pending = None
        transfers = 0
        try:
            current = next(iterator, None)
            while current is not None:
                chunk_start, chunk_len, segments = current
                slot_idx = self._next_slot
                future = (
                    pending
                    if pending is not None
                    else self._worker.submit(
                        self._stage_coalesced_chunk, slot_idx, segments, chunk_len
                    )
                )
                pending = None
                staged = future.result()
                self._next_slot = (slot_idx + 1) % len(self._buffers)
                current = next(iterator, None)
                if current is not None:
                    pending = self._worker.submit(
                        self._stage_coalesced_chunk,
                        self._next_slot,
                        current[2],
                        current[1],
                    )
                with self._stream_scope(stream), self.h2d_scope(stream):
                    flat_target.narrow(0, chunk_start, chunk_len).copy_(
                        staged, non_blocking=True
                    )
                transfers += 1
                event = self._events[slot_idx]
                if event is None:
                    event = torch.cuda.Event()
                event.record(stream)
                self._events[slot_idx] = event
        except BaseException:
            if pending is not None:
                pending.exception()
            stream.synchronize()
            raise
        return transfers

    def copy_coalesced_to_device(
        self,
        sources: list[Any],
        *,
        device: Any,
        stream: Any,
    ) -> tuple[list[Any], Any]:
        """Allocate one flat device buffer and fill it with coalesced pinned H2D chunks."""

        if not sources:
            return [], None
        offsets: list[int] = []
        cursor = 0
        for src in sources:
            cursor = _align_up(cursor)
            offsets.append(cursor)
            cursor += int(src.numel()) * int(src.element_size())
        total_bytes = _align_up(cursor)
        with self._stream_scope(stream):
            flat_target = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        self.copy_coalesced_into(
            sources, flat_target, offsets, stream=stream, total_bytes=total_bytes
        )
        views = [
            flat_target.narrow(
                0, offset, int(src.numel()) * int(src.element_size())
            ).view(src.dtype).view(tuple(src.shape))
            for src, offset in zip(sources, offsets, strict=True)
        ]
        return views, flat_target

    def copy_to_device(self, sources: list[Any], *, device: Any, stream: Any) -> list[Any]:
        with self._stream_scope(stream):
            copies = [torch.empty_like(source, device=device) for source in sources]
        self.copy_into(sources, copies, stream=stream)
        return copies

    def copy_into(self, sources: list[Any], targets: list[Any], *, stream: Any) -> None:
        # The caller owns CUDA allocation and submission. A single CPU worker
        # prepares the next chunk while the transfer stream reads the previous one.
        capacity = self._buffers[0].numel()

        def chunks():
            for source, target in zip(sources, targets, strict=True):
                source_bytes = source.view(-1).view(torch.uint8)
                target_bytes = target.view(-1).view(torch.uint8)
                for start in range(0, source_bytes.numel(), capacity):
                    yield source_bytes[start:start + capacity], target_bytes[start:start + capacity]

        if self._can_batch(targets, stream) and all(
            source.device.type == "cpu" and source.nbytes == target.nbytes
            for source, target in zip(sources, targets, strict=True)
        ):
            self._copy_waves(((dst, [(src, 0, 0, src.numel())]) for src, dst in chunks()), stream)
            return
        iterator = iter(chunks())
        pending = None
        try:
            current = next(iterator, None)
            while current is not None:
                source, target = current
                index = self._next_slot
                future = pending if pending is not None else self._worker.submit(self._stage_chunk, index, source)
                pending = None
                staged = future.result()
                self._next_slot = (index + 1) % len(self._buffers)
                current = next(iterator, None)
                if current is not None:
                    pending = self._worker.submit(self._stage_chunk, self._next_slot, current[0])
                with self._stream_scope(stream), self.h2d_scope(stream):
                    target.copy_(staged, non_blocking=True)
                event = self._events[index]
                if event is None:
                    event = torch.cuda.Event()
                event.record(stream)
                self._events[index] = event
        except BaseException:
            if pending is not None:
                pending.exception()
            stream.synchronize()
            raise

    def close(self) -> None:
        self._worker.shutdown(wait=True)
        for event in self._events:
            if event is not None:
                event.synchronize()
        self._buffers.clear()
        self._events.clear()


class ImmutableModuleResidency:
    """Keep immutable tensors on CPU and materialize device copies on demand."""

    def __init__(
        self,
        module: Any,
        *,
        pin_budget_bytes: int | None = None,
        disk_path: str | Path | None = None,
        staging_pool: PinnedHostStagingPool | None = None,
        direct_mmap: bool = False,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for tensor residency.")
        self.module = module
        self._slots: list[_TensorSlot] = []
        self._device_tensors: list[Any] = []
        self._device: torch.device | None = None
        self._pin_budget_bytes = pin_budget_bytes
        self._pinned_bytes = 0
        self._direct_mmap = direct_mmap
        self._disk_path = Path(disk_path) if disk_path is not None and not direct_mmap else None
        self._staging_pool = staging_pool
        self._pinning_enabled = not direct_mmap and self._disk_path is None and staging_pool is None
        self._source_slots: list[int] = []
        self._source_indices: list[int] = []
        by_view = {}

        def view_key(tensor):
            return (
                tensor.device, tensor.data_ptr(), tensor.storage_offset(), tensor.shape,
                tensor.stride(), tensor.dtype, tensor.is_conj(), tensor.is_neg(),
            )

        def bind(owner, name, kind, tensor):
            # Identify the original view before pinning or making it contiguous.
            key = view_key(tensor)
            alias = key in by_view
            if not alias:
                by_view[key] = len(self._source_slots)
                self._source_slots.append(len(self._slots))
                cpu_tensor = self._stage(tensor.detach().to(device="cpu").contiguous())
            else:
                cpu_tensor = self._slots[self._source_slots[by_view[key]]].cpu_tensor
            self._source_indices.append(by_view[key])
            slot = _TensorSlot(owner, str(name), kind, cpu_tensor, alias)
            self._slots.append(slot)
            slot.assign(cpu_tensor)
            if kind == "parameter":
                # Another owner may register the same Parameter after its data was rebound.
                by_view[view_key(tensor)] = by_view[key]

        for owner in module.modules():
            for name, parameter in owner._parameters.items():
                if parameter is None or bool(parameter.requires_grad):
                    continue
                bind(owner, name, "parameter", parameter)
            for name, buffer in owner._buffers.items():
                if buffer is None or not torch.is_tensor(buffer):
                    continue
                bind(owner, name, "buffer", buffer)
        if self._disk_path is not None:
            self._bind_disk_backing()

    def _bind_disk_backing(self) -> None:
        """Atomically replace anonymous CPU staging with safetensors mappings."""

        from safetensors.torch import load_file, save_file

        path = self._disk_path
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        reuse_existing = False
        if path.is_file():
            try:
                existing = load_file(str(path), device="cpu")
                if len(existing) == len(self._slots) and all(
                    f"tensor_{index:06d}" in existing
                    and tuple(existing[f"tensor_{index:06d}"].shape) == tuple(slot.cpu_tensor.shape)
                    and existing[f"tensor_{index:06d}"].dtype == slot.cpu_tensor.dtype
                    for index, slot in enumerate(self._slots)
                ):
                    mapped = existing
                    reuse_existing = True
            except Exception:
                reuse_existing = False
        if not reuse_existing:
            temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            payload = {
                f"tensor_{index:06d}": slot.cpu_tensor.contiguous().clone()
                for index, slot in enumerate(self._slots)
            }
            try:
                save_file(payload, str(temporary))
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            mapped = load_file(str(path), device="cpu")
        # Disk keys enumerate logical slots, including aliases, in module order.
        for slot, source in zip(self._slots, self._source_indices, strict=True):
            tensor = mapped[f"tensor_{self._source_slots[source]:06d}"]
            slot.cpu_tensor = tensor
            slot.assign(tensor)

    def _stage(self, tensor: Any) -> Any:
        """Pin the CPU staging tensor when it fits the budget, else keep it pageable.

        Pinned host memory lets ``non_blocking=True`` copies overlap with compute
        on the transfer stream; pageable tensors silently fall back to a blocking
        bounce-buffer copy. Pinning degrades gracefully when the host allocator or
        the module budget is exhausted.
        """

        if self._direct_mmap:
            return tensor
        if self._staging_pool is not None:
            if tensor.is_pinned():
                return torch.empty_like(tensor, pin_memory=False).copy_(tensor)
            return tensor
        if not self._pinning_enabled:
            return tensor
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if (
            self._pin_budget_bytes is not None
            and self._pinned_bytes + nbytes > int(self._pin_budget_bytes)
        ):
            self._pinning_enabled = False
            return tensor
        try:
            pinned = tensor.pin_memory()
        except (RuntimeError, OSError):
            self._pinning_enabled = False
            return tensor
        self._pinned_bytes += nbytes
        return pinned

    @property
    def pinned_bytes(self) -> int:
        return int(self._pinned_bytes)

    @property
    def backing_store_bytes(self) -> int:
        if self._disk_path is None:
            return 0
        return int(self._disk_path.stat().st_size)

    @property
    def bytes(self) -> int:
        return sum(self._slots[i].cpu_tensor.nbytes for i in self._source_slots)

    @property
    def host_bytes(self) -> int:
        """Unique physical host-RAM backing retained by this unit (0 for disk/mmap backing)."""
        if self._disk_path is not None or self._direct_mmap:
            return 0
        seen: set[tuple[int, int]] = set()
        total = 0
        for slot in self._slots:
            storage = slot.cpu_tensor.untyped_storage()
            key = (int(storage.data_ptr()), int(storage.nbytes()))
            if key not in seen:
                seen.add(key)
                total += key[1]
        return total

    @property
    def device_bytes(self) -> int:
        """Unique physical non-CPU device memory owned by this unit."""
        if self._device is None or self._device.type == "cpu":
            return 0
        seen: set[tuple[int, int]] = set()
        total = 0
        for tensor in self._device_tensors:
            storage = tensor.untyped_storage()
            key = (int(storage.data_ptr()), int(storage.nbytes()))
            if key not in seen:
                seen.add(key)
                total += key[1]
        return total

    @property
    def device(self) -> str:
        return "cpu" if self._device is None else str(self._device)

    def _transfer_sources(self) -> tuple[list[Any], list[int]]:
        return [self._slots[i].cpu_tensor for i in self._source_slots], self._source_indices

    def load(self, device: Any, *, stream: Any | None = None) -> Any | None:
        target = torch.device(device)
        if self._device == target:
            return None
        sources, indices = self._transfer_sources()
        if target.type != "cuda" or stream is None:
            copies = [
                tensor.to(device=target, non_blocking=False)
                for tensor in sources
            ]
            for slot, index in zip(self._slots, indices, strict=True):
                slot.assign(copies[index])
            self._device_tensors = copies
            self._device = target
            return None
        with torch.cuda.stream(stream):
            backing_buffer = None
            if self._staging_pool is None:
                copies = [
                    tensor.to(device=target, non_blocking=True)
                    for tensor in sources
                ]
            elif self._direct_mmap:
                copies, backing_buffer = self._staging_pool.copy_coalesced_to_device(
                    sources, device=target, stream=stream,
                )
            else:
                copies = self._staging_pool.copy_to_device(
                    sources, device=target, stream=stream,
                )
            for slot, index in zip(self._slots, indices, strict=True):
                slot.assign(copies[index])
            event = torch.cuda.Event()
            event.record(stream)
        self._device_tensors = (
            [backing_buffer, *copies] if backing_buffer is not None else copies
        )
        self._device = target
        return event

    def record_stream(self, stream: Any) -> None:
        """Mark device copies as in-use by ``stream`` for the caching allocator.

        Device copies are allocated on the transfer stream; without this the
        allocator may reuse their memory for a later transfer-stream allocation
        as soon as ``offload`` drops the references, while the consumer stream
        is still reading the weights.
        """

        for tensor in self._device_tensors:
            tensor.record_stream(stream)

    def offload(self) -> None:
        if self._device is None:
            return
        for slot in self._slots:
            slot.assign(slot.cpu_tensor)
        self._device_tensors.clear()
        self._device = None


def move_trainable_tensors(
    module: Any,
    *,
    device: Any,
    dtype: Any | None = None,
) -> None:
    target = torch.device(device)
    for parameter in module.parameters():
        if not bool(parameter.requires_grad):
            continue
        target_dtype = (
            dtype
            if dtype is not None and bool(parameter.is_floating_point())
            else parameter.dtype
        )
        if parameter.device != target or parameter.dtype != target_dtype:
            parameter.data = parameter.data.to(device=target, dtype=target_dtype)
        if parameter.grad is not None and parameter.grad.device != target:
            parameter.grad.data = parameter.grad.data.to(device=target)


def cast_trainable_tensors(module: Any, *, dtype: Any) -> None:
    for parameter in module.parameters():
        if bool(parameter.requires_grad) and bool(parameter.is_floating_point()):
            if parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype=dtype)


def move_tensors_outside_modules(
    root: Any,
    *,
    excluded_modules: list[Any],
    device: Any,
) -> None:
    target = torch.device(device)
    excluded_ids: set[int] = set()
    for excluded in excluded_modules:
        excluded_ids.update(id(module) for module in excluded.modules())
    for module in root.modules():
        if id(module) in excluded_ids:
            continue
        for parameter in module.parameters(recurse=False):
            if parameter.device != target:
                parameter.data = parameter.data.to(device=target)
        for name, buffer in module._buffers.items():
            if buffer is not None and torch.is_tensor(buffer) and buffer.device != target:
                module._buffers[name] = buffer.to(device=target)
