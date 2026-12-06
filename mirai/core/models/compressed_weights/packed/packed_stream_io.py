"""Platform I/O and request-planning helpers for packed disk streaming."""

from __future__ import annotations

import ctypes
import errno
import io
import mmap
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class MiraiUringReadOp(ctypes.Structure):
    _fields_ = [
        ("fd", ctypes.c_int),
        ("length", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
        ("buffer", ctypes.c_void_p),
        ("result", ctypes.c_int32),
        ("ioprio", ctypes.c_uint16),
        ("slot_index", ctypes.c_uint16),
    ]


class PackedShardReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.file, self.noatime = open_read_only(path)
        self.lock = threading.Lock()
        self.random_advice = advise_random(self.file.fileno())
        self._count_lock = threading.Lock()
        self.read_bytes = 0

    def _record_read(self, count: int) -> None:
        lock = getattr(self, "_count_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._count_lock = lock
        with lock:
            self.read_bytes = getattr(self, "read_bytes", 0) + max(0, int(count))

    def readinto(self, buffer: memoryview, offset: int) -> None:
        target = buffer.cast("B")
        if hasattr(os, "preadv"):
            position = 0
            while position < len(target):
                count = os.preadv(
                    self.file.fileno(), [target[position:]], int(offset) + position
                )
                self._record_read(count)
                if count <= 0:
                    raise EOFError(
                        f"Packed tensor read ended at {position} of {len(target)} bytes."
                    )
                position += int(count)
            return
        with self.lock:
            self.file.seek(int(offset))
            position = 0
            while position < len(target):
                count = self.file.readinto(target[position:])
                self._record_read(count or 0)
                if count is None or count <= 0:
                    raise EOFError(
                        f"Packed tensor read ended at {position} of {len(target)} bytes."
                    )
                position += int(count)

    def readinto_batch(
        self, requests: Sequence[tuple[memoryview, int]], *, priority: str = "high"
    ) -> list[int]:
        if priority not in {"high", "low"}:
            raise ValueError("Packed batch read priority must be 'high' or 'low'.")
        physical: list[int] = []
        for buffer, offset in requests:
            result = self.readinto(buffer, offset)
            physical.append(len(buffer.cast("B")) if result is None else int(result))
        return physical

    def close(self) -> None:
        self.file.close()

    def evict_file_cache(self) -> bool:
        advise = getattr(os, "posix_fadvise", None)
        advice = getattr(os, "POSIX_FADV_DONTNEED", None)
        if advise is None or advice is None:
            return False
        advise(self.file.fileno(), 0, 0, advice)
        return True


class DirectPackedShardReader:
    """Linux O_DIRECT reader using aligned anonymous memory for each read."""

    noatime = False
    random_advice = False

    def __init__(self, path: Path) -> None:
        from .packed_storage_alignment import read_safetensors_storage_alignment

        if sys.platform != "linux" or not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
            raise RuntimeError("Packed direct_io requires Linux with O_DIRECT and preadv.")
        self.alignment = read_safetensors_storage_alignment(path)
        self.metadata_read_bytes = self.alignment.metadata_read_bytes
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self._count_lock = threading.Lock()
        self.read_bytes = 0

    def _record_read(self, count: int) -> None:
        lock = getattr(self, "_count_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._count_lock = lock
        with lock:
            self.read_bytes = getattr(self, "read_bytes", 0) + max(0, int(count))

    def readinto(self, buffer: memoryview, offset: int) -> int:
        from .packed_storage_alignment import plan_aligned_read

        target = buffer.cast("B")
        if not len(target):
            return 0
        window = plan_aligned_read(
            offset=offset, nbytes=len(target), file_size=self.alignment.file_size,
            alignment_bytes=self.alignment.alignment_bytes,
        )
        with mmap.mmap(-1, window.read_bytes) as scratch, memoryview(scratch) as aligned:
            count = self._read_aligned(aligned, window.file_offset)
            self._record_read(count)
            if count != window.read_bytes:
                raise EOFError(f"Packed O_DIRECT read returned {count} of {window.read_bytes} bytes.")
            start = window.payload_offset
            target[:] = aligned[start:start + len(target)]
        return window.read_bytes

    def readinto_batch(
        self, requests: Sequence[tuple[memoryview, int]], *, priority: str = "high"
    ) -> list[int]:
        if priority not in {"high", "low"}:
            raise ValueError("Packed batch read priority must be 'high' or 'low'.")
        return [int(self.readinto(buffer, offset)) for buffer, offset in requests]

    def _read_aligned(self, buffer: memoryview, offset: int) -> int:
        return os.preadv(self.fd, [buffer], offset)

    def close(self) -> None:
        os.close(self.fd)

    def evict_file_cache(self) -> bool:
        return False


class IoUringPackedShardReader(DirectPackedShardReader):
    _FIXED_BYTES = 2 * 1024 * 1024
    _FIXED_MODES = {"fixed", "fixed_sqpoll", "fixed_sqpoll_hugepages"}
    _BATCH_MODES = {"batch", "batch_sqpoll", "batch_sqpoll_hugepages"}
    _MODES = {"legacy", *_FIXED_MODES, *_BATCH_MODES}

    @property
    def fixed_buffer_bytes(self) -> int:
        return self._registered_buffer_bytes

    @property
    def queue_depth(self) -> int:
        return self._queue_depth

    def __init__(self, path: Path, *, shared: IoUringPackedShardReader | None = None) -> None:
        super().__init__(path)
        try:
            self._owns_ring = shared is None
            if shared is not None:
                for name in (
                    "_bridge", "_handle", "_ring_lock", "_fixed", "mode", "_queue_depth",
                    "_fixed_slots", "_fixed_slot_bytes", "_registered_buffer_bytes", "_batch_available",
                ):
                    setattr(self, name, getattr(shared, name))
                self._batch_ops = 0
                self._batch_waves = 0
                return
            library = os.environ.get("MIRAI_PACKED_IO_URING_LIBRARY")
            if not library:
                raise RuntimeError("Set MIRAI_PACKED_IO_URING_LIBRARY to the compiled liburing bridge path.")
            self.mode = os.environ.get("MIRAI_PACKED_IO_URING_MODE", "legacy")
            if self.mode not in self._MODES:
                raise ValueError(f"Unsupported MIRAI_PACKED_IO_URING_MODE {self.mode!r}.")
            depth = int(os.environ.get("MIRAI_PACKED_IO_URING_DEPTH", "64"))
            if not 2 <= depth <= 256:
                raise ValueError("MIRAI_PACKED_IO_URING_DEPTH must be between 2 and 256.")
            self._bridge = ctypes.CDLL(library)
            self._bridge.mirai_uring_open.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            self._bridge.mirai_uring_open.restype = ctypes.c_int
            self._bridge.mirai_uring_read.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64,
            ]
            self._bridge.mirai_uring_read.restype = ctypes.c_int
            self._bridge.mirai_uring_close.argtypes = [ctypes.c_void_p]
            self._bridge.mirai_uring_close.restype = None
            self._handle = ctypes.c_void_p()
            self._ring_lock = threading.Lock()
            self._fixed = None
            self._fixed_slots = 0
            self._fixed_slot_bytes = 0
            self._registered_buffer_bytes = 0
            self._batch_ops = 0
            self._batch_waves = 0
            self._batch_available = all(
                hasattr(self._bridge, name)
                for name in (
                    "mirai_uring_open_batched", "mirai_uring_fixed_slot",
                    "mirai_uring_queue_depth", "mirai_uring_read_batch",
                )
            )
            if self.mode == "legacy":
                result = self._bridge.mirai_uring_open(ctypes.byref(self._handle))
                self._queue_depth = 2
            elif self.mode in self._FIXED_MODES:
                result = self._open_legacy_fixed()
                self._queue_depth = 2
            else:
                result = self._open_batched(depth)
            if result < 0:
                raise OSError(-result, f"io_uring {self.mode} initialization failed: {os.strerror(-result)}")
        except BaseException:
            if self._owns_ring and getattr(self, "_handle", None):
                self._bridge.mirai_uring_close(self._handle)
            super().close()
            raise

    def _open_legacy_fixed(self) -> int:
        try:
            open_fixed = self._bridge.mirai_uring_open_fixed
            fixed_buffer = self._bridge.mirai_uring_fixed_buffer
            read_fixed = self._bridge.mirai_uring_read_fixed
        except AttributeError as exc:
            raise RuntimeError("Fixed io_uring mode requires a bridge with registered-buffer support.") from exc
        open_fixed.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
        open_fixed.restype = ctypes.c_int
        fixed_buffer.argtypes = [ctypes.c_void_p]
        fixed_buffer.restype = ctypes.c_void_p
        read_fixed.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64]
        read_fixed.restype = ctypes.c_int
        result = open_fixed(
            ctypes.byref(self._handle), self.mode != "fixed",
            self.mode == "fixed_sqpoll_hugepages",
        )
        if result == 0:
            address = fixed_buffer(self._handle)
            if not address:
                raise RuntimeError("io_uring bridge returned no registered buffer.")
            self._fixed = (ctypes.c_ubyte * self._FIXED_BYTES).from_address(address)
            self._registered_buffer_bytes = self._FIXED_BYTES
        return result

    def _open_batched(self, depth: int) -> int:
        if not self._batch_available:
            raise RuntimeError("Batched io_uring mode requires a bridge with batch-wave support.")
        open_batched = self._bridge.mirai_uring_open_batched
        fixed_slot = self._bridge.mirai_uring_fixed_slot
        queue_depth = self._bridge.mirai_uring_queue_depth
        read_batch = self._bridge.mirai_uring_read_batch
        open_batched.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32,
        ]
        open_batched.restype = ctypes.c_int
        fixed_slot.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        fixed_slot.restype = ctypes.c_void_p
        queue_depth.argtypes = [ctypes.c_void_p]
        queue_depth.restype = ctypes.c_uint32
        read_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MiraiUringReadOp),
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        read_batch.restype = ctypes.c_int
        sqpoll = self.mode != "batch"
        hugepages = self.mode == "batch_sqpoll_hugepages"
        result = open_batched(
            ctypes.byref(self._handle), depth, sqpoll, hugepages, depth, self._FIXED_BYTES,
        )
        if result == 0:
            self._queue_depth = int(queue_depth(self._handle))
            self._fixed_slots = self._queue_depth
            self._fixed_slot_bytes = self._FIXED_BYTES
            self._registered_buffer_bytes = self._fixed_slots * self._fixed_slot_bytes
            return 0
        if result == -errno.ENOMEM and not hugepages:
            # Default Linux RLIMIT_MEMLOCK (often 8 MiB) cannot register depth * 2 MiB
            # fixed buffers; fall back to unregistered batched reads at full queue depth.
            result = open_batched(
                ctypes.byref(self._handle), depth, sqpoll, 0, 0, 0,
            )
            if result == 0:
                self._queue_depth = int(queue_depth(self._handle))
                self._fixed_slots = 0
                self._fixed_slot_bytes = 0
                self._registered_buffer_bytes = 0
                return 0
        self._queue_depth = depth
        return result

    def readinto(self, buffer: memoryview, offset: int) -> int:
        if self._fixed is None:
            return super().readinto(buffer, offset)
        from .packed_storage_alignment import plan_aligned_read

        target = buffer.cast("B")
        if not len(target):
            return 0
        window = plan_aligned_read(
            offset=offset, nbytes=len(target), file_size=self.alignment.file_size,
            alignment_bytes=self.alignment.alignment_bytes,
        )
        with self._ring_lock, memoryview(self._fixed).cast("B") as fixed:
            payload_start = window.payload_offset
            payload_end = payload_start + len(target)
            for start in range(0, window.read_bytes, self._FIXED_BYTES):
                length = min(self._FIXED_BYTES, window.read_bytes - start)
                count = self._bridge.mirai_uring_read_fixed(
                    self._handle, self.fd, length, window.file_offset + start,
                )
                self._record_read(count)
                if count < 0:
                    raise OSError(-count, f"io_uring fixed read failed: {os.strerror(-count)}")
                if count != length:
                    raise EOFError(f"Packed io_uring fixed read returned {count} of {length} bytes.")
                first = max(start, payload_start)
                last = min(start + length, payload_end)
                target[first - payload_start:last - payload_start] = fixed[first - start:last - start]
        return window.read_bytes

    def readinto_batch(
        self, requests: Sequence[tuple[memoryview, int]], *, priority: str = "high"
    ) -> list[int]:
        if priority not in {"high", "low"}:
            raise ValueError("Packed batch read priority must be 'high' or 'low'.")
        if self.mode not in self._BATCH_MODES or not self._batch_available:
            return super().readinto_batch(requests, priority=priority)
        from .packed_storage_alignment import plan_aligned_read

        targets = [buffer.cast("B") for buffer, _offset in requests]
        if not targets:
            return []
        windows = [
            plan_aligned_read(
                offset=int(offset), nbytes=len(target), file_size=self.alignment.file_size,
                alignment_bytes=self.alignment.alignment_bytes,
            )
            for target, (_buffer, offset) in zip(targets, requests, strict=True)
        ]
        count = len(windows)
        for target in targets:
            if not len(target):
                raise ValueError("Packed batch reads require non-empty destination buffers.")
        use_fixed = bool(
            self._fixed_slots and all(window.read_bytes <= self._fixed_slot_bytes for window in windows)
        )
        # Use best-effort class (2) for both paths with distinct levels (0 vs 7)
        # so unprivileged Linux processes never hit EPERM from CAP_SYS_NICE RT checks.
        ioprio = (2 << 13) | (0 if priority == "high" else 7)
        wave_limit = max(
            1,
            min(self._queue_depth, self._fixed_slots) if use_fixed else self._queue_depth,
        )
        physical: list[int] = []
        waves_executed = 0
        for wave_start in range(0, count, wave_limit):
            wave_targets = targets[wave_start:wave_start + wave_limit]
            wave_windows = windows[wave_start:wave_start + wave_limit]
            wave_count = len(wave_windows)
            scratches: list[mmap.mmap] = []
            scratch_addresses: list[int] = []
            ops = (MiraiUringReadOp * wave_count)()
            try:
                for index, window in enumerate(wave_windows):
                    if use_fixed:
                        slot_index = index
                        address = int(self._bridge.mirai_uring_fixed_slot(self._handle, slot_index))
                        if not address:
                            raise RuntimeError("io_uring bridge returned no registered batch slot.")
                    else:
                        scratch = mmap.mmap(-1, window.read_bytes)
                        scratches.append(scratch)
                        address = ctypes.addressof(ctypes.c_char.from_buffer(scratch))
                        scratch_addresses.append(address)
                        slot_index = 0
                    ops[index].fd = self.fd
                    ops[index].length = window.read_bytes
                    ops[index].offset = window.file_offset
                    ops[index].buffer = address
                    ops[index].result = 0
                    ops[index].ioprio = ioprio
                    ops[index].slot_index = slot_index
                # Hold _ring_lock across both read_batch and fixed-slot copyout so
                # concurrent threads sharing the ring cannot overwrite fixed slots.
                with self._ring_lock:
                    result = self._bridge.mirai_uring_read_batch(
                        self._handle, ops, wave_count, int(use_fixed)
                    )
                    if result < 0:
                        raise OSError(-result, f"io_uring batch read failed: {os.strerror(-result)}")
                    for index, (target, window) in enumerate(zip(wave_targets, wave_windows, strict=True)):
                        read = int(ops[index].result)
                        if read < 0:
                            raise OSError(-read, f"io_uring batch read failed: {os.strerror(-read)}")
                        if read != window.read_bytes:
                            raise EOFError(
                                f"Packed io_uring batch read returned {read} of {window.read_bytes} bytes."
                            )
                        source_address = (
                            int(ops[index].buffer) + window.payload_offset
                            if use_fixed
                            else scratch_addresses[index] + window.payload_offset
                        )
                        destination_address = ctypes.addressof(ctypes.c_char.from_buffer(target))
                        ctypes.memmove(destination_address, source_address, len(target))
                        self._record_read(read)
                        physical.append(read)
                waves_executed += 1
            finally:
                for scratch in scratches:
                    scratch.close()
        self._batch_ops += count
        self._batch_waves += waves_executed
        return physical

    def _read_aligned(self, buffer: memoryview, offset: int) -> int:
        with self._ring_lock:
            address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
            result = self._bridge.mirai_uring_read(self._handle, self.fd, address, len(buffer), offset)
        if result < 0:
            raise OSError(-result, f"io_uring read failed: {os.strerror(-result)}")
        return result

    def close(self) -> None:
        with self._ring_lock:
            if self._owns_ring:
                self._bridge.mirai_uring_close(self._handle)
            super().close()


def pin_budget_bytes() -> int:
    try:
        from mirai.core.training.residency.memory_safety import current_memory_safety_policy

        gib = float(current_memory_safety_policy().max_pinned_host_gib)
    except Exception:  # pragma: no cover
        return 0
    return max(0, int(gib * (1024**3)))


def open_read_only(path: Path) -> tuple[io.FileIO, bool]:
    """Open a shard without access-time writes when the platform permits it."""

    base_flags = os.O_RDONLY | int(getattr(os, "O_BINARY", 0))
    close_on_exec = int(getattr(os, "O_CLOEXEC", 0))
    noatime = int(getattr(os, "O_NOATIME", 0))
    if noatime:
        try:
            descriptor = os.open(path, base_flags | close_on_exec | noatime)
            return io.FileIO(descriptor, mode="rb", closefd=True), True
        except OSError as exc:
            fallback_errors = {
                errno.EACCES,
                errno.EINVAL,
                errno.EPERM,
                getattr(errno, "EOPNOTSUPP", errno.EINVAL),
            }
            if exc.errno not in fallback_errors:
                raise
    descriptor = os.open(path, base_flags | close_on_exec)
    return io.FileIO(descriptor, mode="rb", closefd=True), False


def advise_random(descriptor: int) -> bool:
    """Disable speculative sequential read-ahead for sparse expert access."""

    advise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_RANDOM", None)
    if advise is None or advice is None:
        return False
    try:
        advise(int(descriptor), 0, 0, int(advice))
    except OSError:
        return False
    return True


def contiguous_runs(
    indices: Sequence[int], *, max_count: int
) -> tuple[tuple[int, int], ...]:
    if not indices:
        return ()
    runs: list[tuple[int, int]] = []
    start = int(indices[0])
    previous = start
    count = 1
    for raw in indices[1:]:
        current = int(raw)
        if current == previous + 1 and count < int(max_count):
            count += 1
        else:
            runs.append((start, count))
            start = current
            count = 1
        previous = current
    runs.append((start, count))
    return tuple(runs)


def restore_order(
    requested: Sequence[int],
    unique_indices: Sequence[int],
) -> tuple[int, ...]:
    positions = {int(index): position for position, index in enumerate(unique_indices)}
    return tuple(positions[int(index)] for index in requested)


def stack_tensors(tensors: Sequence[Any]) -> Any:
    import torch

    if len(tensors) == 1:
        return tensors[0]
    return torch.cat(tuple(tensors), dim=0)
