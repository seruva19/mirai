"""Platform I/O and request-planning helpers for packed disk streaming."""

from __future__ import annotations

import ctypes
import errno
import io
import mmap
import os
import queue
import sys
import threading
import time
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from .packed_stream_layout import ReplicaIOPlan


IO_URING_OPT_IOPOLL = 1 << 0
IO_URING_OPT_SINGLE_ISSUER = 1 << 1
IO_URING_OPT_COOP_TASKRUN = 1 << 2
IO_URING_OPT_FLAG_BITS: dict[str, int] = {
    "iopoll": IO_URING_OPT_IOPOLL,
    "single_issuer": IO_URING_OPT_SINGLE_ISSUER,
    "coop_taskrun": IO_URING_OPT_COOP_TASKRUN,
}
_IO_URING_OPT_ALL_MASK = IO_URING_OPT_IOPOLL | IO_URING_OPT_SINGLE_ISSUER | IO_URING_OPT_COOP_TASKRUN
_IO_URING_FLAG_FALLBACK_ERRNOS = frozenset(
    code for name in ("EINVAL", "EOPNOTSUPP", "EPERM", "ENOSYS") if (code := getattr(errno, name, None)) is not None
)


def parse_io_uring_opt_flags(spec: int | str | Sequence[str] | None) -> int:
    """Parse opt-in io_uring setup flags into the C bridge bitmask."""
    if spec is None or spec == "" or spec == 0:
        return 0
    if isinstance(spec, bool):
        raise ValueError("io_uring opt_flags must be a bitmask, comma-separated string, or flag sequence.")
    if isinstance(spec, int):
        if spec < 0 or (spec & ~_IO_URING_OPT_ALL_MASK):
            raise ValueError(f"Unsupported io_uring opt_flags bitmask: {spec!r}.")
        return int(spec)
    items = [part.strip().lower() for part in spec.split(",")] if isinstance(spec, str) else [
        str(part).strip().lower() for part in spec
    ]
    mask = 0
    for item in items:
        if not item:
            continue
        bit = IO_URING_OPT_FLAG_BITS.get(item)
        if bit is None:
            allowed = ", ".join(sorted(IO_URING_OPT_FLAG_BITS))
            raise ValueError(f"Unsupported io_uring opt flag {item!r}; expected one of: {allowed}.")
        mask |= bit
    return mask


def supports_sm120_dual_register(device: Any = None) -> bool:
    """Return True when the target CUDA device is SM120+ and supports dual-registered pinned rings."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(device)
        return int(major) >= 12
    except Exception:
        return False


def allocate_aligned_uint8_tensor(nbytes: int, alignment: int = 4096) -> torch.Tensor:
    import torch

    if nbytes < 0 or alignment <= 0:
        raise ValueError("Aligned allocation requires a nonnegative size and positive alignment.")
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8, device="cpu")
    storage = torch.empty(nbytes + alignment - 1, dtype=torch.uint8, device="cpu")
    start = -storage.data_ptr() % alignment
    return storage.narrow(0, start, nbytes)


def buffer_address(buffer: memoryview) -> int:
    return ctypes.addressof(ctypes.c_ubyte.from_buffer(buffer))


def is_aligned_buffer(buffer: memoryview, alignment: int) -> bool:
    return bool(buffer.nbytes and not buffer.readonly and buffer.c_contiguous
                and buffer_address(buffer) % alignment == 0)


class _PersistentWaveArena:
    def __init__(self, alignment: int = 4096, max_bytes: int = 128 * 1024 * 1024) -> None:
        if alignment <= 0 or max_bytes <= 0:
            raise ValueError("Packed wave arena alignment and capacity must be positive.")
        self.alignment = alignment
        self.max_bytes = max_bytes
        self.lock = threading.RLock()
        self.arena_bytes = self.allocations = self.reuses = 0
        self._slab: mmap.mmap | None = None
        self._start = 0

    def _layout(self, sizes: Sequence[int]) -> tuple[list[int], int]:
        starts = []
        end = 0
        for size in sizes:
            if size < 0:
                raise ValueError("Wave buffer sizes must be nonnegative.")
            start = end + (-end % self.alignment)
            starts.append(start)
            end = start + size
        return starts, end

    def acquire(self, sizes: Sequence[int]) -> list[tuple[memoryview, int]]:
        # Callers hold the lock until the reads and copies using these views finish.
        with self.lock:
            starts, needed = self._layout(sizes)
            if needed > self.max_bytes:
                raise ValueError("Packed read wave exceeds the arena capacity.")
            if not sizes:
                return []
            if self._slab is None or needed > self.arena_bytes:
                capacity = min(self.max_bytes, max(1, needed, self.arena_bytes * 2))
                if self._slab is not None:
                    self._slab.close()
                    self._slab = None
                    self.arena_bytes = 0
                padding = 0 if mmap.PAGESIZE % self.alignment == 0 else self.alignment - 1
                slab = mmap.mmap(-1, capacity + padding)
                with memoryview(slab) as view:
                    self._start = -buffer_address(view) % self.alignment
                self._slab = slab
                self.arena_bytes = capacity
                self.allocations += 1
            else:
                self.reuses += 1
            with memoryview(self._slab) as view:
                base = buffer_address(view) + self._start
                return [
                    (view[self._start + start:self._start + start + size], base + start)
                    for start, size in zip(starts, sizes, strict=True)
                ]

    def close(self) -> None:
        with self.lock:
            if self._slab is not None:
                self._slab.close()
                self._slab = None
                self.arena_bytes = 0


class _VictimSelector:
    """Reusable index and reservation arrays, serialized by the host cache lock."""

    def __init__(self, select):
        self._select = select
        self._keys = []

    def __call__(self, candidates, reserved, protected):
        count = 0
        for key in candidates:
            if count == len(self._keys):
                capacity = max(16, 2 * count)
                self._keys.extend([None] * (capacity - count))
                self._order = (ctypes.c_uint32 * capacity)(*range(capacity))
                mask = (ctypes.c_uint8 * capacity)()
                if count:
                    ctypes.memmove(mask, self._mask, count)
                self._mask = mask
            self._keys[count] = key
            self._mask[count] = bool(reserved.get(key) or key in protected)
            count += 1
        if not count:
            return None
        index = self._select(self._order, self._mask, None, count, 0)
        if index == -1:
            return None
        if not 0 <= index < count or self._mask[index]:
            raise RuntimeError("Invalid native eviction candidate.")
        return self._keys[index]


class _IOVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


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


class _RollingOp(ctypes.Structure):
    _fields_ = [
        ("read", MiraiUringReadOp),
        ("user_data", ctypes.c_uint64),
        ("fixed_file", ctypes.c_int32),
        ("fixed_buf", ctypes.c_int32),
    ]


class _RollingReady(ctypes.Structure):
    _fields_ = [("slot", ctypes.c_uint32), ("result", ctypes.c_int32)]


class MiraiUringCqeItem(ctypes.Structure):
    _fields_ = [
        ("user_data", ctypes.c_uint64),
        ("result", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


_ROLLING_SLOT_INDEX_MASK = 0xFFFF
_ROLLING_GEN_SHIFT = 16
_ROLLING_GEN_MASK = (1 << 48) - 1
_DEFAULT_MAX_ROLLING_RING_BYTES = 4 * 1024 * 1024 * 1024


def encode_rolling_user_data(slot_index: int, generation: int) -> int:
    if not 0 <= slot_index <= _ROLLING_SLOT_INDEX_MASK:
        raise ValueError(f"Rolling slot index out of 16-bit range: {slot_index}.")
    gen = int(generation) & _ROLLING_GEN_MASK
    if gen == 0:
        gen = 1
    return (gen << _ROLLING_GEN_SHIFT) | (int(slot_index) & _ROLLING_SLOT_INDEX_MASK)


def decode_rolling_user_data(user_data: int) -> tuple[int, int]:
    slot_index = int(user_data) & _ROLLING_SLOT_INDEX_MASK
    generation = (int(user_data) >> _ROLLING_GEN_SHIFT) & _ROLLING_GEN_MASK
    return slot_index, generation


@dataclass
class _PhysicalRead:
    file_offset: int
    read_bytes: int
    parts: list[tuple[int, memoryview]]

    def copy_from(self, source: memoryview) -> None:
        for start, target in self.parts:
            target[:] = source[start:start + len(target)]


@dataclass
class _RollingSlot:
    index: int
    view: memoryview
    address: int
    in_flight: bool = False
    deadline: float = 0.0
    submitted: bool = False
    leased: bool = False
    generation: int = 0
    expected_bytes: int = 0
    payload_offset: int = 0
    payload_bytes: int = 0
    ticket: RollingReadTicket | None = None
    release_fence: Any = None


class RollingReadCancelledError(RuntimeError):
    """Raised when a queued or in-flight rolling read is cancelled."""


@dataclass
class _RegisterFilesRequest:
    fds: tuple[int, ...]
    done: threading.Event
    mapping: dict[int, int] | None = None
    error: BaseException | None = None


class RollingReadTicket:
    """Async completion handle for one slot-backed rolling io_uring read."""

    def __init__(
        self,
        ring: RollingIoUringMissRing,
        *,
        fd: int,
        offset: int,
        read_bytes: int,
        payload_offset: int,
        payload_bytes: int,
        priority: str,
        target: memoryview | _PhysicalRead | None = None,
        on_complete: Callable[[memoryview, int], None] | None = None,
    ) -> None:
        self._ring = ring
        self.fd = int(fd)
        self.offset = int(offset)
        self.read_bytes = int(read_bytes)
        self.payload_offset = int(payload_offset)
        self.payload_bytes = int(payload_bytes)
        self.priority = priority
        self.target = target
        self.on_complete = on_complete
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._settled = threading.Event()
        self._cancelled = threading.Event()
        self._state = "queued"
        self._error: BaseException | None = None
        self._result_bytes = 0
        self._slot_index: int | None = None
        self._slot_generation: int = 0
        self._payload_view: memoryview | None = None
        self._released = False
        self._early_fence: Any = None

    def cancel(self) -> None:
        self._cancelled.set()
        settle_now = False
        with self._lock:
            if not self._done.is_set():
                self._error = RollingReadCancelledError("Rolling io_uring read was cancelled.")
                self._done.set()
            if self._state == "queued":
                self._state = "cancelled"
                settle_now = True
        if settle_now:
            self._settled.set()
            self._ring._state_changed.set()

    def _claim_for_submit(self) -> bool:
        with self._lock:
            if self._state != "queued" or self._cancelled.is_set():
                self._state = "cancelled"
                self._settled.set()
                return False
            self._state = "in_flight"
            return True

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _mark_settled(self) -> None:
        self._settled.set()

    def _wait_settled(self, timeout: float | None = None) -> bool:
        return self._settled.wait(timeout=timeout)

    def _complete_ok(
        self,
        *,
        slot_index: int,
        generation: int,
        read_bytes: int,
        payload_view: memoryview | None,
    ) -> None:
        finish_fence: Any = None
        should_finish_immediately = False
        with self._lock:
            self._state = "completed"
            if self._cancelled.is_set() or self._released:
                should_finish_immediately = True
                finish_fence = self._early_fence if self._released else None
                if not self._done.is_set():
                    self._result_bytes = read_bytes
                    self._done.set()
            else:
                self._slot_index = slot_index
                self._slot_generation = generation
                self._result_bytes = read_bytes
                self._payload_view = payload_view
                self._done.set()
        try:
            if should_finish_immediately:
                if payload_view is not None:
                    try:
                        payload_view.release()
                    except ValueError:
                        pass
                self._ring._finish_slot_lease(slot_index, generation, fence=finish_fence)
        finally:
            self._settled.set()

    def _complete_err(self, error: BaseException) -> None:
        with self._lock:
            self._state = "failed"
            if self._error is None:
                self._error = error
            self._done.set()
        self._settled.set()

    def wait(self, timeout: float | None = None) -> tuple[memoryview | None, int]:
        if not self._done.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for rolling io_uring read completion.")
        with self._lock:
            err = self._error
            view = self._payload_view
            count = self._result_bytes
        if err is not None:
            raise err
        return view, count

    def release(self, fence: Any = None) -> None:
        view_to_release: memoryview | None = None
        slot_to_release: tuple[int, int] | None = None
        with self._lock:
            if self._released:
                return
            self._released = True
            self._early_fence = fence
            view_to_release = self._payload_view
            self._payload_view = None
            if self._slot_index is not None:
                slot_to_release = (self._slot_index, self._slot_generation)
                self._slot_index = None
        if view_to_release is not None:
            try:
                view_to_release.release()
            except ValueError:
                pass
        if slot_to_release is not None:
            self._ring._finish_slot_lease(slot_to_release[0], slot_to_release[1], fence=fence)


class RollingIoUringMissRing:
    """Bounded dual-registered rolling io_uring miss ring with generation tags.

    Eliminates wave-wide ring barriers by running a single submitter/reaper
    thread over a bounded ring of aligned slots registered with io_uring
    (and optionally CUDA-pinned for zero-CPU-copy NVMe -> pinned -> H2D).
    """

    _SUBMIT_LIMIT = 8
    _COMPLETION_TIMEOUT = 30.0
    _PREPARED_TIMEOUT = 1.0

    def __init__(
        self,
        *,
        bridge: Any,
        slot_count: int = 32,
        slot_bytes: int = 2 * 1024 * 1024,
        alignment: int = 4096,
        max_ring_bytes: int = _DEFAULT_MAX_ROLLING_RING_BYTES,
        sqpoll: bool = False,
        dual_register_cuda: bool = False,
        device_id: int = 0,
        dispatch: str = "python",
        opt_flags: int | str | Sequence[str] | None = 0,
    ) -> None:
        if dispatch not in {"python", "native"}:
            raise ValueError("Rolling io_uring dispatch must be python or native.")
        if slot_count < 2 or slot_count > 256:
            raise ValueError("Rolling io_uring slot_count must be between 2 and 256.")
        if slot_bytes <= 0 or alignment <= 0:
            raise ValueError("Rolling io_uring slot_bytes and alignment must be positive.")
        stride = ((int(slot_bytes) + int(alignment) - 1) // int(alignment)) * int(alignment)
        total_bytes = stride * int(slot_count)
        if total_bytes > int(max_ring_bytes):
            raise ValueError(
                f"Rolling io_uring ring bytes ({total_bytes}) exceeds bound ({max_ring_bytes})."
            )
        self._bridge = bridge
        self.device_id = int(device_id)
        self._io_affinity = None
        if os.environ.get("MIRAI_PACKED_IO_CPUS"):
            from mirai.core.training.residency.worker_affinity import worker_affinity

            self._io_affinity = worker_affinity("IO", devices=(self.device_id,))
        self.slot_count = int(slot_count)
        self.slot_bytes = int(stride)
        self.alignment = int(alignment)
        self.ring_bytes = int(total_bytes)
        self._sqpoll = bool(sqpoll)
        self._requested_opt_flags = parse_io_uring_opt_flags(opt_flags)
        self._active_opt_flags = 0
        self._opt_flags_fallback = False
        self._dual_register_requested = bool(dual_register_cuda)
        self._dual_registered_cuda = False
        self._pinned_tensor: Any = None
        self._slab: mmap.mmap | None = None
        self._slab_view: memoryview | None = None
        self._base_address = 0
        self._handle: Any = None
        self._fixed_fds: dict[int, int] = {}
        self._fd_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state_changed = threading.Event()
        self._close_lock = threading.Lock()
        self._closed = False
        self._teardown_complete = False
        self._drain_error = 0
        self._failed: BaseException | None = None
        self._pending: queue.SimpleQueue[
            RollingReadTicket | _RegisterFilesRequest | None
        ] = queue.SimpleQueue()
        self._free_slots: deque[int] = deque(range(self.slot_count))
        self._fenced_slots: deque[tuple[int, Any]] = deque()
        self._inflight_count = 0
        self._submitted_ops = 0
        self._completed_ops = 0
        self._cancelled_ops = 0
        self._stale_cqes = 0
        self._short_read_errors = 0
        self._generation_counter = 0
        self._dispatch = None
        self._dispatch_batches = 0
        self._dispatch_peak = 0
        if dispatch == "native":
            self._dispatch = getattr(bridge, "mirai_uring_dispatch", None)
            if self._dispatch is None:
                raise RuntimeError("Native rolling dispatch requires a bridge with mirai_uring_dispatch.")
            self._dispatch.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
                ctypes.POINTER(_RollingReady), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ]
            self._dispatch.restype = ctypes.c_int
            self._tags = (ctypes.c_uint64 * self.slot_count)()
            self._ready = (_RollingReady * self.slot_count)()
            self._stale = ctypes.c_uint32()

        self._allocate_backing(dual_register_cuda=dual_register_cuda)
        self._open_bridge_ring()
        self._slots = self._build_slots()
        self._worker = threading.Thread(
            target=self._run_loop,
            name=f"mirai-uring-dev-{self.device_id}",
            daemon=True,
        )
        self._worker.start()

    def _allocate_backing(self, *, dual_register_cuda: bool) -> None:
        if dual_register_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    pad = self.alignment
                    raw = torch.empty(
                        self.ring_bytes + pad, dtype=torch.uint8, pin_memory=True
                    )
                    offset = (-int(raw.data_ptr())) % self.alignment
                    aligned = raw.narrow(0, offset, self.ring_bytes)
                    self._pinned_tensor = raw
                    self._slab_view = memoryview(aligned.numpy()).cast("B")
                    self._base_address = int(aligned.data_ptr())
                    self._dual_registered_cuda = True
                    return
            except Exception:
                pass
        padding = 0 if mmap.PAGESIZE % self.alignment == 0 else self.alignment - 1
        slab = mmap.mmap(-1, self.ring_bytes + padding)
        raw_view = memoryview(slab)
        start = (-buffer_address(raw_view)) % self.alignment
        self._slab = slab
        self._slab_view = raw_view[start : start + self.ring_bytes]
        self._base_address = buffer_address(self._slab_view)
        raw_view.release()

    def _open_bridge_ring(self) -> None:
        if isinstance(self._bridge, ctypes.CDLL):
            open_rolling = self._bridge.mirai_uring_open_rolling
            open_rolling.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_size_t,
            ]
            open_rolling.restype = ctypes.c_int
            reg_files = self._bridge.mirai_uring_register_files
            reg_files.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_uint32,
            ]
            reg_files.restype = ctypes.c_int
            submit_one = self._bridge.mirai_uring_submit_one
            submit_one.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint16,
                ctypes.c_int,
                ctypes.c_uint16,
                ctypes.c_uint64,
            ]
            submit_one.restype = ctypes.c_int
            if hasattr(self._bridge, "mirai_uring_submit_rolling"):
                batch = self._bridge.mirai_uring_submit_rolling
                batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RollingOp), ctypes.c_uint32]
                batch.restype = ctypes.c_int
            if hasattr(self._bridge, "mirai_uring_quiesce"):
                self._bridge.mirai_uring_quiesce.argtypes = [ctypes.c_void_p]
                self._bridge.mirai_uring_quiesce.restype = ctypes.c_int
            reap_cqes = self._bridge.mirai_uring_reap_cqes
            reap_cqes.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(MiraiUringCqeItem),
                ctypes.c_uint32,
                ctypes.c_int,
            ]
            reap_cqes.restype = ctypes.c_int
            open_rolling_ex = getattr(self._bridge, "mirai_uring_open_rolling_ex", None)
            if open_rolling_ex is not None:
                open_rolling_ex.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_uint32,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_size_t,
                    ctypes.c_uint32,
                ]
                open_rolling_ex.restype = ctypes.c_int
            if hasattr(self._bridge, "mirai_uring_enable_rings"):
                self._bridge.mirai_uring_enable_rings.argtypes = [ctypes.c_void_p]
                self._bridge.mirai_uring_enable_rings.restype = ctypes.c_int
            if hasattr(self._bridge, "mirai_uring_active_opt_flags"):
                self._bridge.mirai_uring_active_opt_flags.argtypes = [ctypes.c_void_p]
                self._bridge.mirai_uring_active_opt_flags.restype = ctypes.c_uint32
            close_fn = self._bridge.mirai_uring_close
            close_fn.argtypes = [ctypes.c_void_p]
            close_fn.restype = None
            handle = ctypes.c_void_p()
            if self._requested_opt_flags and open_rolling_ex is not None:
                rc = open_rolling_ex(
                    ctypes.byref(handle),
                    self.slot_count,
                    int(self._sqpoll),
                    ctypes.c_void_p(self._base_address),
                    self.slot_count,
                    self.slot_bytes,
                    self._requested_opt_flags,
                )
                if rc < 0 and (-rc) in _IO_URING_FLAG_FALLBACK_ERRNOS:
                    self._opt_flags_fallback = True
                    rc = open_rolling(
                        ctypes.byref(handle),
                        self.slot_count,
                        int(self._sqpoll),
                        ctypes.c_void_p(self._base_address),
                        self.slot_count,
                        self.slot_bytes,
                    )
            else:
                if self._requested_opt_flags:
                    self._opt_flags_fallback = True
                rc = open_rolling(
                    ctypes.byref(handle),
                    self.slot_count,
                    int(self._sqpoll),
                    ctypes.c_void_p(self._base_address),
                    self.slot_count,
                    self.slot_bytes,
                )
            if rc < 0:
                self._release_backing()
                raise OSError(-rc, f"io_uring rolling initialization failed: {os.strerror(-rc)}")
            self._handle = handle
            if hasattr(self._bridge, "mirai_uring_active_opt_flags"):
                self._active_opt_flags = int(self._bridge.mirai_uring_active_opt_flags(handle))
                if self._active_opt_flags != self._requested_opt_flags:
                    self._opt_flags_fallback = True
            elif not self._opt_flags_fallback:
                self._active_opt_flags = self._requested_opt_flags
        else:
            open_rolling_ex = getattr(self._bridge, "open_rolling_ex", None)
            if self._requested_opt_flags and callable(open_rolling_ex):
                try:
                    handle = open_rolling_ex(
                        queue_depth=self.slot_count,
                        sqpoll=self._sqpoll,
                        external_base=self._base_address,
                        slot_count=self.slot_count,
                        slot_stride=self.slot_bytes,
                        opt_flags=self._requested_opt_flags,
                    )
                except OSError as exc:
                    if exc.errno not in _IO_URING_FLAG_FALLBACK_ERRNOS:
                        self._release_backing()
                        raise
                    self._opt_flags_fallback = True
                    handle = self._bridge.open_rolling(
                        queue_depth=self.slot_count,
                        sqpoll=self._sqpoll,
                        external_base=self._base_address,
                        slot_count=self.slot_count,
                        slot_stride=self.slot_bytes,
                    )
            else:
                if self._requested_opt_flags:
                    self._opt_flags_fallback = True
                handle = self._bridge.open_rolling(
                    queue_depth=self.slot_count,
                    sqpoll=self._sqpoll,
                    external_base=self._base_address,
                    slot_count=self.slot_count,
                    slot_stride=self.slot_bytes,
                )
            self._handle = handle
            query_flags = getattr(self._bridge, "active_opt_flags", None)
            if callable(query_flags):
                self._active_opt_flags = int(query_flags(handle))
                if self._active_opt_flags != self._requested_opt_flags:
                    self._opt_flags_fallback = True
            elif not self._opt_flags_fallback:
                self._active_opt_flags = self._requested_opt_flags

    def _build_slots(self) -> list[_RollingSlot]:
        assert self._slab_view is not None
        slots: list[_RollingSlot] = []
        for idx in range(self.slot_count):
            start = idx * self.slot_bytes
            view = self._slab_view[start : start + self.slot_bytes]
            slots.append(_RollingSlot(index=idx, view=view, address=self._base_address + start))
        return slots

    def register_files(self, fds: Sequence[int]) -> dict[int, int]:
        if threading.current_thread() is self._worker:
            raise RuntimeError("Cannot call register_files() from rolling io_uring worker thread.")
        unique_fds = tuple(dict.fromkeys(int(fd) for fd in fds))
        req = _RegisterFilesRequest(fds=unique_fds, done=threading.Event())
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Rolling io_uring miss ring is closed.")
            if self._failed is not None:
                raise RuntimeError("Rolling io_uring miss ring failed.") from self._failed
            self._pending.put(req)
            self._state_changed.set()
        req.done.wait()
        if req.error is not None:
            raise req.error
        return dict(req.mapping or {})

    def _execute_register_files(self, req: _RegisterFilesRequest) -> None:
        try:
            with self._fd_lock:
                # Native registration unregisters prior fds first; clear Python map upfront
                # so a failed replacement never leaves stale fixed-file indices behind.
                self._fixed_fds.clear()
                if isinstance(self._bridge, ctypes.CDLL):
                    arr = (ctypes.c_int * len(req.fds))(*req.fds)
                    rc = self._bridge.mirai_uring_register_files(self._handle, arr, len(req.fds))
                    if rc < 0:
                        raise OSError(-rc, f"io_uring register_files failed: {os.strerror(-rc)}")
                elif hasattr(self._bridge, "register_files"):
                    self._bridge.register_files(self._handle, list(req.fds))
                self._fixed_fds = {fd: idx for idx, fd in enumerate(req.fds)}
                req.mapping = dict(self._fixed_fds)
        except BaseException as exc:
            req.error = exc
        finally:
            req.done.set()

    def submit(
        self,
        *,
        fd: int,
        offset: int,
        read_bytes: int,
        payload_offset: int = 0,
        payload_bytes: int | None = None,
        priority: str = "high",
        target: memoryview | _PhysicalRead | None = None,
        on_complete: Callable[[memoryview, int], None] | None = None,
    ) -> RollingReadTicket:
        if priority not in {"high", "low"}:
            raise ValueError("Rolling read priority must be 'high' or 'low'.")
        if read_bytes <= 0 or read_bytes > self.slot_bytes:
            raise ValueError(
                f"Rolling read length ({read_bytes}) must be in 1..{self.slot_bytes}."
            )
        pbytes = read_bytes - payload_offset if payload_bytes is None else int(payload_bytes)
        if payload_offset < 0 or pbytes < 0 or payload_offset + pbytes > read_bytes:
            raise ValueError("Rolling read payload window lies outside read_bytes.")
        ticket = RollingReadTicket(
            self,
            fd=fd,
            offset=offset,
            read_bytes=read_bytes,
            payload_offset=payload_offset,
            payload_bytes=pbytes,
            priority=priority,
            target=target,
            on_complete=on_complete,
        )
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Rolling io_uring miss ring is closed.")
            if self._failed is not None:
                raise RuntimeError("Rolling io_uring miss ring failed.") from self._failed
            self._pending.put(ticket)
            self._state_changed.set()
        return ticket

    def read_batch_rolling(
        self,
        requests: Sequence[tuple[int, int, int, int, memoryview | _PhysicalRead]],
        *,
        priority: str = "high",
    ) -> list[int]:
        """Submit ``(fd, file_offset, read_bytes, payload_offset, target)`` without wave locks."""
        tickets: list[RollingReadTicket] = []
        try:
            for fd, file_offset, read_bytes, payload_offset, target in requests:
                tickets.append(
                    self.submit(
                        fd=fd,
                        offset=file_offset,
                        read_bytes=read_bytes,
                        payload_offset=payload_offset,
                        payload_bytes=target.read_bytes if isinstance(target, _PhysicalRead) else len(target),
                        priority=priority,
                        target=target,
                    )
                )
            results: list[int] = []
            for idx, ticket in enumerate(tickets):
                try:
                    _view, count = ticket.wait()
                    results.append(count)
                except BaseException:
                    for sibling in tickets[idx + 1 :]:
                        sibling.cancel()
                    raise
            return results
        except BaseException:
            for ticket in tickets:
                ticket.cancel()
            # Wait for all submitted tickets to settle in the worker so no late CQE
            # copy can write into caller-owned destinations after this exception returns.
            for ticket in tickets:
                ticket._wait_settled()
            raise

    def _finish_slot_lease(self, slot_index: int, generation: int, *, fence: Any = None) -> None:
        with self._state_lock:
            slot = self._slots[slot_index]
            if slot.generation != generation or not slot.leased:
                return
            slot.leased = False
            self._state_changed.set()
            if fence is None:
                slot.release_fence = None
                self._free_slots.append(slot_index)
                return
            # Record fence before querying so any query failure keeps the slot quarantined.
            slot.release_fence = fence
            try:
                ready = bool(fence.query())
            except BaseException:
                return
            if ready:
                slot.release_fence = None
                self._free_slots.append(slot_index)
            else:
                self._fenced_slots.append((slot_index, fence))

    def _poll_fenced_slots(self) -> None:
        with self._state_lock:
            remaining = len(self._fenced_slots)
            for _ in range(remaining):
                slot_index, fence = self._fenced_slots.popleft()
                try:
                    ready = bool(fence.query())
                except BaseException:
                    # Leave slot.release_fence set (quarantined) without crashing worker.
                    continue
                if ready:
                    self._slots[slot_index].release_fence = None
                    self._free_slots.append(slot_index)
                else:
                    self._fenced_slots.append((slot_index, fence))

    def _drain_fenced_slots(self, *, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        all_drained = True
        while True:
            with self._state_lock:
                if not self._fenced_slots:
                    return all_drained
                slot_index, fence = self._fenced_slots.popleft()
            try:
                ready = bool(fence.query())
                if not ready:
                    sync = getattr(fence, "synchronize", None)
                    if callable(sync):
                        sync()
                        ready = bool(fence.query())
            except BaseException:
                # Keep slot.release_fence set (quarantined) and continue draining valid fences.
                all_drained = False
                continue
            if ready:
                with self._state_lock:
                    self._slots[slot_index].release_fence = None
                    self._free_slots.append(slot_index)
                continue
            with self._state_lock:
                self._fenced_slots.append((slot_index, fence))
            if time.monotonic() >= deadline:
                return False
            self._state_changed.wait(0.002)
            self._state_changed.clear()

    def _next_generation(self) -> int:
        self._generation_counter = (self._generation_counter + 1) & _ROLLING_GEN_MASK
        if self._generation_counter == 0:
            self._generation_counter = 1
        return self._generation_counter

    def _prepare_ticket(self, ticket: RollingReadTicket, slot_index: int) -> _RollingOp:
        slot = self._slots[slot_index]
        gen = self._next_generation()
        user_data = encode_rolling_user_data(slot_index, gen)
        ioprio = (2 << 13) | (0 if ticket.priority == "high" else 7)
        with self._fd_lock:
            fixed_idx = self._fixed_fds.get(ticket.fd)
        fd_or_index = fixed_idx if fixed_idx is not None else ticket.fd
        use_fixed_file = int(fixed_idx is not None)
        with self._state_lock:
            slot.in_flight = True
            slot.leased = False
            slot.generation = gen
            slot.expected_bytes = ticket.read_bytes
            slot.payload_offset = ticket.payload_offset
            slot.payload_bytes = ticket.payload_bytes
            slot.ticket = ticket
            if self._dispatch is not None:
                self._tags[slot_index] = user_data
            self._inflight_count += 1
            slot.submitted = False
        return _RollingOp(
            MiraiUringReadOp(fd_or_index, ticket.read_bytes, ticket.offset, slot.address, 0, ioprio, slot_index),
            user_data, use_fixed_file, 1,
        )

    def _submit_ticket(self, op: _RollingOp) -> int | None:
        read = op.read
        if isinstance(self._bridge, ctypes.CDLL):
            return self._bridge.mirai_uring_submit_one(
                self._handle, read.fd, op.fixed_file, read.buffer, read.length, read.offset,
                read.slot_index, op.fixed_buf, read.ioprio, op.user_data,
            )
        return self._bridge.submit_one(
            self._handle, fd_or_index=read.fd, use_fixed_file=bool(op.fixed_file),
            slot_view=self._slots[read.slot_index].view, length=read.length,
            offset=read.offset, slot_index=read.slot_index, use_fixed_buf=True,
            ioprio=read.ioprio, user_data=op.user_data,
        )

    def _flush_ready(self, ops: list[_RollingOp]) -> None:
        if isinstance(self._bridge, ctypes.CDLL):
            batch = getattr(self._bridge, "mirai_uring_submit_rolling", None)
        else:
            batch = getattr(self._bridge, "submit_batch", None)
        if batch is None:
            for op in ops:
                self._mark_submitted([op], self._submit_ticket(op))
        else:
            array = (_RollingOp * len(ops))(*ops)
            self._mark_submitted(ops, batch(self._handle, array, len(ops)))

    def _mark_submitted(self, ops: list[_RollingOp], rc: int | None) -> None:
        count = len(ops) if rc is None else int(rc)
        if count < 0:
            raise OSError(-count, f"io_uring submit failed: {os.strerror(-count)}")
        if count > len(ops):
            raise RuntimeError("Unexpected rolling io_uring submission count.")
        now = time.monotonic()
        for index, op in enumerate(ops):
            slot = self._slots[op.read.slot_index]
            slot.submitted = index < count
            slot.deadline = now + (self._COMPLETION_TIMEOUT if slot.submitted else self._PREPARED_TIMEOUT)
        self._submitted_ops += count

    def _reap_available(self, *, wait_min: int) -> int:
        if self._dispatch is not None:
            # The worker exclusively owns the tag table. ctypes releases the
            # GIL during both the CQ wait and generation-aware batch dispatch.
            count = self._dispatch(
                self._handle, self._tags, self.slot_count, self._ready, ctypes.byref(self._stale), int(wait_min),
            )
            if count < 0:
                raise OSError(-count, f"io_uring dispatch failed: {os.strerror(-count)}")
            total = count + self._stale.value
            if total > self.slot_count:
                raise RuntimeError("Rolling dispatch exceeded completion capacity.")
            if total:
                self._dispatch_batches += 1
                self._dispatch_peak = max(self._dispatch_peak, total)
                self._stale_cqes += self._stale.value
            for index in range(count):
                item = self._ready[index]
                self._settle_slot(item.slot, self._slots[item.slot].generation, item.result)
            return total
        if isinstance(self._bridge, ctypes.CDLL):
            items = (MiraiUringCqeItem * self.slot_count)()
            count = int(
                self._bridge.mirai_uring_reap_cqes(
                    self._handle, items, self.slot_count, int(wait_min)
                )
            )
            if count < 0:
                raise OSError(-count, f"io_uring reap_cqes failed: {os.strerror(-count)}")
            completions = [(int(items[i].user_data), int(items[i].result)) for i in range(count)]
        else:
            completions = list(
                self._bridge.reap_cqes(
                    self._handle, max_count=self.slot_count, wait_min=int(wait_min)
                )
            )
        for user_data, res in completions:
            self._handle_cqe(user_data, res)
        return len(completions)

    def _handle_cqe(self, user_data: int, res: int) -> None:
        slot_index, gen = decode_rolling_user_data(user_data)
        self._settle_slot(slot_index, gen, res)

    def _settle_slot(self, slot_index: int, gen: int, res: int) -> None:
        with self._state_lock:
            if slot_index >= self.slot_count:
                self._stale_cqes += 1
                return
            slot = self._slots[slot_index]
            if not slot.in_flight or slot.generation != gen or slot.ticket is None:
                self._stale_cqes += 1
                return
            if not slot.submitted:
                # A CQE also proves submission when SQPOLL consumed a published tail.
                self._submitted_ops += 1
            slot.in_flight = False
            self._inflight_count = max(0, self._inflight_count - 1)
            self._state_changed.set()
            ticket = slot.ticket
            slot.ticket = None
            expected = slot.expected_bytes
            p_off = slot.payload_offset
            p_bytes = slot.payload_bytes
        if ticket.cancelled:
            self._cancelled_ops += 1
            with self._state_lock:
                self._free_slots.append(slot_index)
            ticket._mark_settled()
            return
        if res < 0:
            with self._state_lock:
                self._free_slots.append(slot_index)
            ticket._complete_err(OSError(-res, f"Rolling io_uring read failed: {os.strerror(-res)}"))
            return
        if res != expected:
            self._short_read_errors += 1
            with self._state_lock:
                self._free_slots.append(slot_index)
            ticket._complete_err(
                EOFError(f"Rolling io_uring read returned {res} of {expected} bytes.")
            )
            return
        self._completed_ops += 1
        payload_slice = slot.view[p_off : p_off + p_bytes]
        if ticket.target is not None:
            copy_error: BaseException | None = None
            cancelled_before_copy = False
            try:
                if ticket.cancelled:
                    cancelled_before_copy = True
                elif isinstance(ticket.target, _PhysicalRead):
                    ticket.target.copy_from(payload_slice)
                else:
                    ticket.target[:] = payload_slice
                    if ticket.on_complete is not None:
                        ticket.on_complete(ticket.target, res)
            except BaseException as exc:
                copy_error = exc
            finally:
                payload_slice.release()
                with self._state_lock:
                    self._free_slots.append(slot_index)
            if copy_error is not None:
                ticket._complete_err(copy_error)
            elif cancelled_before_copy:
                self._cancelled_ops += 1
                ticket._mark_settled()
            else:
                ticket._complete_ok(
                    slot_index=slot_index, generation=gen, read_bytes=res, payload_view=None
                )
            return
        with self._state_lock:
            slot.leased = True
        if ticket.on_complete is not None:
            try:
                ticket.on_complete(payload_slice, res)
            except BaseException as exc:
                payload_slice.release()
                self._finish_slot_lease(slot_index, gen, fence=None)
                ticket._complete_err(exc)
                return
        ticket._complete_ok(
            slot_index=slot_index, generation=gen, read_bytes=res, payload_view=payload_slice
        )

    def _run_loop(self) -> None:
        backlog: deque[RollingReadTicket] = deque()
        pending_reg: _RegisterFilesRequest | None = None
        stopping = False
        try:
            if self._io_affinity is not None:
                self._io_affinity()
            if isinstance(self._bridge, ctypes.CDLL) and hasattr(self._bridge, "mirai_uring_enable_rings"):
                rc = int(self._bridge.mirai_uring_enable_rings(self._handle))
                if rc < 0:
                    raise OSError(-rc, f"io_uring enable_rings failed: {os.strerror(-rc)}")
            elif hasattr(self._bridge, "enable_rings"):
                self._bridge.enable_rings(self._handle)
            while True:
                self._state_changed.clear()
                self._poll_fenced_slots()
                # Drain newly submitted work until a register_files barrier or shutdown sentinel.
                # Unsubmitted cancelled tickets settle immediately in O(1) inside cancel(), so
                # we do not need to drain or rescan items queued behind a registration barrier.
                while pending_reg is None and not stopping and len(backlog) < self.slot_count:
                    try:
                        if not backlog and self._inflight_count == 0:
                            item = self._pending.get(timeout=0.05)
                        else:
                            item = self._pending.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        stopping = True
                        break
                    if isinstance(item, _RegisterFilesRequest):
                        pending_reg = item
                        break
                    if item.cancelled:
                        self._cancelled_ops += 1
                        item._mark_settled()
                        continue
                    backlog.append(item)

                # Drop cancelled backlog tickets so they never block pending_reg or shutdown.
                if backlog:
                    kept: deque[RollingReadTicket] = deque()
                    while backlog:
                        queued = backlog.popleft()
                        if queued.cancelled:
                            self._cancelled_ops += 1
                            queued._mark_settled()
                        else:
                            kept.append(queued)
                    backlog = kept

                ready: list[_RollingOp] = []
                while backlog:
                    with self._state_lock:
                        if not self._free_slots:
                            break
                        slot_idx = self._free_slots.popleft()
                    ticket = backlog.popleft()
                    if not ticket._claim_for_submit():
                        self._cancelled_ops += 1
                        with self._state_lock:
                            self._free_slots.append(slot_idx)
                        continue
                    ready.append(self._prepare_ticket(ticket, slot_idx))
                    if len(ready) == self._SUBMIT_LIMIT:
                        self._flush_ready(ready)
                        ready.clear()
                if ready:
                    self._flush_ready(ready)

                if pending_reg is not None and not backlog and self._inflight_count == 0:
                    self._execute_register_files(pending_reg)
                    pending_reg = None
                    continue

                if self._inflight_count > 0:
                    wait_min = 1 if (not backlog or not self._free_slots or pending_reg is not None) else 0
                    self._reap_available(wait_min=wait_min)
                    now = time.monotonic()
                    for slot in self._slots:
                        if slot.in_flight and now >= slot.deadline:
                            state = "completion" if slot.submitted else "submission"
                            raise TimeoutError(f"Rolling io_uring {state} timed out.")
                elif stopping and not backlog:
                    self._drain_fenced_slots(timeout=4.0)
                    break
                elif backlog:
                    # A queued shutdown cannot pass a backlog blocked on leased slots.
                    if self._closed:
                        for ticket in backlog:
                            ticket.cancel()
                    else:
                        # CUDA fences expose query() but no wake callback.
                        self._state_changed.wait(0.005)
        except BaseException as exc:
            self._fail_all_work(exc, backlog, pending_reg)
            # Unregistration can block on DMA. Keep it inside the bounded worker join.
            if self._inflight_count and isinstance(self._bridge, ctypes.CDLL):
                if hasattr(self._bridge, "mirai_uring_quiesce"):
                    self._drain_error = self._bridge.mirai_uring_quiesce(self._handle)
                else:
                    self._bridge.mirai_uring_close(self._handle)
                    self._handle = None

    def _fail_all_work(
        self,
        error: BaseException,
        backlog: deque[RollingReadTicket],
        pending_reg: _RegisterFilesRequest | None = None,
    ) -> None:
        tickets_to_fail: list[RollingReadTicket] = []
        regs_to_fail: list[_RegisterFilesRequest] = []
        if pending_reg is not None:
            regs_to_fail.append(pending_reg)
        while backlog:
            tickets_to_fail.append(backlog.popleft())
        with self._state_lock:
            if self._failed is None:
                self._failed = error
            for slot in self._slots:
                if slot.in_flight and slot.ticket is not None:
                    tickets_to_fail.append(slot.ticket)
                    # DMA may still reference the slab. Only teardown can retire these slots.
                    slot.ticket = None
            while True:
                try:
                    item = self._pending.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, RollingReadTicket):
                    tickets_to_fail.append(item)
                elif isinstance(item, _RegisterFilesRequest):
                    regs_to_fail.append(item)
        for ticket in tickets_to_fail:
            ticket._complete_err(error)
        for reg in regs_to_fail:
            if reg.error is None:
                reg.error = error
            reg.done.set()

    def snapshot(self) -> dict[str, int | bool]:
        with self._state_lock:
            return {
                "rolling_device_id": self.device_id,
                "rolling_slot_count": self.slot_count,
                "rolling_slot_bytes": self.slot_bytes,
                "rolling_ring_bytes": self.ring_bytes,
                "rolling_dual_registered_cuda": self._dual_registered_cuda,
                "rolling_dual_register_requested": self._dual_register_requested,
                "rolling_requested_opt_flags": self._requested_opt_flags,
                "rolling_active_opt_flags": self._active_opt_flags,
                "rolling_opt_flags_fallback": self._opt_flags_fallback,
                "rolling_registered_fds": len(self._fixed_fds),
                "rolling_submitted_ops": self._submitted_ops,
                "rolling_native_dispatch": self._dispatch is not None,
                "rolling_dispatch_batches": self._dispatch_batches,
                "rolling_dispatch_peak": self._dispatch_peak,
                "rolling_completed_ops": self._completed_ops,
                "rolling_cancelled_ops": self._cancelled_ops,
                "rolling_stale_cqes": self._stale_cqes,
                "rolling_short_read_errors": self._short_read_errors,
            }

    def _release_backing(self) -> None:
        for slot in getattr(self, "_slots", ()):
            try:
                slot.view.release()
            except ValueError:
                pass
        if self._slab_view is not None:
            try:
                self._slab_view.release()
            except ValueError:
                pass
            self._slab_view = None
        if self._slab is not None:
            self._slab.close()
            self._slab = None
        self._pinned_tensor = None

    def close(self) -> None:
        with self._close_lock:
            with self._state_lock:
                if self._teardown_complete:
                    return
                if not self._closed:
                    self._closed = True
                    self._pending.put(None)
                    self._state_changed.set()
            if self._worker.is_alive():
                self._worker.join(timeout=5.0)
            if self._worker.is_alive():
                # Quarantine native ring and backing slab rather than risking UAF; retryable later.
                raise RuntimeError(
                    "Rolling io_uring worker did not stop before close timeout; resources quarantined."
                )
            fences_cleared = self._drain_fenced_slots(timeout=4.0)
            with self._state_lock:
                active_slots = any(slot.leased or slot.release_fence is not None for slot in self._slots)
            if not fences_cleared or active_slots:
                raise RuntimeError(
                    "Rolling io_uring closed with active leased or fenced slots; resources quarantined."
                )
            if self._handle is not None:
                if isinstance(self._bridge, ctypes.CDLL):
                    if self._drain_error < 0:
                        raise OSError(-self._drain_error, "Could not drain rolling io_uring buffers; resources quarantined.")
                    self._bridge.mirai_uring_close(self._handle)
                elif hasattr(self._bridge, "close"):
                    self._bridge.close(self._handle)
                self._handle = None
            self._release_backing()
            with self._state_lock:
                self._teardown_complete = True


class DeviceScopedIoUringPool:
    """Manage one independent RollingIoUringMissRing per physical device (st_dev)."""

    def __init__(
        self,
        *,
        ring_factory: Callable[[int], RollingIoUringMissRing],
    ) -> None:
        self._ring_factory = ring_factory
        self._rings: dict[int, RollingIoUringMissRing] = {}
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False

    def ring_for_path(self, path: Path) -> RollingIoUringMissRing:
        dev_id = int(os.stat(path.resolve()).st_dev)
        return self.ring_for_device(dev_id)

    def ring_for_device(self, dev_id: int) -> RollingIoUringMissRing:
        key = int(dev_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("Device-scoped io_uring pool is closed.")
            ring = self._rings.get(key)
            if ring is None:
                ring = self._ring_factory(key)
                self._rings[key] = ring
            return ring

    @property
    def device_count(self) -> int:
        with self._lock:
            return len(self._rings)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "device_queue_count": len(self._rings),
                "devices": {
                    str(dev_id): ring.snapshot() for dev_id, ring in sorted(self._rings.items())
                },
            }

    def close(self) -> None:
        with self._close_lock:
            with self._lock:
                self._closed = True
                items = list(self._rings.items())
            first_error: BaseException | None = None
            for dev_id, ring in items:
                try:
                    ring.close()
                    with self._lock:
                        if self._rings.get(dev_id) is ring:
                            self._rings.pop(dev_id, None)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error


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

    def supports_zero_copy_window(self, offset: int, nbytes: int) -> bool:
        _ = (offset, nbytes)
        return False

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
        if type(self) is PackedShardReader and hasattr(os, "preadv"):
            fd = self.file.fileno()
            preadv = os.preadv
            physical: list[int] = []
            total_read = 0
            for buffer, offset in requests:
                target = buffer.cast("B")
                target_len = len(target)
                position = 0
                base = int(offset)
                while position < target_len:
                    count = preadv(fd, [target[position:]], base + position)
                    if count <= 0:
                        if total_read:
                            self._record_read(total_read)
                        raise EOFError(
                            f"Packed tensor read ended at {position} of {target_len} bytes."
                        )
                    position += int(count)
                    total_read += int(count)
                physical.append(target_len)
            if total_read:
                self._record_read(total_read)
            return physical
        physical = []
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


class SharedMappedShardReader(PackedShardReader):
    """Share immutable file pages through the OS while keeping staging buffers private."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        try:
            self.mapping = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            super().close()
            raise

    def readinto(self, buffer: memoryview, offset: int) -> None:
        target = buffer.cast("B")
        with self.lock:
            if offset < 0 or offset + len(target) > len(self.mapping):
                raise EOFError("Packed range outside shared mapping.")
            with memoryview(self.mapping) as source, source[offset:offset + len(target)] as region:
                target[:] = region
            self._record_read(len(target))

    def evict_file_cache(self) -> bool:
        # A peer may still be using these pages.
        return False

    def close(self) -> None:
        with self.lock:
            try:
                self.mapping.close()
            finally:
                super().close()


class DirectPackedShardReader:
    """Direct reads with aligned destinations and scratch buffers."""

    _supports_windows = True

    noatime = False
    random_advice = False

    def __init__(
        self, path: Path, *, persistent_wave_arena: bool = False, zero_copy_reads: bool = False
    ) -> None:
        from .packed_storage_alignment import read_safetensors_storage_alignment

        windows = sys.platform == "win32" and self._supports_windows
        if not windows and (sys.platform != "linux" or not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv")):
            raise RuntimeError("Packed backend requires Linux with O_DIRECT and preadv or Windows direct_io.")
        self.alignment = read_safetensors_storage_alignment(path)
        self.metadata_read_bytes = self.alignment.metadata_read_bytes
        self._windows_file = None
        if windows:
            from .packed_stream_windows import WindowsDirectFile

            self._windows_file = WindowsDirectFile(path)
        else:
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self._count_lock = threading.Lock()
        self.read_bytes = 0
        self._persistent_wave_arena = persistent_wave_arena
        self._zero_copy_reads = zero_copy_reads
        self._wave_arena = (
            _PersistentWaveArena(self.alignment.alignment_bytes) if persistent_wave_arena else None
        )
        self.zero_copy_ops = self.zero_copy_bytes = self.zero_copy_fallbacks = 0

    @property
    def wave_arena_bytes(self) -> int:
        return self._wave_arena.arena_bytes if self._wave_arena is not None else 0

    @property
    def wave_arena_reuses(self) -> int:
        return self._wave_arena.reuses if self._wave_arena is not None else 0

    def supports_zero_copy_window(self, offset: int, nbytes: int) -> bool:
        if not getattr(self, "_zero_copy_reads", False) or int(nbytes) <= 0:
            return False
        from .packed_storage_alignment import plan_aligned_read

        window = plan_aligned_read(
            offset=int(offset),
            nbytes=int(nbytes),
            file_size=self.alignment.file_size,
            alignment_bytes=self.alignment.alignment_bytes,
        )
        return window.payload_offset == 0 and window.read_bytes == int(nbytes)

    def _record_zero_copy(self, nbytes: int) -> None:
        with self._count_lock:
            self.zero_copy_ops += 1
            self.zero_copy_bytes += nbytes

    @contextmanager
    def _scratch_wave(self, sizes: Sequence[int]) -> Iterator[list[tuple[memoryview, int]]]:
        arena = getattr(self, "_wave_arena", None)
        with ExitStack() as stack:
            if arena is not None and arena._layout(sizes)[1] <= arena.max_bytes:
                stack.enter_context(arena.lock)
                views = arena.acquire(sizes)
                for view, _address in views:
                    stack.callback(view.release)
            else:
                views = []
                for size in sizes:
                    scratch = stack.enter_context(mmap.mmap(-1, size))
                    view = stack.enter_context(memoryview(scratch))
                    views.append((view, buffer_address(view)))
            yield views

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
        if getattr(self, "_zero_copy_reads", False):
            if (
                window.payload_offset == 0 and window.read_bytes == len(target)
                and is_aligned_buffer(target, self.alignment.alignment_bytes)
            ):
                count = self._read_aligned(target, offset)
                self._record_read(count)
                if count != len(target):
                    raise EOFError(f"Packed O_DIRECT read returned {count} of {len(target)} bytes.")
                self._record_zero_copy(count)
                return count
            with self._count_lock:
                self.zero_copy_fallbacks += 1
        if getattr(self, "_persistent_wave_arena", False):
            with self._scratch_wave([window.read_bytes]) as buffers:
                self._read_scratch(target, buffers[0][0], window.file_offset, window.payload_offset)
        else:
            with mmap.mmap(-1, window.read_bytes) as scratch, memoryview(scratch) as aligned:
                self._read_scratch(target, aligned, window.file_offset, window.payload_offset)
        return window.read_bytes

    def _read_scratch(self, target: memoryview, aligned: memoryview, offset: int, start: int) -> None:
        count = self._read_aligned(aligned, offset)
        self._record_read(count)
        if count != len(aligned):
            raise EOFError(f"Packed O_DIRECT read returned {count} of {len(aligned)} bytes.")
        target[:] = aligned[start:start + len(target)]

    def readinto_batch(
        self, requests: Sequence[tuple[memoryview, int]], *, priority: str = "high"
    ) -> list[int]:
        if priority not in {"high", "low"}:
            raise ValueError("Packed batch read priority must be 'high' or 'low'.")
        depth = getattr(getattr(self, "_windows_file", None), "depth", 0)
        if depth and len(requests) > 1:
            results = []
            for start in range(0, len(requests), depth):
                results.extend(self._windows_wave(requests[start:start + depth]))
            return results
        return [int(self.readinto(buffer, offset)) for buffer, offset in requests]

    def _windows_wave(self, requests):
        from .packed_storage_alignment import plan_aligned_read

        targets = [buffer.cast("B") for buffer, _ in requests]
        if not all(targets):
            return [self.readinto(buffer, offset) for buffer, offset in requests]
        ranges = sorted((buffer_address(t), len(t)) for t in targets)
        if any(a + size > b for (a, size), (b, _) in zip(ranges, ranges[1:])):
            # Overlapping destinations have sequential last-writer semantics.
            return [self.readinto(buffer, offset) for buffer, offset in requests]
        alignment = self.alignment.alignment_bytes
        windows = [plan_aligned_read(offset=offset, nbytes=buffer.nbytes, file_size=self.alignment.file_size,
                                     alignment_bytes=alignment) for buffer, offset in requests]
        direct = [self._zero_copy_reads and not w.payload_offset and w.read_bytes == len(target)
                  and is_aligned_buffer(target, alignment) for w, target in zip(windows, targets, strict=True)]
        sizes = [w.read_bytes for w, use in zip(windows, direct, strict=True) if not use]
        if sum(sizes) > 32 << 20:
            return [self.readinto(buffer, offset) for buffer, offset in requests]
        with self._scratch_wave(sizes) if sizes else nullcontext([]) as buffers:
            scratch = iter(buffers)
            reads = [(target if use else next(scratch)[0], w.file_offset)
                     for target, use, w in zip(targets, direct, windows, strict=True)]
            counts = self._windows_file.read_wave(reads, direct=direct)
            for (source, _), target, use, w in zip(reads, targets, direct, windows, strict=True):
                if use:
                    self._record_zero_copy(len(target))
                else:
                    target[:] = source[w.payload_offset:w.payload_offset + len(target)]
                    if self._zero_copy_reads:
                        with self._count_lock:
                            self.zero_copy_fallbacks += 1
            self._record_read(sum(counts))
            return counts

    def _read_aligned(self, buffer: memoryview, offset: int) -> int:
        if getattr(self, "_windows_file", None) is not None:
            return self._windows_file.read_at(buffer, offset, direct=self._zero_copy_reads)
        return os.preadv(self.fd, [buffer], offset)

    def close(self) -> None:
        if getattr(self, "_wave_arena", None) is not None:
            self._wave_arena.close()
        if self._windows_file is not None:
            self._windows_file.close()
        else:
            os.close(self.fd)

    def evict_file_cache(self) -> bool:
        return False


# Ring teardown may leave kernel references to an unfinished READV.
_URING_DMA_QUARANTINE: list[PinnedSlotBank] = []


class IoUringPackedShardReader(DirectPackedShardReader):
    _disabled_opt_flags = 0
    _readv_pin_limit: int | None = None
    _supports_windows = False
    _FIXED_BYTES = 2 * 1024 * 1024
    _FIXED_MODES = {"fixed", "fixed_sqpoll", "fixed_sqpoll_hugepages"}
    _BATCH_MODES = {"batch", "batch_sqpoll", "batch_sqpoll_hugepages"}
    _ROLLING_MODES = {"rolling", "rolling_sqpoll"}
    _MODES = {"legacy", *_FIXED_MODES, *_BATCH_MODES, *_ROLLING_MODES}

    def reserve_readv_pinning(self, available: int) -> int:
        size = self._FIXED_BYTES + self.alignment.alignment_bytes - 1
        self._readv_pin_limit = size if size <= available else 0
        return self._readv_pin_limit

    @property
    def fixed_buffer_bytes(self) -> int:
        return self._registered_buffer_bytes

    @property
    def queue_depth(self) -> int:
        return self._queue_depth

    def __init__(
        self, path: Path, *, shared: IoUringPackedShardReader | None = None,
        persistent_wave_arena: bool = False, zero_copy_reads: bool = False,
        opt_flags: int | str | Sequence[str] | None = None,
        dual_register_cuda: bool | None = None,
        readv_slot_bank: bool = False,
    ) -> None:
        super().__init__(
            path, persistent_wave_arena=persistent_wave_arena and shared is None,
            zero_copy_reads=zero_copy_reads,
        )
        try:
            self._owns_ring = shared is None
            self._ring_owner = shared if shared is not None else self
            self._readv_slot_bank = readv_slot_bank
            self._readv_bank = None
            if shared is not None:
                for name in (
                    "_bridge", "_handle", "_ring_lock", "_fixed", "mode", "_queue_depth",
                    "_fixed_slots", "_fixed_slot_bytes", "_registered_buffer_bytes", "_batch_available",
                    "_persistent_wave_arena", "_zero_copy_reads", "_wave_arena", "_rolling_ring",
                    "_requested_opt_flags", "_active_opt_flags", "_opt_flags_fallback",
                ):
                    setattr(self, name, getattr(shared, name, None))
                self._batch_ops = 0
                self._batch_waves = 0
                return
            library = os.environ.get("MIRAI_PACKED_IO_URING_LIBRARY")
            if not library:
                raise RuntimeError("Set MIRAI_PACKED_IO_URING_LIBRARY to the compiled liburing bridge path.")
            self.mode = os.environ.get("MIRAI_PACKED_IO_URING_MODE", "batch" if readv_slot_bank else "legacy")
            if readv_slot_bank and self.mode not in self._BATCH_MODES:
                raise ValueError("Packed READV requires a batched io_uring mode.")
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
            ready = getattr(self._bridge, "mirai_uring_is_ready", None)
            if ready is not None:
                ready.argtypes = [ctypes.c_void_p]
                ready.restype = ctypes.c_int
            readv = getattr(self._bridge, "mirai_uring_readv_contiguous", None)
            if readv is not None:
                readv.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_IOVec), ctypes.c_int, ctypes.c_uint64,
                ]
                readv.restype = ctypes.c_int
            self._handle = ctypes.c_void_p()
            self._ring_lock = threading.RLock() if persistent_wave_arena else threading.Lock()
            self._fixed = None
            self._fixed_slots = 0
            self._fixed_slot_bytes = 0
            self._registered_buffer_bytes = 0
            self._batch_ops = 0
            self._batch_waves = 0
            self._rolling_ring: RollingIoUringMissRing | None = None
            raw_opt = os.environ.get("MIRAI_PACKED_IO_URING_OPT_FLAGS", "") if opt_flags is None else opt_flags
            self._requested_opt_flags = parse_io_uring_opt_flags(raw_opt)
            self._active_opt_flags = 0
            self._opt_flags_fallback = False
            if dual_register_cuda is None:
                raw_dual = os.environ.get("MIRAI_PACKED_IO_URING_DUAL_REGISTER_CUDA", "1").strip().lower()
                if raw_dual not in {"0", "1", "true", "false", "auto", "sm120"}:
                    raise ValueError("MIRAI_PACKED_IO_URING_DUAL_REGISTER_CUDA must be 0, 1, auto, or sm120.")
                use_dual_register = (
                    supports_sm120_dual_register() if raw_dual == "sm120" else raw_dual in {"1", "true", "auto"}
                )
            else:
                use_dual_register = bool(dual_register_cuda)
            self._batch_available = all(
                hasattr(self._bridge, name)
                for name in (
                    "mirai_uring_open_batched", "mirai_uring_fixed_slot",
                    "mirai_uring_queue_depth", "mirai_uring_read_batch",
                )
            )
            self._rolling_available = all(
                hasattr(self._bridge, name)
                for name in (
                    "mirai_uring_open_rolling", "mirai_uring_register_files",
                    "mirai_uring_submit_one", "mirai_uring_reap_cqes",
                )
            )
            if self.mode == "legacy":
                result = self._bridge.mirai_uring_open(ctypes.byref(self._handle))
                self._queue_depth = 2
                if self._requested_opt_flags:
                    self._opt_flags_fallback = True
            elif self.mode in self._FIXED_MODES:
                result = self._open_legacy_fixed()
                self._queue_depth = 2
                if self._requested_opt_flags:
                    self._opt_flags_fallback = True
            elif self.mode in self._ROLLING_MODES:
                if self._rolling_available:
                    dev_id = int(os.stat(path.resolve()).st_dev)

                    def _open_rolling(req_flags: int) -> RollingIoUringMissRing:
                        ring = RollingIoUringMissRing(
                            bridge=self._bridge,
                            slot_count=depth,
                            slot_bytes=self._FIXED_BYTES,
                            alignment=self.alignment.alignment_bytes,
                            sqpoll=(self.mode == "rolling_sqpoll"),
                            dispatch=os.environ.get("MIRAI_PACKED_IO_URING_DISPATCH", "python"),
                            dual_register_cuda=use_dual_register,
                            device_id=dev_id,
                            opt_flags=req_flags,
                        )
                        ring.register_files([self.fd])
                        return ring

                    self._rolling_ring = _open_rolling(self._requested_opt_flags)
                    if (
                        (self._rolling_ring._active_opt_flags & IO_URING_OPT_IOPOLL)
                        and self.fd >= 0
                        and self.alignment.file_size >= self.alignment.alignment_bytes
                    ):
                        # Probe one aligned block on the rolling ring's own issuer thread
                        # so deferred read-time -EOPNOTSUPP (e.g. nvme.poll_queues=0)
                        # cleanly downgrades by dropping IOPOLL.
                        probe_buf = allocate_aligned_uint8_tensor(
                            self.alignment.alignment_bytes, self.alignment.alignment_bytes
                        )
                        try:
                            ticket = self._rolling_ring.submit(
                                fd=self.fd,
                                offset=0,
                                read_bytes=self.alignment.alignment_bytes,
                                payload_offset=0,
                                payload_bytes=self.alignment.alignment_bytes,
                                priority="high",
                                target=memoryview(probe_buf.numpy()),
                            )
                            ticket.wait()
                        except OSError as exc:
                            if exc.errno in _IO_URING_FLAG_FALLBACK_ERRNOS:
                                self._rolling_ring.close()
                                self._rolling_ring = _open_rolling(
                                    self._requested_opt_flags & ~IO_URING_OPT_IOPOLL
                                )
                                self._rolling_ring._opt_flags_fallback = True
                            else:
                                raise
                    self._active_opt_flags = self._rolling_ring._active_opt_flags
                    self._opt_flags_fallback = self._rolling_ring._opt_flags_fallback
                    self._queue_depth = depth
                    self._fixed_slots = depth
                    self._fixed_slot_bytes = self._FIXED_BYTES
                    self._registered_buffer_bytes = self._rolling_ring.ring_bytes
                    result = 0
                else:
                    self.mode = "batch_sqpoll" if self.mode == "rolling_sqpoll" else "batch"
                    result = self._open_batched(depth)
            else:
                result = self._open_batched(depth)
            if (
                result == 0
                and self._handle
                and (self._active_opt_flags & IO_URING_OPT_IOPOLL)
                and self.fd >= 0
                and self.alignment.file_size >= self.alignment.alignment_bytes
            ):
                # Linux accepts IORING_SETUP_IOPOLL at queue init even when NVMe
                # poll queues are disabled (nvme.poll_queues=0), then rejects the
                # first read with -EOPNOTSUPP. Probe one aligned block upfront and
                # cleanly downgrade by dropping IOPOLL while preserving other flags.
                probe_buf = allocate_aligned_uint8_tensor(
                    self.alignment.alignment_bytes, self.alignment.alignment_bytes
                )
                probe_addr = ctypes.addressof(
                    ctypes.c_char.from_buffer(memoryview(probe_buf.numpy()))
                )
                probe_rc = int(
                    self._bridge.mirai_uring_read(
                        self._handle,
                        self.fd,
                        probe_addr,
                        self.alignment.alignment_bytes,
                        0,
                    )
                )
                if probe_rc < 0 and (-probe_rc) in _IO_URING_FLAG_FALLBACK_ERRNOS:
                    self._bridge.mirai_uring_close(self._handle)
                    self._handle = ctypes.c_void_p()
                    self._disabled_opt_flags |= IO_URING_OPT_IOPOLL
                    result = self._open_batched(depth)
            if result < 0:
                raise OSError(-result, f"io_uring {self.mode} initialization failed: {os.strerror(-result)}")
        except BaseException:
            if self._owns_ring:
                rolling_ring = getattr(self, "_rolling_ring", None)
                if rolling_ring is not None:
                    try:
                        rolling_ring.close()
                    except Exception:
                        pass
                    self._rolling_ring = None
                if getattr(self, "_handle", None):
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
        sqpoll = self.mode in {"batch_sqpoll", "batch_sqpoll_hugepages"}
        hugepages = self.mode == "batch_sqpoll_hugepages"
        open_batched_ex = getattr(self._bridge, "mirai_uring_open_batched_ex", None)
        if open_batched_ex is not None:
            open_batched_ex.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32, ctypes.c_int,
                ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ]
            open_batched_ex.restype = ctypes.c_int

        requested_opt_flags = int(getattr(self, "_requested_opt_flags", 0))
        # Batched rings can be submitted from worker/prefetch threads and shared
        # readers; Linux IORING_SETUP_SINGLE_ISSUER rejects submissions from any
        # thread other than the creator (-EEXIST) even when serialized by a lock.
        # Reserve SINGLE_ISSUER for dedicated-issuer rolling rings.
        effective_opt_flags = requested_opt_flags & ~IO_URING_OPT_SINGLE_ISSUER & ~self._disabled_opt_flags
        if effective_opt_flags != requested_opt_flags:
            self._opt_flags_fallback = True

        def _invoke_open(fixed_slots: int, slot_bytes: int) -> int:
            if effective_opt_flags and open_batched_ex is not None:
                rc = open_batched_ex(
                    ctypes.byref(self._handle), depth, sqpoll, hugepages,
                    fixed_slots, slot_bytes, effective_opt_flags,
                )
                if rc < 0 and (-rc) in _IO_URING_FLAG_FALLBACK_ERRNOS:
                    self._opt_flags_fallback = True
                    return open_batched(
                        ctypes.byref(self._handle), depth, sqpoll, hugepages, fixed_slots, slot_bytes,
                    )
                return rc
            if requested_opt_flags:
                self._opt_flags_fallback = True
            return open_batched(
                ctypes.byref(self._handle), depth, sqpoll, hugepages, fixed_slots, slot_bytes,
            )

        def _record_active_flags() -> None:
            query = getattr(self._bridge, "mirai_uring_active_opt_flags", None)
            if query is not None:
                query.argtypes = [ctypes.c_void_p]
                query.restype = ctypes.c_uint32
                self._active_opt_flags = int(query(self._handle))
                if self._active_opt_flags != requested_opt_flags:
                    self._opt_flags_fallback = True
            elif not getattr(self, "_opt_flags_fallback", False):
                self._active_opt_flags = effective_opt_flags

        result = _invoke_open(depth, self._FIXED_BYTES)
        if result == 0:
            _record_active_flags()
            self._queue_depth = int(queue_depth(self._handle))
            self._fixed_slots = self._queue_depth
            self._fixed_slot_bytes = self._FIXED_BYTES
            self._registered_buffer_bytes = self._fixed_slots * self._fixed_slot_bytes
            return 0
        if result == -errno.ENOMEM and not hugepages:
            # Default Linux RLIMIT_MEMLOCK (often 8 MiB) cannot register depth * 2 MiB
            # fixed buffers; fall back to unregistered batched reads at full queue depth.
            result = _invoke_open(0, 0)
            if result == 0:
                _record_active_flags()
                self._queue_depth = int(queue_depth(self._handle))
                self._fixed_slots = 0
                self._fixed_slot_bytes = 0
                self._registered_buffer_bytes = 0
                return 0
        self._queue_depth = depth
        return result

    def _plan_rolling_chunks(
        self, target: memoryview, offset: int, slot_bytes: int
    ) -> list[tuple[int, int, int, int, memoryview]]:
        from .packed_storage_alignment import plan_aligned_read

        window = plan_aligned_read(
            offset=int(offset),
            nbytes=len(target),
            file_size=self.alignment.file_size,
            alignment_bytes=self.alignment.alignment_bytes,
        )
        if window.read_bytes <= slot_bytes:
            return [(self.fd, window.file_offset, window.read_bytes, window.payload_offset, target)]
        chunks: list[tuple[int, int, int, int, memoryview]] = []
        payload_start = window.payload_offset
        payload_end = payload_start + len(target)
        for start in range(0, window.read_bytes, slot_bytes):
            chunk_len = min(slot_bytes, window.read_bytes - start)
            first = max(start, payload_start)
            last = min(start + chunk_len, payload_end)
            if first < last:
                sub_target = target[first - payload_start : last - payload_start]
                chunks.append(
                    (self.fd, window.file_offset + start, chunk_len, first - start, sub_target)
                )
        return chunks

    def readinto(self, buffer: memoryview, offset: int) -> int:
        rolling_ring = getattr(self, "_rolling_ring", None)
        if rolling_ring is not None:
            target = buffer.cast("B")
            if not len(target):
                return 0
            chunks = self._plan_rolling_chunks(target, int(offset), rolling_ring.slot_bytes)
            counts = rolling_ring.read_batch_rolling(chunks, priority="high")
            total_physical = sum(int(count) for count in counts)
            self._record_read(total_physical)
            return total_physical
        if self._fixed is None:
            if getattr(self, "_persistent_wave_arena", False):
                with self._ring_lock:
                    return super().readinto(buffer, offset)
            return super().readinto(buffer, offset)
        if getattr(self, "_zero_copy_reads", False):
            target = buffer.cast("B")
            alignment = self.alignment.alignment_bytes
            if not len(target):
                return 0
            if offset % alignment == 0 and len(target) % alignment == 0 and is_aligned_buffer(target, alignment):
                return super().readinto(buffer, offset)
            with self._count_lock:
                self.zero_copy_fallbacks += 1
        from .packed_storage_alignment import plan_aligned_read

        target = buffer.cast("B")
        if not len(target):
            return 0
        window = plan_aligned_read(
            offset=offset, nbytes=len(target), file_size=self.alignment.file_size,
            alignment_bytes=self.alignment.alignment_bytes,
        )
        with self._ring_lock, ExitStack() as stack:
            self._ensure_ready()
            fixed = stack.enter_context(memoryview(getattr(self, "_ring_owner", self)._fixed).cast("B"))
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
        rolling_ring = getattr(self, "_rolling_ring", None)
        if rolling_ring is None and (self.mode not in self._BATCH_MODES or not self._batch_available):
            return super().readinto_batch(requests, priority=priority)
        if not requests:
            return []
        limit = rolling_ring.slot_bytes if rolling_ring else self._fixed_slot_bytes or self._FIXED_BYTES
        windows, physical = self._plan_batch(requests, limit, split=rolling_ring is not None)
        if rolling_ring is not None:
            counts = rolling_ring.read_batch_rolling(
                [(self.fd, w.file_offset, w.read_bytes, 0, w) for w in windows], priority=priority
            )
            for count in counts:
                self._record_read(count)
            self._batch_waves += 1
        else:
            if getattr(self, "_readv_slot_bank", False) and priority == "high":
                windows = self._readv_runs(windows)
            fixed = [w for w in windows if w.read_bytes <= self._fixed_slot_bytes]
            large = [w for w in windows if w.read_bytes > self._fixed_slot_bytes]
            if fixed:
                self._read_waves(fixed, priority, use_fixed=True)
            if large:
                self._read_waves(large, priority, use_fixed=False)
        self._batch_ops += len(requests)
        return physical

    def _plan_batch(
        self, requests: Sequence[tuple[memoryview, int]], limit: int, *, split: bool
    ) -> tuple[list[_PhysicalRead], list[int]]:
        from .packed_storage_alignment import plan_aligned_read

        windows: list[_PhysicalRead] = []
        offsets: list[int] = []
        separate: list[_PhysicalRead] = []
        physical = [0] * len(requests)
        for index in sorted(range(len(requests)), key=lambda i: requests[i][1]):
            buffer, offset = requests[index]
            target = buffer.cast("B")
            if not len(target):
                raise ValueError("Packed batch reads require non-empty destination buffers.")
            aligned = plan_aligned_read(
                offset=offset, nbytes=len(target), file_size=self.alignment.file_size,
                alignment_bytes=self.alignment.alignment_bytes,
            )
            start = aligned.file_offset
            end = start + aligned.read_bytes
            separate_target = aligned.read_bytes == len(target) and (
                getattr(self, "_readv_slot_bank", False) or (
                    getattr(self, "_zero_copy_reads", False)
                    and is_aligned_buffer(target, self.alignment.alignment_bytes)
                )
            )
            if not split and (separate_target or aligned.read_bytes > limit):
                separate.append(_PhysicalRead(start, aligned.read_bytes, [(aligned.payload_offset, target)]))
                physical[index] = aligned.read_bytes
                continue
            # Sorted starts allow extension at the tail, even for nested payloads.
            cursor = max(start, offsets[-1] + windows[-1].read_bytes) if windows else start
            physical[index] = max(0, end - cursor)
            while cursor < end:
                if not windows or cursor > offsets[-1] + windows[-1].read_bytes or windows[-1].read_bytes == limit:
                    windows.append(_PhysicalRead(cursor, 0, []))
                    offsets.append(cursor)
                stop = min(end, offsets[-1] + limit)
                windows[-1].read_bytes = stop - offsets[-1]
                cursor = stop
            part = bisect_right(offsets, start) - 1
            while part < len(windows) and offsets[part] < end:
                window = windows[part]
                first = max(offset, window.file_offset)
                last = min(offset + len(target), window.file_offset + window.read_bytes)
                if first < last:
                    window.parts.append((first - window.file_offset, target[first - offset:last - offset]))
                part += 1
        windows.extend(separate)
        return windows, physical

    def victim_selector(self):
        select = getattr(self._bridge, "mirai_select_victim", None)
        if select is None:
            return None
        select.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_int,
        ]
        select.restype = ctypes.c_int
        return _VictimSelector(select)

    def _ensure_ready(self):
        # The owner and its shard readers share the same c_void_p and lock.
        probe = getattr(self._bridge, "mirai_uring_is_ready", None)
        if probe is None or (self._handle and probe(self._handle)):
            return
        owner = getattr(self, "_ring_owner", self)
        if owner._handle:
            owner._bridge.mirai_uring_close(owner._handle)
            owner._handle.value = None
        if owner.mode in self._BATCH_MODES:
            rc = owner._open_batched(owner._queue_depth)
        elif owner.mode in self._FIXED_MODES:
            rc = owner._open_legacy_fixed()
        else:
            rc = owner._bridge.mirai_uring_open(ctypes.byref(owner._handle))
        if rc < 0:
            raise OSError(-rc, "Could not reopen failed io_uring ring.")

    def _direct_window(self, window):
        return (
            (getattr(self, "_zero_copy_reads", False) or getattr(self, "_readv_slot_bank", False))
            and len(window.parts) == 1 and window.parts[0][0] == 0
            and window.read_bytes == len(window.parts[0][1])
            and window.file_offset % self.alignment.alignment_bytes == 0
            and window.read_bytes % self.alignment.alignment_bytes == 0
            and is_aligned_buffer(window.parts[0][1], self.alignment.alignment_bytes)
        )

    def _readv_runs(self, windows):
        native = getattr(self._bridge, "mirai_uring_readv_contiguous", None)
        if native is None and not hasattr(os, "preadv"):
            return windows
        ordered = sorted(windows, key=lambda w: w.file_offset)
        if any(a.file_offset + a.read_bytes > b.file_offset for a, b in zip(ordered, ordered[1:])):
            # Duplicate and nested requests are valid independent batch operations.
            return windows
        runs = split_contiguous_read_runs(
            [ReadExtent(str(idx), w.file_offset, w.read_bytes) for idx, w in enumerate(ordered)]
        )
        remaining = []
        cursor = 0
        for run in runs:
            group = ordered[cursor:cursor + len(run.extents)]
            cursor += len(group)
            total = run.total_bytes
            if not 2 <= len(group) <= 16 or total > 2**31 - 1:
                remaining.extend(group)
                continue
            direct = [self._direct_window(w) for w in group]
            bounce = sum(w.read_bytes for w, skip in zip(group, direct, strict=True) if not skip)
            if bounce > self._FIXED_BYTES:
                remaining.extend(group)
                continue
            with self._ring_lock, ExitStack() as stack:
                self._ensure_ready()
                if bounce:
                    owner = getattr(self, "_ring_owner", self)
                    if getattr(owner, "_readv_bank", None) is None:
                        limit = owner._readv_pin_limit
                        if limit is None:
                            limit = max(0, pin_budget_bytes() - getattr(owner, "_registered_buffer_bytes", 0))
                        owner._readv_bank = PinnedSlotBank(
                            1, self._FIXED_BYTES, alignment=self.alignment.alignment_bytes, pin_limit=limit
                        )
                    bank = owner._readv_bank
                    slot = bank.acquire_for_io()
                    stack.callback(bank.cancel_or_fail, slot, io_done=True)
                    scratch = bank.buffer(slot)
                views = []
                pos = 0
                for w, skip in zip(group, direct, strict=True):
                    if skip:
                        views.append(w.parts[0][1])
                    else:
                        views.append(scratch[pos:pos + w.read_bytes])
                        pos += w.read_bytes
                offset = group[0].file_offset
                if native is not None:
                    vectors = (_IOVec * len(group))(*(_IOVec(buffer_address(v), len(v)) for v in views))
                    count = native(self._handle, self.fd, vectors, len(group), offset)
                else:
                    count = os.preadv(self.fd, views, offset)
                if count < 0:
                    ready = getattr(self._bridge, "mirai_uring_is_ready", None)
                    if bounce and native is not None and ready is not None and not ready(self._handle):
                        stack.pop_all()
                        bank.cancel_or_fail(slot, io_done=False)
                        _URING_DMA_QUARANTINE.append(bank)
                        owner._readv_bank = None
                        owner._readv_pin_limit = 0
                    raise OSError(-count, "io_uring READV failed.")
                if count != total:
                    raise EOFError(f"Packed READV returned {count} of {total} bytes.")
                if bounce:
                    bank.mark_ready(slot, bytes_read=bounce, expected_bytes=bounce)
                for w, view, skip in zip(group, views, direct, strict=True):
                    if skip:
                        self._record_zero_copy(w.read_bytes)
                    else:
                        w.copy_from(view)
                if bounce:
                    bank.release(slot)
                if bounce and getattr(self, "_zero_copy_reads", False):
                    with self._count_lock:
                        self.zero_copy_fallbacks += direct.count(False)
                self._record_read(count)
                self._batch_waves += 1
        return remaining

    def _read_waves(self, windows: list[_PhysicalRead], priority: str, *, use_fixed: bool) -> None:
        count = len(windows)
        # Use best-effort class (2) for both paths with distinct levels (0 vs 7)
        # so unprivileged Linux processes never hit EPERM from CAP_SYS_NICE RT checks.
        ioprio = (2 << 13) | (0 if priority == "high" else 7)
        wave_limit = min(16, self._queue_depth, self._fixed_slots if use_fixed else self._queue_depth)
        waves_executed = 0
        wave_start = 0
        while wave_start < count:
            wave_windows = windows[wave_start:wave_start + wave_limit]
            wave_count = len(wave_windows)
            direct = [self._direct_window(window) for window in wave_windows]
            arena = getattr(self, "_wave_arena", None)
            if arena is not None and not use_fixed:
                wave_bytes = 0
                for index, window in enumerate(wave_windows):
                    if not direct[index]:
                        wave_bytes += window.read_bytes
                    if index and wave_bytes > arena.max_bytes:
                        wave_count = index
                        wave_windows = wave_windows[:index]
                        direct = direct[:index]
                        break
            bounce_sizes = [w.read_bytes for w, skip in zip(wave_windows, direct, strict=True) if not skip]
            # The batch ABI has a single READ_FIXED flag. Mixed waves can still use
            # registered slot addresses as ordinary READ destinations.
            ops = (MiraiUringReadOp * wave_count)()
            with ExitStack() as stack:
                stack.enter_context(self._ring_lock)
                self._ensure_ready()
                use_fixed = use_fixed and bool(getattr(self, "_ring_owner", self)._fixed_slot_bytes)
                wave_fixed = use_fixed and not any(direct)
                if not use_fixed and bounce_sizes:
                    scratches = iter(stack.enter_context(self._scratch_wave(bounce_sizes)))
                for index, window in enumerate(wave_windows):
                    slot_index = 0
                    if direct[index]:
                        address = buffer_address(window.parts[0][1])
                    elif use_fixed:
                        slot_index = index
                        address = int(self._bridge.mirai_uring_fixed_slot(self._handle, slot_index))
                        if not address:
                            raise RuntimeError("io_uring bridge returned no registered batch slot.")
                    else:
                        address = next(scratches)[1]
                    ops[index].fd = self.fd
                    ops[index].length = window.read_bytes
                    ops[index].offset = window.file_offset
                    ops[index].buffer = address
                    ops[index].result = 0
                    ops[index].ioprio = ioprio
                    ops[index].slot_index = slot_index
                if getattr(self, "_zero_copy_reads", False) and bounce_sizes:
                    with self._count_lock:
                        self.zero_copy_fallbacks += len(bounce_sizes)
                result = self._bridge.mirai_uring_read_batch(
                    self._handle, ops, wave_count, int(wave_fixed)
                )
                if result < 0:
                    raise OSError(-result, f"io_uring batch read failed: {os.strerror(-result)}")
                for index, window in enumerate(wave_windows):
                    read = int(ops[index].result)
                    if read < 0:
                        raise OSError(-read, f"io_uring batch read failed: {os.strerror(-read)}")
                    if read != window.read_bytes:
                        raise EOFError(
                            f"Packed io_uring batch read returned {read} of {window.read_bytes} bytes."
                        )
                    if direct[index]:
                        self._record_zero_copy(read)
                    else:
                        for start, target in window.parts:
                            ctypes.memmove(buffer_address(target), int(ops[index].buffer) + start, len(target))
                    self._record_read(read)
                waves_executed += 1
            wave_start += wave_count
        self._batch_waves += waves_executed

    def _read_aligned(self, buffer: memoryview, offset: int) -> int:
        if getattr(self, "_rolling_ring", None) is not None or not getattr(self, "_handle", None):
            return super()._read_aligned(buffer, offset)
        with self._ring_lock:
            self._ensure_ready()
            address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
            result = self._bridge.mirai_uring_read(self._handle, self.fd, address, len(buffer), offset)
        if result < 0:
            raise OSError(-result, f"io_uring read failed: {os.strerror(-result)}")
        return result

    def close(self) -> None:
        with self._ring_lock:
            if self._owns_ring:
                rolling_ring = getattr(self, "_rolling_ring", None)
                if rolling_ring is not None:
                    rolling_ring.close()
                    self._rolling_ring = None
                if getattr(self, "_handle", None):
                    self._bridge.mirai_uring_close(self._handle)
                    self._handle = ctypes.c_void_p()
                self._readv_bank = None
                super().close()
            else:
                if self.fd >= 0:
                    os.close(self.fd)
                    self.fd = -1


def pin_budget_bytes() -> int:
    try:
        from mirai.core.training.residency.memory_safety import current_memory_safety_policy

        gib = float(current_memory_safety_policy().max_pinned_host_gib)
    except Exception:  # pragma: no cover
        return 0
    return max(0, int(gib * (1024**3)))


@dataclass(frozen=True)
class ReadExtent:
    """Validated file extent mapped into one destination slot segment."""

    name: str
    file_offset: int
    byte_len: int


@dataclass(frozen=True)
class ContiguousReadRun:
    """One contiguous file range satisfied by a single READV operation."""

    file_offset: int
    total_bytes: int
    extents: tuple[ReadExtent, ...]


def split_contiguous_read_runs(
    extents: Sequence[ReadExtent],
    *,
    file_size: int | None = None,
) -> list[ContiguousReadRun]:
    """Group non-overlapping adjacent extents into contiguous file ranges."""
    if not extents:
        return []
    ordered = sorted(extents, key=lambda e: (e.file_offset, e.byte_len))
    for ext in ordered:
        if type(ext.file_offset) is not int or type(ext.byte_len) is not int:
            raise ValueError("ReadExtent offset and length must be integers.")
        if ext.file_offset < 0 or ext.byte_len <= 0:
            raise ValueError(f"Invalid ReadExtent {ext.name!r}: offset={ext.file_offset}, len={ext.byte_len}.")
        if file_size is not None and ext.file_offset + ext.byte_len > file_size:
            raise ValueError(f"ReadExtent {ext.name!r} exceeds file size {file_size}.")
    runs: list[ContiguousReadRun] = []
    current_group: list[ReadExtent] = [ordered[0]]
    run_start = ordered[0].file_offset
    run_end = ordered[0].file_offset + ordered[0].byte_len
    for ext in ordered[1:]:
        if ext.file_offset < run_end:
            raise ValueError(f"Overlapping ReadExtent {ext.name!r} at offset {ext.file_offset}.")
        if ext.file_offset == run_end:
            current_group.append(ext)
            run_end += ext.byte_len
        else:
            runs.append(ContiguousReadRun(run_start, run_end - run_start, tuple(current_group)))
            current_group = [ext]
            run_start = ext.file_offset
            run_end = ext.file_offset + ext.byte_len
    runs.append(ContiguousReadRun(run_start, run_end - run_start, tuple(current_group)))
    return runs


class SlotState:
    """Explicit lifetime states preventing premature reuse or partial publication."""

    FREE = "FREE"
    FILLING_IO = "FILLING_IO"
    READY = "READY"
    IN_USE_H2D = "IN_USE_H2D"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class PinnedSlotBank:
    """Preallocated slot bank enforcing FREE -> FILLING_IO -> READY -> IN_USE_H2D -> FREE."""

    def __init__(
        self, slot_count: int, slot_bytes: int, *, alignment: int = 0, pin_limit: int | None = None
    ) -> None:
        if type(slot_count) is not int or slot_count < 1:
            raise ValueError("slot_count must be a positive integer.")
        if type(slot_bytes) is not int or slot_bytes < 1:
            raise ValueError("slot_bytes must be a positive integer.")
        self.slot_count = slot_count
        self.slot_bytes = slot_bytes
        self._states: list[str] = [SlotState.FREE] * slot_count
        if alignment:
            import torch

            self._buffers = []
            remaining = pin_budget_bytes()
            if pin_limit is not None:
                remaining = min(remaining, pin_limit)
            size = slot_bytes + alignment - 1
            for _ in range(slot_count):
                if size <= remaining and torch.cuda.is_available():
                    try:
                        storage = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
                    except (RuntimeError, MemoryError):
                        pass
                    else:
                        remaining -= size
                        start = -storage.data_ptr() % alignment
                        self._buffers.append(storage[start:start + slot_bytes].numpy())
                        continue
                self._buffers.append(allocate_aligned_uint8_tensor(slot_bytes, alignment).numpy())
        else:
            self._buffers = [bytearray(slot_bytes) for _ in range(slot_count)]
        self._generations: list[int] = [0] * slot_count

    def state(self, slot_idx: int) -> str:
        if not 0 <= slot_idx < self.slot_count:
            raise IndexError(f"slot_idx {slot_idx} out of range.")
        return self._states[slot_idx]

    def buffer(self, slot_idx: int) -> memoryview:
        if not 0 <= slot_idx < self.slot_count:
            raise IndexError(f"slot_idx {slot_idx} out of range.")
        return memoryview(self._buffers[slot_idx])

    def acquire_for_io(self) -> int:
        for i, st in enumerate(self._states):
            if st == SlotState.FREE:
                self._states[i] = SlotState.FILLING_IO
                self._generations[i] += 1
                return i
        raise RuntimeError("No free slot available in PinnedSlotBank.")

    def mark_ready(
        self,
        slot_idx: int,
        *,
        bytes_read: int,
        expected_bytes: int,
        expected_generation: int | None = None,
    ) -> None:
        cur = self.state(slot_idx)
        if expected_generation is not None and self._generations[slot_idx] != expected_generation:
            raise RuntimeError(
                f"Stale completion for slot {slot_idx}: got generation {expected_generation}, "
                f"current is {self._generations[slot_idx]}."
            )
        if cur != SlotState.FILLING_IO:
            raise RuntimeError(f"Slot {slot_idx} cannot become READY from state {cur}.")
        if bytes_read != expected_bytes:
            self._states[slot_idx] = SlotState.FREE
            raise OSError(f"Short read into slot {slot_idx}: got {bytes_read}, expected {expected_bytes}.")
        self._states[slot_idx] = SlotState.READY

    def begin_h2d(self, slot_idx: int) -> memoryview:
        if self.state(slot_idx) != SlotState.READY:
            raise RuntimeError(f"Slot {slot_idx} must be READY before H2D copy, got {self._states[slot_idx]}.")
        self._states[slot_idx] = SlotState.IN_USE_H2D
        return memoryview(self._buffers[slot_idx])

    def release(self, slot_idx: int) -> None:
        if self.state(slot_idx) not in (SlotState.IN_USE_H2D, SlotState.READY, SlotState.CANCELLED, SlotState.ERROR):
            raise RuntimeError(f"Cannot release slot {slot_idx} from state {self._states[slot_idx]}.")
        self._states[slot_idx] = SlotState.FREE

    def cancel_or_fail(self, slot_idx: int, *, cancelled: bool = False, io_done: bool = False) -> None:
        cur = self.state(slot_idx)
        if cur == SlotState.FREE:
            return
        if cur == SlotState.IN_USE_H2D:
            raise RuntimeError(
                f"Cannot cancel or reclaim slot {slot_idx} while H2D copy is in flight; "
                "call release() after H2D completion."
            )
        self._states[slot_idx] = SlotState.CANCELLED if cancelled else SlotState.ERROR
        # Only reclaim immediately when already READY or once I/O is confirmed done;
        # keep FILLING_IO / CANCELLED / ERROR deferred until io_done=True or release().
        if cur == SlotState.READY or io_done:
            self._states[slot_idx] = SlotState.FREE

    def read_runs_fallback(
        self,
        fd: int,
        slot_idx: int,
        runs: Sequence[ContiguousReadRun],
    ) -> int:
        """Explicit Python fallback performing contiguous pread-style reads into the slot."""
        if self.state(slot_idx) != SlotState.FILLING_IO:
            raise RuntimeError(f"Slot {slot_idx} must be in FILLING_IO before reading.")
        gen = self._generations[slot_idx]
        total_expected = sum(run.total_bytes for run in runs)
        if total_expected > self.slot_bytes:
            self.cancel_or_fail(slot_idx, io_done=True)
            raise ValueError(f"Combined run size {total_expected} exceeds slot capacity {self.slot_bytes}.")
        view = memoryview(self._buffers[slot_idx])
        cursor = 0
        try:
            for run in runs:
                data = os.pread(fd, run.total_bytes, run.file_offset) if hasattr(os, "pread") else _pread_seek(fd, run.total_bytes, run.file_offset)
                if len(data) != run.total_bytes:
                    raise OSError(f"Short read at offset {run.file_offset}: {len(data)} != {run.total_bytes}.")
                view[cursor:cursor + run.total_bytes] = data
                cursor += run.total_bytes
        except Exception:
            self.cancel_or_fail(slot_idx, io_done=True)
            raise
        self.mark_ready(
            slot_idx,
            bytes_read=cursor,
            expected_bytes=total_expected,
            expected_generation=gen,
        )
        return cursor


_PREAD_SEEK_LOCKS_GUARD = threading.Lock()
_PREAD_SEEK_LOCKS: dict[int, threading.Lock] = {}


def _get_fd_lock(fd: int) -> threading.Lock:
    with _PREAD_SEEK_LOCKS_GUARD:
        lock = _PREAD_SEEK_LOCKS.get(fd)
        if lock is None:
            lock = threading.Lock()
            _PREAD_SEEK_LOCKS[fd] = lock
        return lock


def _pread_seek(fd: int, count: int, offset: int) -> bytes:
    with _get_fd_lock(fd):
        os.lseek(fd, offset, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = count
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)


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


class ReplicaAwareDeviceDispatcher:
    """Dynamic least-estimated-finish-time dispatcher over immutable shard replicas.

    For shards replicated across two or more storage devices (e.g. a 1-5% straggler
    set mirrored between a primary and secondary SSD), selects whichever candidate
    minimizes ``(inflight_bytes[dev] + read_bytes) / bandwidth_gbps[dev]``.
    Optional local profiles also price setup latency and shared controller
    traffic. Bandwidth uses decimal gigabytes per second.
    """

    def __init__(
        self, device_bandwidth_gbps: Mapping[int, float] | None = None, *, plan: ReplicaIOPlan | None = None
    ) -> None:
        self._lock = threading.Lock()
        self.plan = plan
        self._queued_ops: dict[int, int] = {}
        self._controller_bytes: dict[str, int] = {}
        self._issued: dict[int, int] = {}
        self._bw: dict[int, float] = {
            int(dev): max(1e-3, float(bw))
            for dev, bw in (device_bandwidth_gbps or {}).items()
        }
        self._inflight_bytes: dict[int, int] = {}
        if plan is not None:
            self._bw.update({dev: lane.bandwidth_gbps for dev, lane in plan.lanes.items()})
        self._dispatches = 0
        self._replica_redirects = 0

    def set_device_bandwidth(self, device_id: int, bandwidth_gbps: float) -> None:
        with self._lock:
            self._bw[int(device_id)] = max(1e-3, float(bandwidth_gbps))

    def select_and_reserve(
        self,
        candidates: Sequence[tuple[int, Path]],
        read_bytes: int,
    ) -> tuple[int, Path]:
        if not candidates:
            raise ValueError("Replica dispatcher requires at least one candidate (device_id, path).")
        nbytes = max(1, int(read_bytes))
        with self._lock:
            best_idx = 0
            best_score: tuple[float, float, float, int] | None = None
            for idx, (dev_raw, _path) in enumerate(candidates):
                dev = int(dev_raw)
                bw = self._bw.get(dev, 1.0)
                queued = self._inflight_bytes.get(dev, 0)
                eta = float(queued + nbytes) / bw
                if self.plan is not None:
                    lane = self.plan.lanes[dev]
                    bus = self._controller_bytes.get(lane.controller, 0)
                    # Bytes / decimal GB/s is nanoseconds. Charge setup per queued extent.
                    service = lane.latency_us * 1000 * (1 + self._queued_ops.get(dev, 0))
                    eta = max(eta + service, (bus + nbytes) / lane.controller_gbps + lane.latency_us * 1000)
                # Break ties across waves too, including small alignment tails.
                served = self._issued.get(dev, 0) / bw if self.plan is not None else 0.0
                score = (eta, -bw, served, idx)
                if best_score is None or score < best_score:
                    best_score = score
                    best_idx = idx
            chosen_dev, chosen_path = int(candidates[best_idx][0]), candidates[best_idx][1]
            self._inflight_bytes[chosen_dev] = self._inflight_bytes.get(chosen_dev, 0) + nbytes
            if self.plan is not None:
                controller = self.plan.lanes[chosen_dev].controller
                self._controller_bytes[controller] = self._controller_bytes.get(controller, 0) + nbytes
                self._queued_ops[chosen_dev] = self._queued_ops.get(chosen_dev, 0) + 1
                self._issued[chosen_dev] = self._issued.get(chosen_dev, 0) + nbytes
            self._dispatches += 1
            if best_idx > 0:
                self._replica_redirects += 1
            return chosen_dev, chosen_path

    def release(self, device_id: int, read_bytes: int) -> None:
        dev = int(device_id)
        nbytes = max(1, int(read_bytes))
        with self._lock:
            remaining = self._inflight_bytes.get(dev, 0) - nbytes
            if self.plan is not None:
                controller = self.plan.lanes[dev].controller
                self._controller_bytes[controller] -= nbytes
                self._queued_ops[dev] -= 1
            if remaining > 0:
                self._inflight_bytes[dev] = remaining
            else:
                self._inflight_bytes.pop(dev, None)

    @contextmanager
    def dispatch(
        self,
        candidates: Sequence[tuple[int, Path]],
        read_bytes: int,
    ) -> Iterator[tuple[int, Path]]:
        chosen_dev, chosen_path = self.select_and_reserve(candidates, read_bytes)
        try:
            yield chosen_dev, chosen_path
        finally:
            self.release(chosen_dev, read_bytes)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "replica_dispatches": int(self._dispatches),
                "replica_redirects": int(self._replica_redirects),
                "replica_inflight_bytes": sum(self._inflight_bytes.values()),
                **{f"replica_lane_{lane}_bytes": size for lane, size in self._issued.items()},
            }
