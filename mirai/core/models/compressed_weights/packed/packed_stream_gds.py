"""Strict optional GPUDirect Storage reads for packed expert ranges."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
import threading
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
    GDS_STORAGE_ALIGNMENT_BYTES,
    plan_aligned_read,
    read_safetensors_storage_alignment,
)
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedCudaTransfer

from .fixed_cuda_arena import ArenaGenerationMismatchError, ArenaSlotLease, FixedCudaArena
from .packed_trace import PackedTraceOverflow, _request


_GDS_OPEN_LOCK = threading.Lock()
_DEMAND_JOIN_SECONDS = 0.010
_LOOKAHEAD_COUNTERS = ("hits", "misses", "evictions", "cancels", "dropped_busy", "joins", "timeouts")
# A reader can be collected while cuFile still owns its destination pointers.
_GDS_DMA_QUARANTINE: list[tuple[Any, ...]] = []
_NATIVE_REQUIRED = (
    "Native P2P GPUDirect Storage requires a supported Data Center GPU and nvidia-fs. "
    "Consumer GeForce and compatibility-mode hosts require "
    "memory.packed_stream_gds_allow_compat=true for debug/compat validation."
)


class GdsUnavailableError(RuntimeError):
    """Raised when explicit GDS mode cannot prove a direct storage path."""


def validate_gds_options(backend: str, depth: int, slots: int, allow_compat: bool) -> None:
    if type(depth) is not int or (depth != 0 and not 2 <= depth <= 128):
        raise ValueError("GDS batch depth must be 0 or an integer between 2 and 128.")
    if type(slots) is not int or not 0 <= slots <= 64:
        raise ValueError("GDS VRAM lookahead slots must be an integer between 0 and 64.")
    if type(allow_compat) is not bool:
        raise ValueError("GDS allow_compat must be a bool.")
    if backend != "gds" and (depth or slots or allow_compat):
        raise ValueError("GDS batch, VRAM lookahead, and compatibility options require backend 'gds'.")


@dataclass(frozen=True)
class GdsBatchReadRequest:
    shard: str
    offset: int
    nbytes: int
    destination: Any | None = None


class GdsBatchStatus(IntEnum):
    WAITING = 0
    PENDING = 1
    INVALID = 2
    CANCELED = 3
    COMPLETE = 4
    TIMEOUT = 5
    FAILED = 6


@dataclass(frozen=True)
class GdsBatchEvent:
    op_index: int
    status: int
    ret: int


@dataclass(frozen=True)
class GdsBatchOp:
    file_slot: int
    flags: int
    devptr_base: int
    file_offset: int
    devptr_offset: int
    size: int


class CuFileBatchBackend(Protocol):
    @property
    def compat_mode(self) -> bool: ...

    def open(self, max_batch_depth: int, allow_compat: bool) -> None: ...
    def register_fd(self, fd: int) -> int: ...
    def submit(self, ops: Sequence[GdsBatchOp]) -> int: ...
    def get_status(self, min_nr: int, max_nr: int, timeout_ms: int) -> Sequence[GdsBatchEvent]: ...
    def cancel(self) -> None:
        """Cancel and drain all operations before permitting device storage reuse."""
        ...

    def close(self) -> None: ...


class _CBatchOp(ctypes.Structure):
    _fields_ = [
        ("file_slot", ctypes.c_int32), ("flags", ctypes.c_int32),
        ("devptr_base", ctypes.c_uint64), ("file_offset", ctypes.c_uint64),
        ("devptr_offset", ctypes.c_uint64), ("size", ctypes.c_uint64),
    ]


class _CBatchEvent(ctypes.Structure):
    _fields_ = [
        ("op_index", ctypes.c_int32), ("status", ctypes.c_int32), ("ret", ctypes.c_int64),
    ]


class _CuFileError(ctypes.Structure):
    _fields_ = [("err", ctypes.c_int), ("cuda_err", ctypes.c_int)]


@lru_cache(maxsize=1)
def _cufile_force_compat_query():
    for soname in ("libcufile.so.0", "libcufile.so"):
        try:
            query = ctypes.CDLL(soname).cuFileGetParameterBool
        except OSError:
            continue
        query.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_bool))
        query.restype = _CuFileError
        return query
    raise OSError("Could not load libcufile for the compatibility query.")


class CtypesCuFileBatchBackend:
    def __init__(self) -> None:
        path = os.environ.get("MIRAI_PACKED_GDS_BATCH_LIBRARY")
        if sys.platform != "linux" or not path:
            raise GdsUnavailableError("Batched GDS requires Linux and MIRAI_PACKED_GDS_BATCH_LIBRARY.")
        integer, handle = ctypes.c_int, ctypes.c_void_p
        output = ctypes.POINTER(integer)
        signatures = {
            "open": (integer, integer, ctypes.POINTER(handle), output),
            "register_fd": (handle, integer, output),
            "max_op_bytes": (handle, ctypes.POINTER(ctypes.c_uint64)),
            "submit": (handle, ctypes.POINTER(_CBatchOp), integer, output),
            "get_status": (handle, integer, integer, ctypes.POINTER(_CBatchEvent), output, integer),
            "cancel": (handle,),
            "close": (handle,),
        }
        try:
            self._library = ctypes.CDLL(path)
            self._functions = {}
            for name, signature in signatures.items():
                function = getattr(self._library, f"mirai_gds_batch_{name}")
                function.argtypes = signature
                function.restype = integer
                self._functions[name] = function
        except (OSError, AttributeError) as exc:
            raise GdsUnavailableError(f"Could not load the batched GDS shim: {exc}") from exc
        self._handle = handle()
        self._lock = threading.RLock()
        self._compat_mode = False
        self.max_op_bytes = 0

    @property
    def compat_mode(self) -> bool:
        return self._compat_mode

    def _checked(self, name: str, *args: Any) -> None:
        result = self._functions[name](*args)
        if result < 0:
            raise OSError(-result, f"Batched GDS {name}: {os.strerror(-result)}")

    def open(self, max_batch_depth: int, allow_compat: bool) -> None:
        with self._lock:
            if self._handle:
                raise RuntimeError("The cuFile batch backend is already open.")
            mode = ctypes.c_int()
            try:
                self._checked("open", max_batch_depth, allow_compat, ctypes.byref(self._handle), ctypes.byref(mode))
                limit = ctypes.c_uint64()
                self._checked("max_op_bytes", self._handle, ctypes.byref(limit))
            except OSError as exc:
                self.close()
                reason = {
                    errno.ENOENT: "libcufile could not be loaded.",
                    errno.ENOSYS: "libcufile is missing a required cuFile API symbol.",
                    errno.EOPNOTSUPP: f"The host or cuFile compatibility policy is unsupported. {_NATIVE_REQUIRED}",
                    errno.ENOMEM: "Could not allocate the batch handle.",
                    errno.EIO: "cuFile driver initialization, properties, or batch setup failed.",
                }.get(exc.errno, str(exc))
                raise GdsUnavailableError(f"Could not open the cuFile batch queue. {reason}") from exc
            self._compat_mode = bool(mode.value)
            self.max_op_bytes = limit.value

    def register_fd(self, fd: int) -> int:
        slot = ctypes.c_int()
        with self._lock:
            self._checked("register_fd", self._handle, fd, ctypes.byref(slot))
        return slot.value

    def submit(self, ops: Sequence[GdsBatchOp]) -> int:
        items = (_CBatchOp * len(ops))(*(
            _CBatchOp(op.file_slot, op.flags, op.devptr_base, op.file_offset, op.devptr_offset, op.size)
            for op in ops
        ))
        submitted = ctypes.c_int()
        with self._lock:
            self._checked("submit", self._handle, items, len(items), ctypes.byref(submitted))
        return submitted.value

    def get_status(self, min_nr: int, max_nr: int, timeout_ms: int) -> list[GdsBatchEvent]:
        events = (_CBatchEvent * max_nr)()
        count = ctypes.c_int()
        with self._lock:
            self._checked("get_status", self._handle, min_nr, max_nr, events, ctypes.byref(count), timeout_ms)
        return [GdsBatchEvent(event.op_index, event.status, event.ret) for event in events[:count.value]]

    def cancel(self) -> None:
        with self._lock:
            self._checked("cancel", self._handle)

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._checked("close", self._handle)
                self._handle = ctypes.c_void_p()


@dataclass(frozen=True)
class GdsLookaheadLease:
    key: Hashable
    generation: int


@dataclass
class _LookaheadEntry:
    generation: int
    resources: ExitStack
    cancelled: threading.Event
    arena_lease: ArenaSlotLease | None
    state: str = "pending"
    transfer: PackedCudaTransfer | None = None
    demand_lease: GdsLookaheadLease | None = None
    pending_consumer: Any | None = None
    waiters: int = 0


class GdsVramLookaheadCache:
    """Bounded LRU of speculative transfers, with exclusive demand leases."""

    def __init__(self, slots: int, *, arena: Any = None, stream: Any = None) -> None:
        if type(slots) is not int or not 1 <= slots <= 64:
            raise ValueError("GDS lookahead cache requires 1 to 64 slots.")
        self._slots = slots
        self._arena = arena
        self._stream = stream
        self._lock = threading.RLock()
        self._drained = threading.Condition(self._lock)
        self._entries: dict[Hashable, _LookaheadEntry] = {}
        self._generation = 0
        self._closed = False
        self._clearing = False
        self._demand = 0
        self._stats = dict.fromkeys(_LOOKAHEAD_COUNTERS, 0)

    def _remove(self, key: Hashable) -> None:
        entry = self._entries.pop(key)
        try:
            entry.resources.close()
        finally:
            self._drained.notify_all()

    def _evict_idle(self, *, preserve_waiters: bool = True) -> bool:
        for key, entry in self._entries.items():
            if entry.state == "ready" and not (preserve_waiters and entry.waiters):
                self._remove(key)
                self._stats["evictions"] += 1
                return True
        return False

    def submit_lookahead(
        self,
        key: Hashable,
        loader_fn: Callable[[], PackedCudaTransfer] | None = None,
        *,
        load_into: Callable[[Any, threading.Event], PackedCudaTransfer | None] | None = None,
    ) -> bool:
        """Load on the calling worker and publish only if the reservation survives."""
        if (loader_fn is None) == (load_into is None):
            raise ValueError("Provide one GDS lookahead loader.")
        with self._lock:
            if self._closed or self._clearing or key in self._entries:
                return False
            if self._demand:
                self.note_busy()
                return False
            if len(self._entries) == self._slots and not self._evict_idle():
                self.note_busy()
                return False
            with ExitStack() as resources:
                lease = None
                if self._arena is not None:
                    lease = resources.enter_context(self._arena.lease_checked(self._stream, wait=False))
                    if lease is None:
                        self.note_busy()
                        return False
                self._generation += 1
                entry = _LookaheadEntry(self._generation, resources.pop_all(), threading.Event(), lease)
                self._entries[key] = entry
        transfer = None
        try:
            if load_into is not None:
                transfer = load_into(None if lease is None else lease.storage, entry.cancelled)
            else:
                transfer = loader_fn()
        finally:
            with self._lock:
                if transfer is None or entry.cancelled.is_set():
                    self._remove(key)
                else:
                    entry.transfer = transfer
                    entry.state = "ready"
                    self._drained.notify_all()
        return transfer is not None and not entry.cancelled.is_set()

    def acquire_rows(self, field, indices, *, allow_wait):
        """Prefer the largest ready intersection and join at most one producer per demand."""
        with self._lock:
            exact = (field, indices)
            entry = self._entries.get(exact)
            if entry is not None and entry.state == "ready" and not entry.cancelled.is_set():
                return self.acquire_demand(exact)
            wanted = set(indices)
            best, score = None, (False, 0)
            for key, entry in self._entries.items():
                if not isinstance(key, tuple) or len(key) != 2 or key[0] != field or entry.cancelled.is_set():
                    continue
                ready = entry.state == "ready"
                if not ready and not (allow_wait and entry.state == "pending"):
                    continue
                count = len(wanted.intersection(key[1]))
                if count and (ready, count) > score:
                    best, score = key, (ready, count)
            if best is not None:
                return self.acquire_demand(best)
            if allow_wait:
                self._stats["misses"] += 1
            return None

    def acquire_demand(self, key: Hashable) -> tuple[Any, Any, GdsLookaheadLease] | None:
        with self._drained:
            entry = self._entries.get(key)
            if self._closed or self._clearing or entry is None or entry.cancelled.is_set():
                self._stats["misses"] += 1
                return None
            joining = entry.state == "pending"
            if joining:
                # Only wait on the exact producer already holding a slot. The condition
                # releases the cache lock while the producer submits and publishes.
                entry.waiters += 1
                try:
                    completed = self._drained.wait_for(
                        lambda: self._closed or self._clearing or entry.cancelled.is_set()
                        or self._entries.get(key) is not entry or entry.state not in ("pending", "pinned"),
                        timeout=_DEMAND_JOIN_SECONDS,
                    )
                finally:
                    entry.waiters -= 1
                if not completed:
                    self._stats["timeouts"] += 1
                    if not entry.waiters and entry.state == "pending":
                        self._cancel(entry)
            if (self._closed or self._clearing or entry.cancelled.is_set()
                    or self._entries.get(key) is not entry or entry.state != "ready"):
                self._stats["misses"] += 1
                return None
            if entry.arena_lease is not None:
                entry.arena_lease.assert_valid("GDS lookahead demand")
            lease = GdsLookaheadLease(key, entry.generation)
            entry.demand_lease = lease
            entry.state = "pinned"
            self._entries[key] = self._entries.pop(key)
            self._stats["hits"] += 1
            self._stats["joins"] += int(joining)
            return entry.transfer.tensor, entry.transfer.ready, lease

    def release_slot(self, slot_lease: GdsLookaheadLease, *, quarantine: Any | None = None) -> None:
        with self._lock:
            entry = self._entries.get(slot_lease.key)
            if entry is None or entry.generation != slot_lease.generation or entry.demand_lease is not slot_lease:
                raise ArenaGenerationMismatchError("GDS lookahead demand lease is stale.")
            entry.demand_lease = None
            entry.pending_consumer = quarantine
            entry.state = "ready" if quarantine is None else "quarantined"
            if entry.cancelled.is_set() and quarantine is None:
                self._remove(slot_lease.key)
            self._drained.notify_all()

    def invalidate(self) -> None:
        """Cancel producers and defer pinned slot retirement until the consumer releases it."""
        with self._lock:
            self.reclaim_for_demand(count=self._slots)
            for entry in self._entries.values():
                if entry.state == "pinned":
                    entry.cancelled.set()
            self._drained.notify_all()

    def _cancel(self, entry):
        entry.cancelled.set()
        self._stats["cancels"] += 1
        self._stats["evictions"] += 1
        self._drained.notify_all()

    def reclaim_for_demand(self, count: int = 1, *, preserve_waiters: bool = False) -> None:
        with self._lock:
            for entry in self._entries.values():
                if preserve_waiters and entry.waiters:
                    continue
                if entry.state == "pending" and not entry.cancelled.is_set():
                    self._cancel(entry)
            for _ in range(count):
                if not self._evict_idle(preserve_waiters=preserve_waiters):
                    break

    def note_busy(self) -> None:
        with self._lock:
            self._stats["dropped_busy"] += 1

    @contextmanager
    def prioritize_demand(self):
        with self._lock:
            self._demand += 1
            self.reclaim_for_demand(count=0, preserve_waiters=True)
        try:
            yield
        finally:
            with self._lock:
                self._demand -= 1

    def clear(self) -> None:
        with self._drained:
            if self._clearing:
                self._drained.wait_for(lambda: not self._clearing)
                return
            self._clearing = True
            try:
                self.reclaim_for_demand(count=self._slots)
                self._drained.wait_for(
                    lambda: all(e.state in {"ready", "quarantined"} for e in self._entries.values())
                )
                first_exc: BaseException | None = None
                quarantined_entries: list[Any] = []
                for key in tuple(self._entries):
                    entry = self._entries[key]
                    consumer = entry.pending_consumer
                    if consumer is not None:
                        try:
                            consumer.synchronize()
                        except BaseException as exc:
                            if first_exc is None:
                                first_exc = exc
                            quarantined_entries.append(entry)
                            continue
                    self._remove(key)
                if self._arena is not None:
                    try:
                        self._arena.synchronize()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                        quarantined_entries.extend(self._entries.values())
                if first_exc is not None:
                    _GDS_DMA_QUARANTINE.append(
                        (self, self._arena, self._stream, tuple(quarantined_entries), dict(self._entries))
                    )
                    raise first_exc
            finally:
                self._clearing = False
                self._drained.notify_all()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            try:
                self.clear()
            except BaseException:
                _GDS_DMA_QUARANTINE.append((self, self._arena, self._stream, dict(self._entries)))
                raise
            self._arena = None
            self._stream = None

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "gds_vram_lookahead_slots": self._slots,
                "gds_vram_lookahead_active_slots": len(self._entries),
                **{f"gds_vram_lookahead_{name}": count for name, count in self._stats.items()},
            }


class _SpeculationCancelled(GdsUnavailableError):
    pass


class _GdsCompletion:
    """Keep KvikIO arguments alive and validate the byte count once at consumption."""

    def __init__(self, event, pending, buffer, validate):
        self.event = event
        self._request = (pending, buffer, validate)
        self._error = None
        self._lock = threading.Lock()

    def check(self, *, retire=False):
        with self._lock:
            if retire and self._request is None:
                return
            if self._request is not None:
                pending, _, validate = self._request
                try:
                    validate(int(pending.check_bytes_done()))
                except BaseException as exc:
                    self._error = exc
                finally:
                    self._request = None
            if self._error is not None and not retire:
                raise self._error

    def wait(self, stream=None):
        self.event.wait(stream)
        self.check()

    def synchronize(self):
        self.event.synchronize()
        self.check()

    def query(self):
        if not self.event.query():
            return False
        self.check()
        return True


def check_gds_destinations(transfers):
    """Destination streams already wait on the copy events. Validate only the storage reads."""
    for transfer in transfers:
        if isinstance(transfer.ready, _GdsCompletion):
            transfer.ready.check()


@dataclass
class _GdsSlot:
    stream: Any | None = None
    buffer: Any | None = None
    busy: bool = False
    released_event: Any | None = None
    quarantined: bool = False
    d2d_event: Any | None = None
    completion: _GdsCompletion | None = None

    def retire_read(self):
        if self.completion is not None:
            completion, self.completion = self.completion, None
            completion.check(retire=True)

    def drain_d2d(self):
        if self.d2d_event is not None:
            if not self.d2d_event.query():
                self.d2d_event.synchronize()
            self.d2d_event = None


class KvikioGdsReader:
    """Read shard ranges into CUDA storage through KvikIO or batched cuFile."""

    def __init__(
        self, shard_paths: Mapping[str, Path], *, slots: int, slot_bytes: int,
        allow_compat: bool = False, batch_depth: int = 0, vram_lookahead_slots: int = 0,
        batch_backend: CuFileBatchBackend | None = None, allow_mock_device: bool = False,
    ) -> None:
        validate_gds_options("gds", batch_depth, vram_lookahead_slots, allow_compat)
        if slots < 1 or slot_bytes < GDS_STORAGE_ALIGNMENT_BYTES or slot_bytes % GDS_STORAGE_ALIGNMENT_BYTES:
            raise ValueError("GPUDirect Storage requires a positive number of aligned destination slots.")
        if batch_backend is not None and not batch_depth:
            raise ValueError("An injected GDS batch backend requires a nonzero batch depth.")
        if batch_depth and batch_backend is None:
            batch_backend = CtypesCuFileBatchBackend()
        self._allow_mock_device = batch_backend is not None and not isinstance(
            batch_backend, CtypesCuFileBatchBackend,
        ) and (allow_mock_device is True or getattr(batch_backend, "allow_mock_device", False) is True)
        self._kvikio = None
        if not self._allow_mock_device:
            try:
                import kvikio
                import kvikio.cufile_driver
                import kvikio.defaults
            except (ImportError, OSError) as exc:
                raise GdsUnavailableError(
                    "memory.packed_stream_backend='gds' requires optional "
                    "'kvikio-cu12' (or the matching CUDA major)."
                ) from exc
            self._kvikio = kvikio
            self._driver = kvikio.cufile_driver
            self._defaults = kvikio.defaults
        self.batch_depth = batch_depth
        self._batch_backend = None
        self._batch_fds: dict[str, int] = {}
        self._batch_file_slots: dict[str, int] = {}
        self._batch_lock = threading.Lock()
        self._drain_failed = False
        self._quarantined_buffers: tuple[Any, ...] = ()
        self._batch_stats = dict.fromkeys(
            ("submits", "ops", "partial_polls", "cancels", "errors", "borrowed_zero_d2d_ops"),
            0,
        )
        self._compat_mode_active = False
        self._lookahead_slots = vram_lookahead_slots
        self._lookahead_lock = threading.Lock()
        self._lookahead: GdsVramLookaheadCache | None = None
        self._files: dict[str, Any] = {}
        self._file_sizes: dict[str, int] = {}
        self._closed = False
        self._stats_lock = threading.Lock()
        self._speculative_slot = slots if vram_lookahead_slots and not batch_depth else None
        self._slots = [_GdsSlot() for _ in range(max(slots, batch_depth) + (self._speculative_slot is not None))]
        self._slot_bytes = slot_bytes
        self._raw_arena = not self._allow_mock_device and os.environ.get("MIRAI_PACKED_CUDA_ARENA", "") == "raw"
        self._arena = None
        self._arena_lock = threading.Lock()
        self._slot_device: int | None = None
        self._slot_condition = threading.Condition()
        self._borrowed_slots_by_thread: dict[int, int] = {}
        self._async_ops = 0
        self._read_ops = 0
        self._read_bytes = 0
        self._metadata_read_bytes = 0
        self._requested_bytes = 0
        self._overread_bytes = 0
        self._read_seconds = 0.0
        self._trimmed_ops = 0

        try:
            if self._allow_mock_device:
                for name, path in shard_paths.items():
                    self._inspect_shard(name, path)
            else:
                with _GDS_OPEN_LOCK:
                    self._open_shards(shard_paths, allow_compat)
            if batch_depth:
                assert batch_backend is not None
                batch_backend.open(batch_depth, allow_compat)
                self._batch_backend = batch_backend
                batch_compat = self._batch_backend.compat_mode
                if type(batch_compat) is not bool or (batch_compat and not allow_compat):
                    raise GdsUnavailableError(_NATIVE_REQUIRED)
                if self._compat_mode_active and not batch_compat:
                    raise GdsUnavailableError("The cuFile batch queue cannot use the active compatibility path.")
                self._compat_mode_active = batch_compat
                flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                if not batch_compat and not self._allow_mock_device:
                    flags |= os.O_DIRECT
                for name, path in shard_paths.items():
                    fd = os.open(path, flags)
                    self._batch_fds[name] = fd
                    self._batch_file_slots[name] = self._batch_backend.register_fd(fd)
        except Exception:
            self.close()
            raise

    @property
    def allows_cpu_batch(self) -> bool:
        return self._allow_mock_device

    @property
    def vram_lookahead_enabled(self) -> bool:
        return self._lookahead_slots > 0

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    def lookahead_cache(self, device: Any, stream: Any) -> GdsVramLookaheadCache:
        if not self.vram_lookahead_enabled:
            raise ValueError("GDS VRAM lookahead is disabled.")
        with self._lookahead_lock:
            if self._closed:
                raise RuntimeError("GPUDirect Storage reader is closed.")
            if self._lookahead is None:
                arena = None if stream is None else FixedCudaArena(
                    device=device, slots=self._lookahead_slots, slot_bytes=self._slot_bytes,
                    alignment=GDS_STORAGE_ALIGNMENT_BYTES,
                )
                self._lookahead = GdsVramLookaheadCache(self._lookahead_slots, arena=arena, stream=stream)
            return self._lookahead

    def invalidate_lookahead(self) -> None:
        with self._lookahead_lock:
            if self._lookahead is not None:
                self._lookahead.invalidate()

    def cancel_lookahead(self) -> None:
        cache = self._lookahead
        if cache is not None:
            cache.reclaim_for_demand(count=0)

    def _open_shards(self, shard_paths: Mapping[str, Path], allow_compat: bool) -> None:
        try:
            mode = self._defaults.get("compat_mode")
            mode_name = getattr(mode, "name", mode)
            if type(mode) is not bool and mode_name not in ("ON", "OFF", "AUTO"):
                raise ValueError("KvikIO compatibility mode is unknown.")
            kvikio_compat = mode is True or mode_name == "ON"
            if mode_name == "AUTO":
                preferred = getattr(self._defaults, "is_compat_mode_preferred", None)
                if preferred is not None:
                    kvikio_compat = preferred()
                    if type(kvikio_compat) is not bool:
                        raise ValueError("KvikIO's effective compatibility mode is unknown.")
            self._driver.initialize()
            native = self._driver.get("is_gds_available")
            driver_allows_compat = self._driver.get("allow_compat_mode")
            if type(native) is not bool or type(driver_allows_compat) is not bool:
                raise ValueError("cuFile driver properties are unknown.")
            requested_native = not allow_compat
            if requested_native and driver_allows_compat:
                raise ValueError("cuFile permits compatibility fallback.")
            compat = kvikio_compat or not native
            if not compat:
                try:
                    forced = self._driver.get("force_compat_mode")
                except (KeyError, ValueError):
                    # CUFILE_PARAM_FORCE_COMPAT_MODE is 2 in the cuFile ABI.
                    value = ctypes.c_bool()
                    if _cufile_force_compat_query()(2, ctypes.byref(value)).err:
                        raise RuntimeError("The cuFile force-compatibility query failed.")
                    forced = value.value
                if type(forced) is not bool:
                    raise ValueError("cuFile force-compatibility mode is unknown.")
                compat = forced
        except (AttributeError, KeyError, OSError, RuntimeError, ValueError) as exc:
            if not allow_compat:
                raise GdsUnavailableError(f"Could not establish native cuFile mode. {_NATIVE_REQUIRED}") from exc
            compat = True
        if compat and not allow_compat:
            raise GdsUnavailableError(_NATIVE_REQUIRED)
        self._compat_mode_active = compat
        # KvikIO captures the process default when it constructs a file handle.
        with self._defaults.set("compat_mode", compat):
            for name, path in shard_paths.items():
                self._inspect_shard(name, path)
                handle = self._kvikio.CuFile(str(path), "r")
                self._files[name] = handle
                api = "raw_read" if compat else "raw_read_async"
                if not callable(getattr(handle, api, None)):
                    raise GdsUnavailableError(f"GPUDirect Storage requires KvikIO's {api} API.")
                if not compat and not bool(handle.is_direct_io_supported()):
                    raise GdsUnavailableError(
                        f"Packed shard {path.name!r} does not support direct I/O "
                        f"on its current filesystem/mount. {_NATIVE_REQUIRED}"
                    )

    def _inspect_shard(self, name: str, path: Path) -> None:
        try:
            storage = read_safetensors_storage_alignment(path)
        except (OSError, ValueError) as exc:
            raise GdsUnavailableError(str(exc)) from exc
        self._file_sizes[name] = storage.file_size
        self._metadata_read_bytes += storage.metadata_read_bytes

    def read_device(
        self,
        shard: str,
        *,
        offset: int,
        nbytes: int,
        device: Any,
        destination: Any | None = None,
        speculative: bool = False,
    ) -> Any:
        """Queue a byte range. Waiting on the returned event validates native reads."""

        if getattr(self, "batch_depth", 0):
            return self.read_batch_device([GdsBatchReadRequest(shard, offset, nbytes, destination)], device=device)[0]
        if self._closed:
            raise RuntimeError("GPUDirect Storage reader is closed.")
        if int(nbytes) <= 0:
            raise ValueError("GPUDirect Storage read size must be positive.")
        import torch

        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("GPUDirect Storage requires a CUDA target device.")
        device_index = (
            int(target.index)
            if target.index is not None
            else int(torch.cuda.current_device())
        )
        try:
            handle = self._files[str(shard)]
            file_size = self._file_sizes[str(shard)]
        except KeyError as exc:
            raise KeyError(str(shard)) from exc
        window = plan_aligned_read(
            offset=int(offset),
            nbytes=int(nbytes),
            file_size=file_size,
        )

        started = time.perf_counter()
        if window.read_bytes > self._slot_bytes:
            raise ValueError("GPUDirect Storage range exceeds its aligned slot capacity.")
        consumer = None
        writable = None
        if destination is not None:
            consumer = torch.cuda.current_stream(target)
            if (
                destination.device != consumer.device or destination.dtype != torch.uint8
                or destination.shape != (window.payload_bytes,) or not destination.is_contiguous()
            ):
                raise ValueError("GPUDirect Storage destination must be a contiguous CUDA byte range.")
            writable = torch.cuda.Event()
            writable.record(consumer)
        trace = _request.get()

        def validate(count):
            with self._stats_lock:
                self._read_bytes += max(count, 0)
            if trace is not None and count > 0:
                useful = min(window.payload_bytes, max(0, count - window.payload_offset))
                trace.read(shard, window.file_offset, useful, count, started)
            if count != window.read_bytes:
                raise EOFError(
                    f"GPUDirect Storage read returned {count} of {window.read_bytes} aligned bytes."
                )

        with self._acquire_slot(device_index, speculative=speculative) as (index, slot):
            slot.retire_read()
            if slot.stream is None:
                slot.stream = torch.cuda.Stream(device=device_index)
            stream = slot.stream
            with torch.cuda.stream(stream):
                compat = getattr(self, "_compat_mode_active", False)
                direct = not compat and window.read_bytes == window.payload_bytes and (
                    destination is None or destination.data_ptr() % GDS_STORAGE_ALIGNMENT_BYTES == 0
                )
                if direct:
                    if destination is None:
                        allocation = torch.empty(
                            window.read_bytes + GDS_STORAGE_ALIGNMENT_BYTES - 1, dtype=torch.uint8, device=target,
                        )
                        padding = -allocation.data_ptr() % GDS_STORAGE_ALIGNMENT_BYTES
                        buffer = allocation[padding:padding + window.read_bytes]
                    else:
                        buffer = destination
                        stream.wait_event(writable)
                else:
                    if slot.buffer is None:
                        slot.buffer = self._allocate_slot(index, target)
                    buffer = slot.buffer[:window.read_bytes]
                if slot.released_event is not None:
                    if compat:
                        if not slot.released_event.query():
                            slot.released_event.synchronize()
                    else:
                        stream.wait_event(slot.released_event)
                    slot.released_event = None
                pending = None
                try:
                    if compat:
                        stream.synchronize()
                        validate(int(handle.raw_read(buffer, size=window.read_bytes, file_offset=window.file_offset)))
                    else:
                        pending = handle.raw_read_async(
                            buffer, raw_stream=int(stream.cuda_stream),
                            size=window.read_bytes, file_offset=window.file_offset,
                        )
                    payload = buffer
                    if not direct:
                        view = buffer[window.payload_offset:window.payload_offset + window.payload_bytes]
                        if destination is None:
                            payload = view.clone()
                        else:
                            stream.wait_event(writable)
                            destination.copy_(view, non_blocking=True)
                            payload = destination
                    ready = torch.cuda.Event()
                    ready.record(stream)
                    if consumer is not None:
                        consumer.wait_event(ready)
                    if not compat:
                        ready = slot.completion = _GdsCompletion(ready, pending, buffer, validate)
                except BaseException:
                    try:
                        stream.synchronize()
                    except BaseException:
                        self._quarantine_slots((slot,))
                        _GDS_DMA_QUARANTINE.append((buffer, destination, pending))
                    raise
        elapsed = time.perf_counter() - started
        with self._stats_lock:
            self._read_ops += 1
            self._async_ops += int(not compat)
            self._requested_bytes += window.payload_bytes
            self._overread_bytes += window.overread_bytes
            self._read_seconds += float(elapsed)
            self._trimmed_ops += int(window.overread_bytes > 0)
        return PackedCudaTransfer(payload, ready)

    @contextmanager
    def borrow_device(
        self,
        shard: str,
        *,
        offset: int,
        nbytes: int,
        device: Any,
        speculative: bool = False,
        wait: bool = True,
    ):
        """Yield a zero-D2D view directly into a leased GDS slot with explicit event ordering."""
        if getattr(self, "batch_depth", 0):
            request = GdsBatchReadRequest(shard, offset, nbytes, None)
            with self.borrow_batch_device([request], device=device, wait=wait) as transfers:
                yield None if transfers is None else transfers[0]
            return
        if self._closed:
            raise RuntimeError("GPUDirect Storage reader is closed.")
        if int(nbytes) <= 0:
            raise ValueError("GPUDirect Storage read size must be positive.")
        import torch

        target = torch.device(device)
        cpu = target.type == "cpu" and self._allow_mock_device
        if not cpu and target.type != "cuda":
            raise ValueError("GPUDirect Storage requires a CUDA target device.")
        device_index = (
            -1
            if cpu
            else (
                int(target.index)
                if target.index is not None
                else int(torch.cuda.current_device())
            )
        )
        try:
            handle = self._files[str(shard)]
            file_size = self._file_sizes[str(shard)]
        except KeyError as exc:
            raise KeyError(str(shard)) from exc
        window = plan_aligned_read(
            offset=int(offset),
            nbytes=int(nbytes),
            file_size=file_size,
        )
        if window.read_bytes > self._slot_bytes:
            if not wait:
                yield None
                return
            raise ValueError("GPUDirect Storage range exceeds its aligned slot capacity.")
        started = time.perf_counter()
        with nullcontext() if cpu else torch.cuda.device(target):
            consumer = None if cpu else torch.cuda.current_stream(target)
            with self._acquire_slot(device_index, speculative=speculative, wait=wait) as acquired:
                if acquired is None:
                    yield None
                    return
                index, slot = acquired
                slot.retire_read()
                if not cpu and slot.stream is None:
                    slot.stream = torch.cuda.Stream(device=device_index)
                stream = slot.stream
                compat = getattr(self, "_compat_mode_active", False)
                with nullcontext() if stream is None else torch.cuda.stream(stream):
                    if slot.buffer is None:
                        slot.buffer = self._allocate_slot(index, target)
                    if slot.released_event is not None:
                        if cpu or compat:
                            if not slot.released_event.query():
                                slot.released_event.synchronize()
                        else:
                            stream.wait_event(slot.released_event)
                        slot.released_event = None
                    buffer = slot.buffer[:window.read_bytes]
                    try:
                        if cpu or compat:
                            if stream is not None:
                                stream.synchronize()
                            count = int(
                                handle.raw_read(
                                    buffer,
                                    size=window.read_bytes,
                                    file_offset=window.file_offset,
                                )
                            )
                        else:
                            pending = handle.raw_read_async(
                                buffer,
                                raw_stream=int(stream.cuda_stream),
                                size=window.read_bytes,
                                file_offset=window.file_offset,
                            )
                            count = int(pending.check_bytes_done())
                        with self._stats_lock:
                            self._read_bytes += max(count, 0)
                    except BaseException:
                        if stream is not None:
                            stream.synchronize()
                        raise
                    if count != window.read_bytes:
                        if count > 0 and (trace := _request.get()) is not None:
                            useful = min(window.payload_bytes, max(0, count - window.payload_offset))
                            trace.read(shard, window.file_offset, useful, count, started)
                        raise EOFError(
                            f"GPUDirect Storage read returned {count} of {window.read_bytes} aligned bytes."
                        )
                    if (trace := _request.get()) is not None:
                        trace.read(shard, window.file_offset, window.payload_bytes, count, started)
                    view = buffer[window.payload_offset:window.payload_offset + window.payload_bytes]
                    ready = None
                    if stream is not None:
                        ready = torch.cuda.Event()
                        ready.record(stream)
                        if consumer is not None:
                            consumer.wait_event(ready)
                elapsed = time.perf_counter() - started
                with self._stats_lock:
                    self._read_ops += 1
                    self._async_ops += int(not (cpu or compat))
                    self._requested_bytes += window.payload_bytes
                    self._overread_bytes += window.overread_bytes
                    self._read_seconds += float(elapsed)
                    self._trimmed_ops += int(window.overread_bytes > 0)
                    self._batch_stats["borrowed_zero_d2d_ops"] += 1
                try:
                    yield PackedCudaTransfer(view, ready)
                finally:
                    self._record_consumer_release_fence(consumer, (slot,))

    def read_batch_device(
        self, requests: Sequence[GdsBatchReadRequest], *, device: Any,
        cancelled: threading.Event | None = None,
    ) -> list[PackedCudaTransfer]:
        if not self.batch_depth:
            raise ValueError("Batched GPUDirect Storage is disabled.")
        if self._closed:
            raise RuntimeError("GPUDirect Storage reader is closed.")
        if self._drain_failed:
            raise GdsUnavailableError("The cuFile batch queue could not be drained.")
        import torch

        target = torch.device(device)
        cpu = target.type == "cpu" and self._allow_mock_device
        if not cpu and target.type != "cuda":
            raise ValueError("GPUDirect Storage requires a CUDA target device.")
        planned = []
        for request in requests:
            window = plan_aligned_read(
                offset=request.offset, nbytes=request.nbytes, file_size=self._file_sizes[request.shard],
            )
            if window.read_bytes > self._slot_bytes:
                raise ValueError("GPUDirect Storage range exceeds its aligned slot capacity.")
            destination = request.destination
            if destination is not None and (
                destination.device.type != target.type
                or (target.index is not None and destination.device.index != target.index)
                or destination.dtype != torch.uint8 or destination.shape != (window.payload_bytes,)
                or not destination.is_contiguous()
            ):
                raise ValueError("GPUDirect Storage destination must be a contiguous device byte range.")
            planned.append((self._batch_file_slots[request.shard], window, destination))
        transfers: list[PackedCudaTransfer] = []
        if not planned:
            return transfers
        with nullcontext() if cpu else torch.cuda.device(target):
            consumer = None if cpu else torch.cuda.current_stream(target)
            index = -1 if cpu else consumer.device.index
            if not cpu and any(dest is not None and dest.device != consumer.device for _, _, dest in planned):
                raise ValueError("GPUDirect Storage destination is on another CUDA device.")
            with self._slot_condition:
                reserved = getattr(self, "_speculative_slot", None)
                demand_capacity = len(self._slots) if reserved is None else reserved
                held_by_me = self._borrowed_slots_by_thread.get(threading.get_ident(), 0)
            avail_for_me = max(0, demand_capacity - held_by_me)
            if avail_for_me == 0:
                # Caller already holds every demand slot via borrow_batch_device on this
                # thread; use a transient aligned slot to avoid self-deadlock on fallback.
                allocation = torch.empty(
                    self._slot_bytes + GDS_STORAGE_ALIGNMENT_BYTES - 1,
                    dtype=torch.uint8,
                    device=target,
                )
                padding = -allocation.data_ptr() % GDS_STORAGE_ALIGNMENT_BYTES
                temp_slot = _GdsSlot(buffer=allocation[padding:padding + self._slot_bytes])
                try:
                    for item in planned:
                        with self._batch_lock:
                            if self._drain_failed:
                                raise GdsUnavailableError("The cuFile batch queue could not be drained.")
                            self._check_speculation(cancelled)
                            transfers.extend(
                                self._read_batch_wave([item], [(-1, temp_slot)], target, consumer, cancelled)
                            )
                finally:
                    if temp_slot.stream is not None:
                        temp_slot.stream.synchronize()
                return transfers
            wave_limit = min(self.batch_depth, avail_for_me)
            for start in range(0, len(planned), wave_limit):
                wave = planned[start:start + wave_limit]
                with ExitStack() as stack:
                    self._check_speculation(cancelled)
                    slots = stack.enter_context(self._acquire_slots(index, len(wave), wait=True))
                    assert slots is not None
                    with self._batch_lock:
                        if self._drain_failed:
                            raise GdsUnavailableError("The cuFile batch queue could not be drained.")
                        self._check_speculation(cancelled)
                        transfers.extend(self._read_batch_wave(wave, slots, target, consumer, cancelled))
        return transfers

    @staticmethod
    def _check_speculation(cancelled: threading.Event | None) -> None:
        if cancelled is not None and cancelled.is_set():
            raise _SpeculationCancelled("Speculative GDS read was reclaimed for demand.")

    @contextmanager
    def borrow_batch_device(
        self,
        requests: Sequence[GdsBatchReadRequest],
        *,
        device: Any,
        cancelled: threading.Event | None = None,
        wait: bool = True,
    ):
        """Yield zero-D2D views directly into registered GDS slots for one wave.

        When ``wait=False`` and fewer than ``len(requests)`` slots are
        immediately free, yields ``None`` without blocking so callers can fall
        back to an owning-copy path without risking slot-exhaustion deadlock.
        """
        if not self.batch_depth:
            raise ValueError("Batched GPUDirect Storage is disabled.")
        if self._closed:
            raise RuntimeError("GPUDirect Storage reader is closed.")
        if self._drain_failed:
            raise GdsUnavailableError("The cuFile batch queue could not be drained.")
        if len(requests) > self.batch_depth:
            if not wait:
                yield None
                return
            raise ValueError("Borrowed GDS batch cannot exceed batch_depth slots.")
        import torch

        target = torch.device(device)
        cpu = target.type == "cpu" and self._allow_mock_device
        if not cpu and target.type != "cuda":
            raise ValueError("GPUDirect Storage requires a CUDA target device.")
        planned = []
        for request in requests:
            window = plan_aligned_read(
                offset=request.offset, nbytes=request.nbytes, file_size=self._file_sizes[request.shard],
            )
            if window.read_bytes > self._slot_bytes:
                if not wait:
                    yield None
                    return
                raise ValueError("GPUDirect Storage range exceeds its aligned slot capacity.")
            planned.append((self._batch_file_slots[request.shard], window, None))
        if not planned:
            yield []
            return
        with nullcontext() if cpu else torch.cuda.device(target):
            consumer = None if cpu else torch.cuda.current_stream(target)
            index = -1 if cpu else consumer.device.index
            with ExitStack() as stack:
                self._check_speculation(cancelled)
                slots = stack.enter_context(
                    self._acquire_slots(index, len(planned), wait=wait)
                )
                if slots is None:
                    yield None
                    return
                tid = threading.get_ident()
                with self._slot_condition:
                    self._borrowed_slots_by_thread[tid] = (
                        self._borrowed_slots_by_thread.get(tid, 0) + len(slots)
                    )
                try:
                    with self._batch_lock:
                        if self._drain_failed:
                            raise GdsUnavailableError("The cuFile batch queue could not be drained.")
                        self._check_speculation(cancelled)
                        transfers = self._read_batch_wave(
                            planned, slots, target, consumer, cancelled, borrow_views=True
                        )
                    yield transfers
                finally:
                    with self._slot_condition:
                        remaining = self._borrowed_slots_by_thread.get(tid, 0) - len(slots)
                        if remaining > 0:
                            self._borrowed_slots_by_thread[tid] = remaining
                        else:
                            self._borrowed_slots_by_thread.pop(tid, None)
                    self._record_consumer_release_fence(
                        consumer, tuple(slot for _, slot in slots)
                    )

    def _read_batch_wave(
        self, wave, slots, target, consumer, cancelled, *, borrow_views: bool = False
    ) -> list[PackedCudaTransfer]:
        import torch

        backend = self._batch_backend
        assert backend is not None
        started = time.perf_counter()
        submitted = False
        transfers = []
        trace = _request.get()
        completed = [] if trace is not None else None
        if trace is not None:
            names = {self._batch_file_slots[name]: name for name in trace.shards}
            windows = []
        try:
            ops = []
            for (index, slot), (file_slot, window, _) in zip(slots, wave, strict=True):
                if consumer is not None and slot.stream is None:
                    slot.stream = torch.cuda.Stream(device=consumer.device)
                with nullcontext() if slot.stream is None else torch.cuda.stream(slot.stream):
                    if slot.buffer is None:
                        slot.buffer = self._allocate_slot(index, target)
                    if slot.released_event is not None:
                        # Only wait on the host if the previous GPU consumer is still in flight.
                        if not slot.released_event.query():
                            slot.released_event.synchronize()
                        slot.released_event = None
                    # cuFileBatchIOSubmit cannot see CUDA stream dependencies.
                    slot.drain_d2d()
                limit = backend.max_op_bytes if isinstance(backend, CtypesCuFileBatchBackend) else 0
                chunk = limit or window.read_bytes
                for offset in range(0, window.read_bytes, chunk):
                    if trace is not None:
                        windows.append(window)
                    ops.append(GdsBatchOp(
                        file_slot, 0, slot.buffer.data_ptr(), window.file_offset + offset, offset,
                        min(chunk, window.read_bytes - offset),
                    ))
            for start in range(0, len(ops), self.batch_depth):
                self._check_speculation(cancelled)
                submitted = True
                subwave = ops[start:start + self.batch_depth]
                if backend.submit(subwave) != len(subwave):
                    raise OSError("The cuFile batch queue accepted only part of the wave.")
                with self._stats_lock:
                    self._batch_stats["submits"] += 1
                    self._batch_stats["ops"] += len(subwave)
                self._poll_batch(backend, subwave, cancelled, completed, start)
                submitted = False
            # Record each aligned range once, after all of its DMA chunks
            # completed and before publishing any borrowed views.
            if trace is not None:
                completed = None
                for file_slot, window, _ in wave:
                    trace.read(names[file_slot], window.file_offset, window.payload_bytes, window.read_bytes, started)
            for (_, slot), (_, window, destination) in zip(slots, wave, strict=True):
                if borrow_views and destination is None:
                    view = slot.buffer[window.payload_offset:window.payload_offset + window.payload_bytes]
                    with self._stats_lock:
                        self._batch_stats["borrowed_zero_d2d_ops"] += 1
                    transfers.append(PackedCudaTransfer(view, None))
                    continue
                writable = None
                if consumer is not None and destination is not None:
                    writable = torch.cuda.Event()
                    writable.record(consumer)
                with nullcontext() if slot.stream is None else torch.cuda.stream(slot.stream):
                    view = slot.buffer[window.payload_offset:window.payload_offset + window.payload_bytes]
                    if destination is None:
                        payload = view.clone()
                    else:
                        if writable is not None:
                            slot.stream.wait_event(writable)
                        destination.copy_(view, non_blocking=True)
                        payload = destination
                    ready = None
                    if slot.stream is not None:
                        d2d_event = torch.cuda.Event()
                        d2d_event.record(slot.stream)
                        ready = slot.d2d_event = d2d_event
                        if destination is not None and consumer is not None:
                            consumer.wait_event(ready)
                    transfers.append(PackedCudaTransfer(payload, ready))
        except BaseException as exc:
            try:
                if submitted:
                    with self._stats_lock:
                        self._batch_stats["cancels"] += 1
                        self._batch_stats["errors"] += int(not isinstance(exc, _SpeculationCancelled))
                    try:
                        backend.cancel()
                    except BaseException as drain_error:
                        self._quarantine_batch(
                            tuple(slot.buffer for _, slot in slots if slot.buffer is not None)
                        )
                        if not isinstance(drain_error, Exception):
                            raise
                        raise GdsUnavailableError("The cuFile batch queue could not be drained.") from drain_error
            finally:
                for _, slot in slots:
                    if slot.stream is not None:
                        try:
                            slot.stream.synchronize()
                            slot.d2d_event = None
                        except BaseException:
                            self._quarantine_slots((slot,))
            if completed:
                # Only operations acknowledged before cancellation contribute
                # to the reader counter. Intersect each with its useful bytes.
                for index, count in completed:
                    op, window = ops[index], windows[index]
                    start = max(op.devptr_offset, window.payload_offset)
                    end = min(op.devptr_offset + count, window.payload_offset + window.payload_bytes)
                    try:
                        trace.read(names[op.file_slot], op.file_offset, max(0, end - start), count, started)
                    except PackedTraceOverflow:
                        # Preserve the I/O error. Background overflow is also
                        # reported when the enclosing capture is closed.
                        break
            if isinstance(exc, (OSError, EOFError, GdsUnavailableError, PackedTraceOverflow)) or not isinstance(exc, Exception):
                raise
            raise GdsUnavailableError("Batched GPUDirect Storage read failed.") from exc
        with self._stats_lock:
            self._read_ops += len(wave)
            self._async_ops += len(wave)
            self._requested_bytes += sum(window.payload_bytes for _, window, _ in wave)
            self._overread_bytes += sum(window.overread_bytes for _, window, _ in wave)
            self._trimmed_ops += sum(window.overread_bytes > 0 for _, window, _ in wave)
            self._read_seconds += time.perf_counter() - started
        return transfers

    def _quarantine_batch(self, extra_buffers: tuple[Any, ...] = ()) -> None:
        self._drain_failed = True
        seen: set[int] = set()
        quarantined: list[Any] = []
        for buf in (*(slot.buffer for slot in self._slots if slot.buffer is not None), *extra_buffers):
            if id(buf) not in seen:
                seen.add(id(buf))
                quarantined.append(buf)
        self._quarantined_buffers = tuple(quarantined)
        _GDS_DMA_QUARANTINE.append((
            self._batch_backend, self._batch_fds, self._slots, self._arena, self._quarantined_buffers,
        ))

    def _poll_batch(self, backend, ops, cancelled, completed, base) -> None:
        pending = set(range(len(ops)))
        deadline = time.monotonic() + 60
        while pending:
            self._check_speculation(cancelled)
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for cuFile batch completions.")
            outstanding = len(pending)
            for event in backend.get_status(1, outstanding, 20 if cancelled is not None else 100):
                if event.op_index not in pending:
                    raise OSError("The cuFile batch queue returned an unknown or duplicate completion.")
                if event.status in (GdsBatchStatus.WAITING, GdsBatchStatus.PENDING):
                    continue
                if event.status != GdsBatchStatus.COMPLETE:
                    raise GdsUnavailableError(f"cuFile batch operation {event.op_index} returned status {event.status}.")
                size = ops[event.op_index].size
                with self._stats_lock:
                    self._read_bytes += max(event.ret, 0)
                if completed is not None and event.ret > 0:
                    completed.append((base + event.op_index, event.ret))
                if event.ret != size:
                    raise EOFError(f"Batched GPUDirect Storage read returned {event.ret} of {size} aligned bytes.")
                pending.remove(event.op_index)
            if pending:
                with self._stats_lock:
                    self._batch_stats["partial_polls"] += 1

    def _quarantine_slots(self, slots_seq: Sequence[_GdsSlot]) -> None:
        bufs = []
        for slot in slots_seq:
            slot.quarantined = True
            slot.busy = True
            if slot.buffer is not None:
                bufs.append(slot.buffer)
        _GDS_DMA_QUARANTINE.append(
            (tuple(slots_seq), getattr(self, "_arena", None), tuple(bufs))
        )

    def _record_consumer_release_fence(
        self, consumer: Any, slots_seq: Sequence[_GdsSlot]
    ) -> None:
        if consumer is None:
            return
        import torch

        try:
            consumed = torch.cuda.Event()
            consumed.record(consumer)
            for slot in slots_seq:
                slot.released_event = consumed
                if slot.stream is not None:
                    slot.stream.wait_event(consumed)
        except BaseException:
            # Event creation/recording or stream wait failed: synchronize the
            # consumer stream to guarantee DMA safety; if synchronization also
            # fails, quarantine affected slots so they are never reused or freed.
            try:
                consumer.synchronize()
            except BaseException:
                self._quarantine_slots(slots_seq)
            else:
                for slot in slots_seq:
                    slot.released_event = None
            raise

    @staticmethod
    def _slot_available_for_acquire(slot: _GdsSlot, *, nonblocking: bool) -> bool:
        if slot.busy or getattr(slot, "quarantined", False):
            return False
        if nonblocking:
            try:
                for event in (slot.d2d_event, slot.released_event):
                    if event is not None and not event.query():
                        return False
                if slot.completion is not None:
                    if not slot.completion.event.query():
                        return False
                    slot.retire_read()
            except BaseException:
                return False
        return True

    @contextmanager
    def _acquire_slots(self, device_index: int, count: int, *, wait: bool = True):
        if count <= 0:
            yield []
            return
        with self._slot_condition:
            if self._slot_device is not None and self._slot_device != device_index:
                raise ValueError("GPUDirect Storage slots are bound to one CUDA device.")
            reserved = getattr(self, "_speculative_slot", None)
            indices = range(len(self._slots) if reserved is None else reserved)
            if wait and count > len(indices):
                raise ValueError("Requested GPUDirect Storage slots exceed pool capacity.")
            if wait:
                self._slot_condition.wait_for(
                    lambda: self._closed
                    or getattr(self, "_drain_failed", False)
                    or sum(not getattr(self._slots[i], "quarantined", False) for i in indices) < count
                    or sum(self._slot_available_for_acquire(self._slots[i], nonblocking=False) for i in indices) >= count
                )
            if self._closed:
                raise RuntimeError("GPUDirect Storage reader is closed.")
            if getattr(self, "_drain_failed", False):
                raise GdsUnavailableError("The cuFile batch queue could not be drained.")
            if wait and sum(not getattr(self._slots[i], "quarantined", False) for i in indices) < count:
                raise GdsUnavailableError("GPUDirect Storage ring slots are quarantined.")
            free = [
                i for i in indices
                if self._slot_available_for_acquire(self._slots[i], nonblocking=not wait)
            ]
            chosen = [(i, self._slots[i]) for i in free[:count]] if len(free) >= count else []
            if chosen:
                self._slot_device = device_index
                for _, slot in chosen:
                    slot.busy = True
        if not chosen:
            yield None
            return
        try:
            yield chosen
        finally:
            with self._slot_condition:
                for _, slot in chosen:
                    if not getattr(slot, "quarantined", False):
                        slot.busy = False
                self._slot_condition.notify_all()

    @contextmanager
    def _acquire_slot(self, device_index: int, *, speculative: bool = False, wait: bool = True):
        with self._slot_condition:
            if self._slot_device is not None and self._slot_device != device_index:
                raise ValueError("GPUDirect Storage slots are bound to one CUDA device.")
            reserved = getattr(self, "_speculative_slot", None)
            if speculative and reserved is None:
                raise ValueError("GPUDirect Storage has no speculative read slot.")
            indices = (reserved,) if speculative else range(len(self._slots) if reserved is None else reserved)
            if wait:
                self._slot_condition.wait_for(
                    lambda: self._closed
                    or getattr(self, "_drain_failed", False)
                    or all(getattr(self._slots[i], "quarantined", False) for i in indices)
                    or any(self._slot_available_for_acquire(self._slots[i], nonblocking=False) for i in indices)
                )
            if self._closed:
                raise RuntimeError("GPUDirect Storage reader is closed.")
            if getattr(self, "_drain_failed", False):
                raise GdsUnavailableError("The cuFile batch queue could not be drained.")
            if wait and all(getattr(self._slots[i], "quarantined", False) for i in indices):
                raise GdsUnavailableError("GPUDirect Storage ring slots are quarantined.")
            free = [
                i for i in indices
                if self._slot_available_for_acquire(self._slots[i], nonblocking=not wait)
            ]
            if not free:
                chosen = None
            else:
                self._slot_device = device_index
                # Rotate pending reads so a full pool retires the oldest submission first.
                cursor = getattr(self, "_next_slot", 0)
                index = min(free, key=lambda i: (self._slots[i].completion is not None, (i - cursor) % len(self._slots)))
                if not speculative:
                    self._next_slot = (index + 1) % len(self._slots)
                slot = self._slots[index]
                slot.busy = True
                chosen = (index, slot)
        if chosen is None:
            yield None
            return
        try:
            yield chosen
        finally:
            with self._slot_condition:
                if not getattr(chosen[1], "quarantined", False):
                    chosen[1].busy = False
                self._slot_condition.notify_all()

    def _allocate_slot(self, index: int, target: Any):
        if self._raw_arena:
            from .fixed_cuda_arena import FixedCudaArena

            with self._arena_lock:
                if self._arena is None:
                    self._arena = FixedCudaArena(
                        device=target, slots=len(self._slots), slot_bytes=self._slot_bytes,
                        alignment=GDS_STORAGE_ALIGNMENT_BYTES,
                    )
                return self._arena.slot(index)
        import torch

        allocation = torch.empty(
            self._slot_bytes + GDS_STORAGE_ALIGNMENT_BYTES - 1,
            dtype=torch.uint8, device=target,
        )
        padding = -allocation.data_ptr() % GDS_STORAGE_ALIGNMENT_BYTES
        return allocation[padding:padding + self._slot_bytes]

    def snapshot(self) -> dict[str, int | float | str]:
        version = () if self._kvikio is None else self._driver.libcufile_version()
        lookahead = self._lookahead
        lookahead_stats = lookahead.snapshot() if lookahead is not None else {
            f"gds_vram_lookahead_{name}": self._lookahead_slots if name == "slots" else 0
            for name in ("slots", *_LOOKAHEAD_COUNTERS, "active_slots")
        }
        with self._stats_lock:
            return {
                "gds_provider": "mock" if self._kvikio is None else "kvikio",
                "gds_libcufile_version": ".".join(str(value) for value in version),
                "gds_compatibility_mode": int(self._compat_mode_active),
                "gds_direct_shards": 0 if self._compat_mode_active else len(self._files),
                "gds_batch_depth": self.batch_depth,
                **{f"gds_batch_{name}": count for name, count in self._batch_stats.items()},
                **lookahead_stats,
                "gds_read_ops": int(self._read_ops),
                "gds_async_read_ops": int(self._async_ops),
                "gds_read_bytes": int(self._read_bytes),
                "gds_metadata_read_bytes": int(self._metadata_read_bytes),
                "gds_requested_bytes": int(self._requested_bytes),
                "gds_overread_bytes": int(self._overread_bytes),
                "gds_read_seconds": float(self._read_seconds),
                "read_seconds": float(self._read_seconds),
                "gds_alignment_bytes": GDS_STORAGE_ALIGNMENT_BYTES,
                "gds_trimmed_ops": int(self._trimmed_ops),
                "gds_ring_slots": len(self._slots),
                "gds_ring_slot_bytes": self._slot_bytes,
                "gds_raw_arena": int(self._raw_arena),
            }

    def close(self) -> None:
        with self._slot_condition:
            if self._closed:
                return
            self._closed = True
            self._slot_condition.notify_all()
            self._slot_condition.wait_for(
                lambda: not any(
                    slot.busy and not getattr(slot, "quarantined", False)
                    for slot in self._slots
                )
            )
        sync_failed = False
        first_exc: BaseException | None = None
        try:
            if getattr(self, "_lookahead_slots", 0) or getattr(self, "_lookahead", None) is not None:
                lookahead_lock = getattr(self, "_lookahead_lock", None)
                with lookahead_lock if lookahead_lock is not None else nullcontext():
                    if self._lookahead is not None:
                        try:
                            self._lookahead.close()
                        except BaseException as exc:
                            sync_failed = True
                            if first_exc is None:
                                first_exc = exc
                            _GDS_DMA_QUARANTINE.append(
                                (
                                    self._lookahead,
                                    getattr(self._lookahead, "_arena", None),
                                    getattr(self._lookahead, "_entries", None),
                                )
                            )
                        else:
                            self._lookahead = None
            for slot in self._slots:
                if getattr(slot, "quarantined", False):
                    sync_failed = True
                    continue
                try:
                    slot.drain_d2d()
                    if slot.released_event is not None:
                        if not slot.released_event.query():
                            slot.released_event.synchronize()
                        slot.released_event = None
                    if slot.stream is not None:
                        slot.stream.synchronize()
                except BaseException as exc:
                    sync_failed = True
                    if first_exc is None:
                        first_exc = exc
                    self._quarantine_slots((slot,))
                else:
                    try:
                        slot.retire_read()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
            if first_exc is not None:
                raise first_exc
        finally:
            try:
                if not getattr(self, "_drain_failed", False) and getattr(self, "_batch_backend", None) is not None:
                    with self._batch_lock:
                        try:
                            self._batch_backend.close()
                        except BaseException:
                            self._quarantine_batch()
                            raise
            finally:
                any_quarantined = sync_failed or any(
                    getattr(slot, "quarantined", False) for slot in self._slots
                )
                if any_quarantined and not getattr(self, "_drain_failed", False):
                    self._quarantine_slots(self._slots)
                if not getattr(self, "_drain_failed", False) and not any_quarantined:
                    for fd in getattr(self, "_batch_fds", {}).values():
                        os.close(fd)
                    if getattr(self, "_batch_backend", None) is not None:
                        self._batch_fds.clear()
                        self._batch_file_slots.clear()
                    self._slots.clear()
                    self._arena = None
                for handle in self._files.values():
                    try:
                        handle.close()
                    except Exception:
                        pass
                self._files.clear()
                self._file_sizes.clear()
