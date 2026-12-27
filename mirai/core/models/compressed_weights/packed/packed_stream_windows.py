"""Positional, unbuffered reads for aligned packed files on Windows."""

from __future__ import annotations

import ctypes as ct
import mmap
import os
import threading
from ctypes import wintypes
from pathlib import Path


class _Overlapped(ct.Structure):
    _fields_ = [
        ("Internal", ct.c_size_t),
        ("InternalHigh", ct.c_size_t),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


class _RingBuffer(ct.Structure):
    _fields_ = [("address", ct.c_void_p), ("length", ct.c_uint32)]


class _RingRef(ct.Structure):
    # On Win64 both IORING_HANDLE_REF and IORING_BUFFER_REF carry a
    # discriminator followed by an aligned eight-byte union. A registered
    # buffer packs the index in the low word and a zero offset in the high.
    _fields_ = [("kind", ct.c_uint32), ("value", ct.c_uint64)]


class _RingCompletion(ct.Structure):
    _fields_ = [("user_data", ct.c_size_t), ("result", ct.c_int32), ("information", ct.c_size_t)]


class _RegisteredRing:
    """One file-owned queue. The file lock serializes submissions, drains and teardown."""

    def __init__(self, depth):
        if ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("Packed Windows I/O rings require a 64-bit process.")
        api = ct.WinDLL("kernelbase", use_last_error=True)
        handle, u32, u64 = ct.c_void_p, ct.c_uint32, ct.c_uint64

        def bind(name, *args):
            fn = getattr(api, name, None)
            if fn is None:
                raise RuntimeError(f"Windows I/O ring API unavailable: {name}.")
            fn.argtypes = args
            fn.restype = ct.c_int32
            return fn

        query = bind("QueryIoRingCapabilities", ct.POINTER(u32))
        caps = (u32 * 4)()
        self._check(query(caps))
        # IORING_CREATE_FLAGS consists of two zero-valued 32-bit enums.
        self._capacity = max(2, 1 << (depth - 1).bit_length())
        if not caps[0] or caps[1] < self._capacity or caps[2] < 2 * self._capacity:
            raise RuntimeError("The requested Windows I/O ring capacity is unavailable.")
        self._create = bind("CreateIoRing", u32, u64, u32, u32, ct.POINTER(handle))
        self._register = bind("BuildIoRingRegisterBuffers", handle, u32, ct.POINTER(_RingBuffer), u64)
        self._read = bind("BuildIoRingReadFile", handle, _RingRef, _RingRef, u32, u64, u64, u32)
        self._submit = bind("SubmitIoRing", handle, u32, u32, ct.POINTER(u32))
        self._pop = bind("PopIoRingCompletion", handle, ct.POINTER(_RingCompletion))
        self._close = bind("CloseIoRing", handle)
        self._depth = depth
        self._ring = None
        self._slots = []
        self._closed = False

    @staticmethod
    def _check(status):
        if status:
            raise OSError(f"Windows I/O ring returned HRESULT 0x{status & 0xFFFFFFFF:08x}.")

    def _complete(self, count):
        submitted = ct.c_uint32()
        entries = [_RingCompletion() for _ in range(count)]
        # Submit waits for the entire batch. Drain even a partial submission
        # before retiring its registration or returning caller-owned buffers.
        try:
            status = self._submit(self._ring, count, 0xFFFFFFFF, ct.byref(submitted))
        finally:
            remaining = submitted.value
            index = 0
            while remaining:
                if index >= count:
                    raise RuntimeError("Windows I/O ring submission count mismatch.")
                entry = entries[index]
                result = self._pop(self._ring, ct.byref(entry))
                if result == 1:  # S_FALSE: a failed wait can leave submitted reads in flight.
                    extra = ct.c_uint32()
                    self._check(self._submit(self._ring, remaining, 0xFFFFFFFF, ct.byref(extra)))
                    remaining += extra.value
                    self._check(self._pop(self._ring, ct.byref(entry)))
                else:
                    self._check(result)
                remaining -= 1
                index += 1
        self._check(status)
        if submitted.value != count or index != count:
            raise RuntimeError("Windows I/O ring submission count mismatch.")
        results = [None] * count
        for entry in entries:
            if entry.user_data >= count or results[entry.user_data] is not None:
                raise RuntimeError("Unexpected Windows I/O ring completion.")
            results[entry.user_data] = entry
        return results

    def _reset(self):
        if self._ring is not None:
            self._check(self._close(self._ring))
            self._ring = None
        for slot in self._slots:
            slot.close()
        self._slots.clear()

    def close(self):
        self._closed = True
        self._reset()

    def __del__(self):
        if getattr(self, "_ring", None) is not None:
            self.close()

    def _ensure_slots(self, requests, direct):
        if self._ring is None:
            ring = ct.c_void_p()
            self._check(self._create(1, 0, self._capacity, 2 * self._capacity, ct.byref(ring)))
            self._ring = ring
        # Anonymous mappings are allocation-granularity aligned on Windows.
        # Grow only the positions that outgrew their previous high-water mark.
        sizes = [65536] * self._depth
        for i, (target, _) in enumerate(requests):
            if not direct[i]:
                sizes[i] = max(sizes[i], target.nbytes)
        if self._slots and all(len(slot) >= size for slot, size in zip(self._slots, sizes, strict=True)):
            return
        slots = list(self._slots)
        for i, size in enumerate(sizes):
            if i == len(slots):
                slots.append(mmap.mmap(-1, size))
            elif size > len(slots[i]):
                slots[i] = mmap.mmap(-1, size)
        buffers = (_RingBuffer * self._depth)(*(
            _RingBuffer(ct.addressof(ct.c_char.from_buffer(slot)), len(slot)) for slot in slots
        ))
        self._check(self._register(self._ring, self._depth, buffers, 0))
        self._check(self._complete(1)[0].result)
        self._slots = slots

    def read_wave(self, handle, requests, direct=None):
        if self._closed:
            raise RuntimeError("Packed Windows I/O ring is closed.")
        if not requests:
            return []
        if len(requests) > self._depth:
            raise ValueError("Packed Windows wave exceeds configured depth.")
        if direct is None:
            direct = [False] * len(requests)
        try:
            self._ensure_slots(requests, direct)
            for i, (target, offset) in enumerate(requests):
                ref = _RingRef(0, ct.addressof(ct.c_char.from_buffer(target))) if direct[i] else _RingRef(1, i)
                self._check(self._read(self._ring, _RingRef(0, handle), ref, target.nbytes, offset, i, 0))
            entries = self._complete(len(requests))
        except BaseException:
            self._reset()
            raise
        for entry, (target, _) in zip(entries, requests, strict=True):
            self._check(entry.result)
            if entry.information != target.nbytes:
                raise EOFError("Short packed Windows I/O ring read.")
        for i, (target, _) in enumerate(requests):
            if not direct[i]:
                target.cast("B")[:] = memoryview(self._slots[i])[:target.nbytes]
        return [entry.information for entry in entries]


class WindowsDirectFile:
    """Serialize each queue with its file handle until all borrowed buffers are safe."""

    def __init__(self, path: Path) -> None:
        self.depth = int(os.environ.get("MIRAI_PACKED_IOCP_DEPTH", "0"))
        if not 0 <= self.depth <= 64:
            raise ValueError("MIRAI_PACKED_IOCP_DEPTH must be between 0 and 64.")
        ring_depth = int(os.environ.get("MIRAI_PACKED_IORING_DEPTH", "0"))
        if not 0 <= ring_depth <= 64 or (ring_depth and self.depth):
            raise ValueError("MIRAI_PACKED_IORING_DEPTH must be 0..64 and cannot combine with IOCP.")
        self._ring = None
        if ring_depth:
            try:
                self._ring = _RegisteredRing(ring_depth)
            except (RuntimeError, OSError):
                # Fall back to the synchronous positional reader on older Windows.
                ring_depth = 0
        self.depth = self.depth or ring_depth
        self._port = None
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ct.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        create.restype = wintypes.HANDLE
        self._read = kernel.ReadFile
        self._read.argtypes = (
            wintypes.HANDLE, ct.c_void_p, wintypes.DWORD,
            ct.POINTER(wintypes.DWORD), ct.POINTER(_Overlapped),
        )
        self._read.restype = wintypes.BOOL
        self._close = kernel.CloseHandle
        self._close.argtypes = (wintypes.HANDLE,)
        self._close.restype = wintypes.BOOL
        self._lock = threading.Lock()
        generic_read, share_read, open_existing, no_buffering = 0x80000000, 1, 3, 0x20000000
        flags = no_buffering | (0x40000000 if self.depth else 0)  # FILE_FLAG_OVERLAPPED
        handle = create(str(path), generic_read, share_read, None, open_existing, flags, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        self._handle = handle
        if self.depth and self._ring is None:
            try:
                self._attach_port(kernel)
            except BaseException:
                self.close()
                raise

    def _attach_port(self, kernel):
        create = kernel.CreateIoCompletionPort
        create.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ct.c_size_t, wintypes.DWORD)
        create.restype = wintypes.HANDLE
        self._dequeue = kernel.GetQueuedCompletionStatus
        self._dequeue.argtypes = (
            wintypes.HANDLE, ct.POINTER(wintypes.DWORD), ct.POINTER(ct.c_size_t),
            ct.POINTER(ct.c_void_p), wintypes.DWORD,
        )
        self._dequeue.restype = wintypes.BOOL
        self._cancel = kernel.CancelIoEx
        self._cancel.argtypes = (wintypes.HANDLE, ct.POINTER(_Overlapped))
        self._cancel.restype = wintypes.BOOL
        self._port = create(self._handle, None, 0, 1)
        if not self._port:
            self._port = None
            raise ct.WinError(ct.get_last_error())

    def read_wave(self, requests: list[tuple[memoryview, int]], *, direct=None) -> list[int]:
        if not self.depth or len(requests) > self.depth:
            raise ValueError("Packed Windows wave exceeds configured depth.")
        if not requests:
            return []
        positions = []
        for target, offset in requests:
            if not 0 <= offset < 1 << 63 or not 0 < target.nbytes <= 0xFFFFFFFF:
                raise ValueError("Packed direct read exceeds the Windows file API range.")
            positions.append(_Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32))
        counts = [0] * len(requests)
        pending = {}
        count, key, ptr = wintypes.DWORD(), ct.c_size_t(), ct.c_void_p()
        with self._lock:
            if self._handle is None:
                raise RuntimeError("Packed direct file is closed.")
            if self._ring is not None:
                return self._ring.read_wave(self._handle, requests, direct)
            try:
                for i, (target, _) in enumerate(requests):
                    position = positions[i]
                    address = ct.addressof(ct.c_char.from_buffer(target))
                    if not self._read(self._handle, address, target.nbytes, None, ct.byref(position)):
                        error = ct.get_last_error()
                        if error != 997:  # ERROR_IO_PENDING
                            raise ct.WinError(error)
                    # Immediate success also produces a completion packet.
                    pending[ct.addressof(position)] = i
                while pending:
                    ok = self._dequeue(self._port, ct.byref(count), ct.byref(key), ct.byref(ptr), 30000)
                    if ptr.value is None:
                        raise ct.WinError(ct.get_last_error())
                    i = pending.pop(ptr.value)
                    if not ok:
                        raise ct.WinError(ct.get_last_error())
                    counts[i] = count.value
                    if count.value != requests[i][0].nbytes:
                        raise EOFError("Short packed IOCP read.")
            finally:
                if pending:
                    # The lock excludes other waves on this handle. Cancellation
                    # only requests completion, including for operations racing it.
                    self._cancel(self._handle, None)
                    while pending:
                        self._dequeue(self._port, ct.byref(count), ct.byref(key), ct.byref(ptr), 0xFFFFFFFF)
                        if ptr.value is None:
                            raise ct.WinError(ct.get_last_error())
                        pending.pop(ptr.value)
        return counts

    def read_at(self, target: memoryview, offset: int, *, direct=False) -> int:
        if self.depth:
            return self.read_wave([(target, offset)], direct=[direct])[0]
        if not 0 <= offset < 1 << 63 or target.nbytes > 0xFFFFFFFF:
            raise ValueError("Packed direct read exceeds the Windows file API range.")
        position = _Overlapped(Offset=offset & 0xFFFFFFFF, OffsetHigh=offset >> 32)
        count = wintypes.DWORD()
        address = ct.addressof(ct.c_char.from_buffer(target))
        with self._lock:
            if self._handle is None:
                raise RuntimeError("Packed direct file is closed.")
            if not self._read(self._handle, address, target.nbytes, ct.byref(count), ct.byref(position)):
                raise ct.WinError(ct.get_last_error())
        return int(count.value)

    def close(self) -> None:
        with self._lock:
            if self._ring is not None:
                self._ring.close()
            if self._handle is not None:
                if not self._close(self._handle):
                    raise ct.WinError(ct.get_last_error())
                self._handle = None
            if self._port is not None:
                if not self._close(self._port):
                    raise ct.WinError(ct.get_last_error())
                self._port = None

    def __del__(self):
        if getattr(self, "_handle", None) is not None:
            self.close()
