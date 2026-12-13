"""Positional, unbuffered reads for aligned packed files on Windows."""

from __future__ import annotations

import ctypes as ct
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
    """One bounded registration and read wave. Never retain borrowed pages between waves."""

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

    @staticmethod
    def _check(status):
        if status:
            raise OSError(f"Windows I/O ring returned HRESULT 0x{status & 0xFFFFFFFF:08x}.")

    def _complete(self, ring, count):
        # Wait for the whole wave before interpreting any individual error.
        # Closing a ring alone would not cancel outstanding DMA.
        submitted = ct.c_uint32()
        self._check(self._submit(ring, count, 0xFFFFFFFF, ct.byref(submitted)))
        if submitted.value != count:
            raise RuntimeError("Windows I/O ring submission count mismatch.")
        results = [None] * count
        entry = _RingCompletion()
        for _ in range(count):
            self._check(self._pop(ring, ct.byref(entry)))
            self._check(entry.result)
            if entry.user_data >= count or results[entry.user_data] is not None:
                raise RuntimeError("Unexpected Windows I/O ring completion.")
            results[entry.user_data] = entry.information
        return results

    def read_wave(self, handle, requests):
        ring = ct.c_void_p()
        count = len(requests)
        buffers = (_RingBuffer * count)(*(
            _RingBuffer(ct.addressof(ct.c_char.from_buffer(target)), target.nbytes) for target, _ in requests
        ))
        self._check(self._create(1, 0, self._capacity, 2 * self._capacity, ct.byref(ring)))
        try:
            self._check(self._register(ring, count, buffers, 0))
            self._complete(ring, 1)
            for i, (target, offset) in enumerate(requests):
                self._check(self._read(ring, _RingRef(0, handle), _RingRef(1, i), target.nbytes, offset, i, 0))
            results = self._complete(ring, count)
            if any(n != target.nbytes for n, (target, _) in zip(results, requests, strict=True)):
                raise EOFError("Short packed Windows I/O ring read.")
            return results
        finally:
            self._check(self._close(ring))


class WindowsDirectFile:
    """Keep all read buffers alive until the synchronous call or IOCP wave drains."""

    def __init__(self, path: Path) -> None:
        self.depth = int(os.environ.get("MIRAI_PACKED_IOCP_DEPTH", "0"))
        if not 0 <= self.depth <= 64:
            raise ValueError("MIRAI_PACKED_IOCP_DEPTH must be between 0 and 64.")
        ring_depth = int(os.environ.get("MIRAI_PACKED_IORING_DEPTH", "0"))
        if not 0 <= ring_depth <= 64 or (ring_depth and self.depth):
            raise ValueError("MIRAI_PACKED_IORING_DEPTH must be 0..64 and cannot combine with IOCP.")
        self._ring = _RegisteredRing(ring_depth) if ring_depth else None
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

    def read_wave(self, requests: list[tuple[memoryview, int]]) -> list[int]:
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
                return self._ring.read_wave(self._handle, requests)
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

    def read_at(self, target: memoryview, offset: int) -> int:
        if self.depth:
            return self.read_wave([(target, offset)])[0]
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
            if self._handle is not None:
                if not self._close(self._handle):
                    raise ct.WinError(ct.get_last_error())
                self._handle = None
            if self._port is not None:
                if not self._close(self._port):
                    raise ct.WinError(ct.get_last_error())
                self._port = None
