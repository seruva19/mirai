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


class WindowsDirectFile:
    """Keep all read buffers alive until the synchronous call or IOCP wave drains."""

    def __init__(self, path: Path) -> None:
        self.depth = int(os.environ.get("MIRAI_PACKED_IOCP_DEPTH", "0"))
        if not 0 <= self.depth <= 64:
            raise ValueError("MIRAI_PACKED_IOCP_DEPTH must be between 0 and 64.")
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
        if self.depth:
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
            raise ValueError("Packed IOCP wave exceeds configured depth.")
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
