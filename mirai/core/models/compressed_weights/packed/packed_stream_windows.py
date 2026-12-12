"""Positional, unbuffered reads for aligned packed files on Windows."""

from __future__ import annotations

import ctypes as ct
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
    """The packed worker owns asynchrony. ReadFile completes before returning its buffer."""

    def __init__(self, path: Path) -> None:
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
        handle = create(str(path), generic_read, share_read, None, open_existing, no_buffering, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        self._handle = handle

    def read_at(self, target: memoryview, offset: int) -> int:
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
