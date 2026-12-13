"""Opt-in CUDA driver mappings for lease-scoped paged storage."""

from __future__ import annotations

import ctypes as ct
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import torch


class _Location(ct.Structure):
    _fields_ = [("kind", ct.c_int), ("device", ct.c_int)]


class _Properties(ct.Structure):
    _fields_ = [("kind", ct.c_int), ("handles", ct.c_int), ("location", _Location),
                ("metadata", ct.c_void_p), ("flags", ct.c_ubyte * 8)]


class _Access(ct.Structure):
    _fields_ = [("location", _Location), ("flags", ct.c_int)]


def _check(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"CUDA VMM {fn.__name__} failed with driver status {status}.")


class VirtualPages:
    """One physical allocation per page. Aliases borrow these same handles."""

    def __init__(self, device, count, page_bytes):
        self.resources = ExitStack()
        self.handles = []
        self.page_bytes = page_bytes
        self.driver = d = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
        with torch.cuda.device(device), ExitStack() as cleanup:
            self.device = torch.empty(0, device=device).device
            location = _Location(1, self.device.index)
            prop = _Properties(1, 0, location)
            self.access = _Access(location, 3)
            minimum = ct.c_size_t()
            _check(d.cuMemGetAllocationGranularity, ct.byref(minimum), ct.byref(prop), 0)
            if not minimum.value or page_bytes % minimum.value:
                raise ValueError(f"CUDA VMM requires pages aligned to {minimum.value} bytes.")
            for _ in range(count):
                handle = ct.c_uint64()
                _check(d.cuMemCreate, ct.byref(handle), ct.c_size_t(page_bytes), ct.byref(prop), ct.c_uint64())
                cleanup.callback(_check, d.cuMemRelease, handle)
                self.handles.append(handle)
            self.storage = self.map(range(count), cleanup)
            self.resources = cleanup.pop_all()

    def map(self, pages, lifetime):
        d = self.driver
        size = ct.c_size_t(len(pages) * self.page_bytes)
        base = ct.c_uint64()
        zero = ct.c_uint64()
        with torch.cuda.device(self.device), ExitStack() as cleanup:
            _check(d.cuMemAddressReserve, ct.byref(base), size, ct.c_size_t(), zero, zero)
            cleanup.callback(_check, d.cuMemAddressFree, base, size)
            for i, index in enumerate(pages):
                address = ct.c_uint64(base.value + i * self.page_bytes)
                length = ct.c_size_t(self.page_bytes)
                _check(d.cuMemMap, address, length, ct.c_size_t(), self.handles[index], zero)
                cleanup.callback(_check, d.cuMemUnmap, address, length)
            _check(d.cuMemSetAccess, base, size, ct.byref(self.access), ct.c_size_t(1))
            exported = SimpleNamespace(__cuda_array_interface__={
                "version": 3, "typestr": "|u1", "shape": (len(pages), self.page_bytes),
                "data": (base.value, False), "strides": None,
            })
            view = torch.as_tensor(exported, device=self.device)
            if view.data_ptr() != base.value:
                raise RuntimeError("CUDA VMM import unexpectedly copied the allocation.")
            lifetime.callback(self._release, cleanup.pop_all())
            return view

    def _release(self, cleanup):
        with torch.cuda.device(self.device):
            cleanup.close()

    def close(self):
        self.storage = None
        self._release(self.resources)
