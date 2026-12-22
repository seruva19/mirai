"""Zero-mmap pread safetensors loader.

Avoids OS page-cache + user-RAM double residency on 64-96 GiB hosts when
loading large packed/sharded safetensors weights. Uses ``os.pread`` on POSIX
with optional ``os.posix_fadvise(..., POSIX_FADV_DONTNEED)`` page-cache drop,
and a thread-safe seek+read fallback on Windows.
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

_MAX_HEADER_BYTES = 128 * 1024 * 1024

_DTYPE_SPECS: dict[str, tuple[str, int]] = {
    "BOOL": ("bool", 1),
    "U8": ("uint8", 1),
    "I8": ("int8", 1),
    "F8_E4M3": ("float8_e4m3fn", 1),
    "F8_E4M3FN": ("float8_e4m3fn", 1),
    "F8_E5M2": ("float8_e5m2", 1),
    "I16": ("int16", 2),
    "U16": ("uint16", 2),
    "F16": ("float16", 2),
    "BF16": ("bfloat16", 2),
    "I32": ("int32", 4),
    "U32": ("uint32", 4),
    "F32": ("float32", 4),
    "I64": ("int64", 8),
    "U64": ("uint64", 8),
    "F64": ("float64", 8),
}


def _resolve_torch_dtype(dtype_name: str) -> tuple[torch.dtype, int]:
    key = str(dtype_name).upper()
    spec = _DTYPE_SPECS.get(key)
    if spec is None:
        raise ValueError(f"Unsupported safetensors dtype {dtype_name!r}.")
    attr, itemsize = spec
    dtype = getattr(torch, attr, None)
    if dtype is None:
        raise ValueError(f"Current torch build cannot materialize safetensors dtype {dtype_name!r}.")
    return dtype, itemsize


@dataclass(frozen=True)
class PreadTensorMeta:
    name: str
    dtype_name: str
    dtype: torch.dtype
    itemsize: int
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


def _pread_exact(fd: int, offset: int, nbytes: int, lock: threading.RLock) -> bytearray:
    buf = bytearray(nbytes)
    if nbytes == 0:
        return buf
    view = memoryview(buf)
    done = 0
    if hasattr(os, "pread"):
        while done < nbytes:
            chunk = os.pread(fd, nbytes - done, offset + done)
            if not chunk:
                raise EOFError(
                    f"Unexpected EOF during pread at offset {offset + done} (wanted {nbytes} bytes)."
                )
            view[done : done + len(chunk)] = chunk
            done += len(chunk)
    else:
        with lock:
            os.lseek(fd, offset, os.SEEK_SET)
            while done < nbytes:
                chunk = os.read(fd, nbytes - done)
                if not chunk:
                    raise EOFError(
                        f"Unexpected EOF during seek+read at offset {offset + done} (wanted {nbytes} bytes)."
                    )
                view[done : done + len(chunk)] = chunk
                done += len(chunk)
    return buf


def _advise_dontneed(fd: int, offset: int, nbytes: int) -> bool:
    if nbytes <= 0:
        return False
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return False
    try:
        fadvise(fd, int(offset), int(nbytes), int(dontneed))
        return True
    except OSError:
        return False


class PreadSafetensorsReader:
    """Single-shard safetensors reader backed strictly by pread (no mmap)."""

    def __init__(self, path: str | Path, *, drop_page_cache: bool = True) -> None:
        self.path = Path(path)
        self.drop_page_cache = bool(drop_page_cache)
        self._lock = threading.RLock()
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        self._fd: int | None = os.open(str(self.path), flags)
        self._bytes_read = 0
        self._fadvise_calls = 0
        try:
            self._file_size = os.fstat(self._fd).st_size
            self._meta: dict[str, PreadTensorMeta] = self._parse_header()
        except Exception:
            self.close()
            raise

    @property
    def bytes_read(self) -> int:
        return self._bytes_read

    @property
    def fadvise_calls(self) -> int:
        return self._fadvise_calls

    def close(self) -> None:
        fd = self._fd
        if fd is not None:
            self._fd = None
            os.close(fd)

    def __enter__(self) -> "PreadSafetensorsReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_open(self) -> int:
        if self._fd is None:
            raise ValueError(f"PreadSafetensorsReader is closed for {self.path}.")
        return self._fd

    def _parse_header(self) -> dict[str, PreadTensorMeta]:
        fd = self._ensure_open()
        if self._file_size < 8:
            raise ValueError(f"Safetensors file {self.path.name!r} is too small for header.")
        prefix = bytes(_pread_exact(fd, 0, 8, self._lock))
        header_size = int(struct.unpack("<Q", prefix)[0])
        if header_size <= 0 or header_size > min(_MAX_HEADER_BYTES, self._file_size - 8):
            raise ValueError(f"Safetensors file {self.path.name!r} has invalid header size {header_size}.")
        raw_header = bytes(_pread_exact(fd, 8, header_size, self._lock))
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Safetensors file {self.path.name!r} header is not a JSON object.")
        data_start = 8 + header_size
        meta: dict[str, PreadTensorMeta] = {}
        ranges: list[tuple[int, int, str]] = []
        for key, raw in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid tensor header entry for {key!r}.")
            dtype_name = str(raw.get("dtype", ""))
            dtype, itemsize = _resolve_torch_dtype(dtype_name)
            shape = tuple(int(dim) for dim in raw.get("shape", ()))
            if any(dim < 0 for dim in shape):
                raise ValueError(f"Negative dimension in safetensors tensor {key!r}: {shape}.")
            offsets = raw.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or int(offsets[0]) < 0
                or int(offsets[1]) < int(offsets[0])
            ):
                raise ValueError(f"Invalid data_offsets for tensor {key!r}.")
            start, end = int(offsets[0]), int(offsets[1])
            nbytes = end - start
            expected = math.prod(shape) * itemsize
            if nbytes != expected or data_start + end > self._file_size:
                raise ValueError(
                    f"Tensor {key!r} byte range ({nbytes}) disagrees with shape={shape}, dtype={dtype_name}."
                )
            ranges.append((start, end, str(key)))
            meta[str(key)] = PreadTensorMeta(
                name=str(key),
                dtype_name=dtype_name,
                dtype=dtype,
                itemsize=itemsize,
                shape=shape,
                file_offset=data_start + start,
                nbytes=nbytes,
            )
        ranges.sort(key=lambda item: (item[0], item[1]))
        prev_end = 0
        prev_key = ""
        for start, end, key in ranges:
            if start < prev_end:
                raise ValueError(
                    f"Overlapping safetensors data_offsets between {prev_key!r} and {key!r}: "
                    f"[{start}, {end}) starts before previous end {prev_end}."
                )
            if start != prev_end:
                raise ValueError(
                    f"Non-contiguous safetensors data_offsets before {key!r}: "
                    f"expected offset {prev_end}, got {start}."
                )
            prev_end = end
            prev_key = key
        if data_start + prev_end != self._file_size:
            raise ValueError(
                f"Safetensors data section ends at {data_start + prev_end}, "
                f"expected file size {self._file_size}."
            )
        return meta

    def keys(self) -> tuple[str, ...]:
        return tuple(self._meta.keys())

    def metadata(self, name: str) -> PreadTensorMeta:
        return self._meta[str(name)]

    def _read_tensor_region(
        self, offset: int, nbytes: int, dtype: torch.dtype, shape: tuple[int, ...]
    ) -> torch.Tensor:
        if nbytes == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        fd = self._ensure_open()
        raw = _pread_exact(fd, offset, nbytes, self._lock)
        self._bytes_read += nbytes
        if self.drop_page_cache and _advise_dontneed(fd, offset, nbytes):
            self._fadvise_calls += 1
        u8 = torch.frombuffer(raw, dtype=torch.uint8)
        # Clone ensures the returned tensor owns standard PyTorch CPU storage independent of bytearray.
        return u8.view(dtype).reshape(shape).clone()

    def get_tensor(self, name: str) -> torch.Tensor:
        info = self._meta[str(name)]
        return self._read_tensor_region(info.file_offset, info.nbytes, info.dtype, info.shape)

    def get_range(self, name: str, start: int, end: int) -> torch.Tensor:
        info = self._meta[str(name)]
        if not info.shape:
            raise IndexError(f"Cannot slice 0-D safetensors tensor {name!r}.")
        dim0 = info.shape[0]
        s = max(0, min(dim0, int(start) + dim0 if int(start) < 0 else int(start)))
        e = max(0, min(dim0, int(end) + dim0 if int(end) < 0 else int(end)))
        if e < s:
            e = s
        row_elems = math.prod(info.shape[1:]) if len(info.shape) > 1 else 1
        row_bytes = row_elems * info.itemsize
        sub_shape = (e - s, *info.shape[1:])
        return self._read_tensor_region(
            info.file_offset + s * row_bytes,
            (e - s) * row_bytes,
            info.dtype,
            sub_shape,
        )

    def get_slice(self, name: str, index: int) -> torch.Tensor:
        info = self._meta[str(name)]
        if not info.shape:
            raise IndexError(f"Cannot index 0-D safetensors tensor {name!r}.")
        dim0 = info.shape[0]
        idx = int(index) + dim0 if int(index) < 0 else int(index)
        if idx < 0 or idx >= dim0:
            raise IndexError(f"Index {index} out of range for tensor {name!r} with dim0={dim0}.")
        row_elems = math.prod(info.shape[1:]) if len(info.shape) > 1 else 1
        row_bytes = row_elems * info.itemsize
        return self._read_tensor_region(
            info.file_offset + idx * row_bytes,
            row_bytes,
            info.dtype,
            info.shape[1:],
        )


def load_safetensors_pread(
    path: str | Path,
    *,
    drop_page_cache: bool = True,
) -> dict[str, torch.Tensor]:
    """Load all tensors from a safetensors shard via pread without mmap residency."""

    with PreadSafetensorsReader(path, drop_page_cache=drop_page_cache) as reader:
        return {name: reader.get_tensor(name) for name in reader.keys()}


class PreadPackedTensorMapping(Mapping[str, Any]):
    """Disk-backed safetensors mapping using pread (zero mmap page-cache bloat)."""

    def __init__(self, path: Path, *, drop_page_cache: bool = True) -> None:
        self._root = path.parent
        self._drop_page_cache = bool(drop_page_cache)
        self._shard_locations: dict[str, str] = {}
        if path.name.endswith(".index.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_map = payload.get("weight_map", {})
            if not isinstance(raw_map, dict) or not raw_map:
                raise ValueError("Packed compressed_weights index has no weight_map.")
            self._weight_map = {str(key): str(value) for key, value in raw_map.items()}
            from .packed_stream_layout import load_local_shard_locations

            self._shard_locations = load_local_shard_locations(path, payload)
        else:
            with PreadSafetensorsReader(path, drop_page_cache=self._drop_page_cache) as reader:
                self._weight_map = {str(key): path.name for key in reader.keys()}

    def _shard_path(self, shard_name: str) -> Path:
        from .packed_stream_layout import resolve_indexed_shard_path

        return resolve_indexed_shard_path(self._root, shard_name, self._shard_locations)

    def __getitem__(self, key: str) -> torch.Tensor:
        shard_name = self._weight_map[str(key)]
        with PreadSafetensorsReader(
            self._shard_path(shard_name), drop_page_cache=self._drop_page_cache
        ) as reader:
            return reader.get_tensor(str(key))

    def get_slice(self, key: str, index: int) -> torch.Tensor:
        shard_name = self._weight_map[str(key)]
        with PreadSafetensorsReader(
            self._shard_path(shard_name), drop_page_cache=self._drop_page_cache
        ) as reader:
            return reader.get_slice(str(key), index)

    def get_range(self, key: str, start: int, end: int) -> torch.Tensor:
        shard_name = self._weight_map[str(key)]
        with PreadSafetensorsReader(
            self._shard_path(shard_name), drop_page_cache=self._drop_page_cache
        ) as reader:
            return reader.get_range(str(key), start, end)

    def tensor_shape_dtype(self, key: str) -> tuple[tuple[int, ...], str]:
        shard_name = self._weight_map[str(key)]
        with PreadSafetensorsReader(
            self._shard_path(shard_name), drop_page_cache=self._drop_page_cache
        ) as reader:
            meta = reader.metadata(str(key))
            return meta.shape, meta.dtype_name

    def tensor_nbytes(self, key: str) -> int:
        shard_name = self._weight_map[str(key)]
        with PreadSafetensorsReader(
            self._shard_path(shard_name), drop_page_cache=self._drop_page_cache
        ) as reader:
            return reader.metadata(str(key)).nbytes

    def __iter__(self) -> Iterator[str]:
        return iter(self._weight_map)

    def __len__(self) -> int:
        return len(self._weight_map)

    def __contains__(self, key: object) -> bool:
        return str(key) in self._weight_map


__all__ = [
    "PreadPackedTensorMapping",
    "PreadSafetensorsReader",
    "PreadTensorMeta",
    "load_safetensors_pread",
]
