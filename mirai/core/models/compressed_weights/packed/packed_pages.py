"""Lossless, seekable sidecars for host-backed packed tensor reads."""

from __future__ import annotations

import hashlib
import math
import os
import struct
import threading
import time
import uuid
import zlib
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from .packed_stream_io import PackedShardReader
from .packed_stream_layout import load_packed_regions
from .packed_trace import _request

_MAGIC = b"MRPAGE01"
_ENTRY = struct.Struct("<QQII32s")  # logical offset, physical offset, decoded, stored, digest
_FOOTER = struct.Struct("<8sI32s32s")
_LIMIT = 32 << 20
_MAX_ENTRIES = 1 << 20


def _sidecar(source: Path) -> Path:
    return source.with_name(source.name + ".mpages")


def cluster_page_order(groups: int, observations: Iterable[Sequence[int]]) -> tuple[int, ...]:
    """Place frequently co-requested row groups next to one another."""
    if type(groups) is not int or groups < 1:
        raise ValueError("Expected a positive group count.")
    edges = defaultdict(Counter)
    counts = Counter()
    for sample in observations:
        ids = sorted(set(sample))
        if ids and (ids[0] < 0 or ids[-1] >= groups):
            raise ValueError("Observed group index is out of range.")
        counts.update(ids)
        if len(ids) == groups:
            continue
        for i, current in enumerate(ids):
            for other in ids[i + 1:]:
                edges[current][other] += 1
                edges[other][current] += 1
    ranked = sorted(range(groups), key=lambda i: (-counts[i], i))
    available = set(ranked)
    result = []
    for first in ranked:
        current = first
        while current in available:
            result.append(current)
            available.remove(current)
            candidates = available.intersection(edges[current])
            if not candidates:
                break
            current = min(candidates, key=lambda i: (-edges[current][i], -counts[i], i))
    return tuple(result)


def _validate_gemm_times(*durations: float) -> None:
    for duration in durations:
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError("GEMM durations must be finite and non-negative.")


@dataclass(frozen=True)
class PageCost:
    raw_ms: float
    serial_ms: float
    pipelined_ms: float

    def with_gemm(self, *, raw_gemm_ms: float, decode_gemm_ms: float) -> PageCost:
        """Overlap compute with either serial or pipelined I/O and decode service."""
        _validate_gemm_times(raw_gemm_ms, decode_gemm_ms)
        return PageCost(
            max(self.raw_ms, raw_gemm_ms),
            max(self.serial_ms, decode_gemm_ms),
            max(self.pipelined_ms, decode_gemm_ms),
        )


def page_cost(raw: int, stored: int, *, disk_bytes_per_ms: float, decode_bytes_per_ms: float) -> PageCost:
    """Compare serial and steady-state service time using calibrated rates."""
    if not 0 < stored <= raw or any(
        not math.isfinite(rate) or rate <= 0 for rate in (disk_bytes_per_ms, decode_bytes_per_ms)
    ):
        raise ValueError("Invalid page sizes or rates.")
    io = stored / disk_bytes_per_ms
    decode = raw / decode_bytes_per_ms if stored < raw else 0.0
    return PageCost(raw / disk_bytes_per_ms, io + decode, max(io, decode))


def rank_page_bundles(candidates, costs, budget, samples):
    """Select connected sets of missing rows, charging each shared page once."""
    disk, decode, latency, forecast = costs
    owners = {}
    cohorts = {}
    for row, size, mask, pages in candidates:
        # A scale field can connect several disjoint weight pages.
        linked = {owners[page] for page in pages if page in owners}
        root = max(linked, key=lambda k: len(cohorts[k][0])) if linked else row
        rows, uses, payload = cohorts.get(root, ([], {}, 0))
        for other in linked - {root}:
            siblings, covered, amount = cohorts.pop(other)
            rows.extend(siblings)
            payload += amount
            for page, hits in covered.items():
                owners[page] = root
                uses[page] = hits
        for page in pages:
            owners[page] = root
            uses[page] = uses.get(page, 0) | mask
        rows.append(row)
        cohorts[root] = rows, uses, payload + size
    ranked = []
    for rows, uses, payload in cohorts.values():
        if payload > budget:
            continue
        gain = 0.0
        for (_, page), hits in sorted(uses.items()):
            service = latency + page_cost(
                page[2], page[3], disk_bytes_per_ms=disk, decode_bytes_per_ms=decode
            ).serial_ms
            gain += (2 * hits.bit_count() / samples - 1) * service
        if gain > 0:
            ranked.append((-gain / payload, min(rows), gain, payload, rows))
    selected, total = [], 0.0
    for _, _, gain, payload, rows in sorted(ranked):
        if payload <= budget:
            budget -= payload
            total += gain
            selected.extend(rows)
    return selected if total > forecast else []


@dataclass(frozen=True)
class PageCompression:
    """Offline DEFLATE policy for a field or a set of fields."""

    min_saving: float = 0.05
    rates: tuple[float, float] | None = None
    level: int = 1

    def __post_init__(self):
        if not 0 <= self.min_saving <= 1:
            raise ValueError("min_saving must be in [0, 1].")
        if type(self.level) is not int or not 1 <= self.level <= 9:
            raise ValueError("DEFLATE level must be an integer in [1, 9].")
        if self.rates is not None:
            disk, decode = self.rates
            page_cost(1, 1, disk_bytes_per_ms=disk, decode_bytes_per_ms=decode)

    def encode(self, raw):
        if self.min_saving == 1:
            return raw
        data = zlib.compress(raw, self.level)
        if len(data) >= len(raw) or len(raw) - len(data) < len(raw) * self.min_saving:
            return raw
        if self.rates is not None:
            disk, decode = self.rates
            cost = page_cost(len(raw), len(data), disk_bytes_per_ms=disk, decode_bytes_per_ms=decode)
            if not self._prefer_compressed(cost, len(raw)):
                return raw
        return data

    def _prefer_compressed(self, cost: PageCost, raw_bytes: int) -> bool:
        return cost.serial_ms < cost.raw_ms


@dataclass(frozen=True, kw_only=True)
class OverlappedPageCompression(PageCompression):
    """Choose storage using per-MiB GEMM service times measured alongside each path.

    Supply disk and decode rates under load. Enable pipelined only when the
    reader overlaps decoding one page with reading the next. With serial
    service GEMM can still overlap the combined read and decode interval.
    """

    raw_gemm_ms_per_mib: float
    decode_gemm_ms_per_mib: float
    pipelined: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.rates is None or type(self.pipelined) is not bool:
            raise ValueError("Overlapped compression requires calibrated rates and a boolean pipelined flag.")
        _validate_gemm_times(self.raw_gemm_ms_per_mib, self.decode_gemm_ms_per_mib)

    def _prefer_compressed(self, cost: PageCost, raw_bytes: int) -> bool:
        mib = raw_bytes / (1 << 20)
        overlapped = cost.with_gemm(
            raw_gemm_ms=mib * self.raw_gemm_ms_per_mib, decode_gemm_ms=mib * self.decode_gemm_ms_per_mib,
        )
        return (overlapped.pipelined_ms if self.pipelined else overlapped.serial_ms) < overlapped.raw_ms


def _layout(source, rows_per_page, order, field_bundles=(), bundle_major=False):
    if type(rows_per_page) is not int or rows_per_page <= 0:
        raise ValueError("rows_per_page must be a positive integer.")
    if type(bundle_major) is not bool or (bundle_major and not field_bundles):
        raise ValueError("bundle_major requires explicit field bundles.")
    regions, shards = load_packed_regions(source)
    if len(shards) != 1 or source.name not in shards:
        raise ValueError("Prepare each physical safetensors shard separately.")
    # Explicit bundles use logical row windows. A wide field may require
    # several physical pages within the same window as a single scale page.
    bundles = {}
    for bundle_id, fields in enumerate(field_bundles):
        if isinstance(fields, str) or len(fields) < 2:
            raise ValueError("A field bundle requires at least two field names.")
        expected = None
        for position, name in enumerate(fields):
            region = regions.get(name)
            if name in bundles or region is None or not region.shape or not region.nbytes:
                raise ValueError(f"Unknown, empty, scalar or repeated bundle field: {name!r}.")
            if expected is not None and region.shape[0] != expected:
                raise ValueError("Bundled fields must have equal row counts.")
            expected = region.shape[0]
            bundles[name] = (bundle_id, position)
    groups = {}
    for name, region in sorted(regions.items()):
        if not region.nbytes:
            continue
        rows = region.shape[0] if region.shape else 1
        stride = region.nbytes // rows
        chunk = min(_LIMIT, max(1, min(rows_per_page, _LIMIT // stride)) * stride)
        window = rows_per_page * stride if name in bundles else chunk
        priority = (0, *bundles[name]) if name in bundles else (1, name)
        for group, base in enumerate(range(0, region.nbytes, window)):
            end = min(base + window, region.nbytes)
            for start in range(base, end, chunk):
                if len(groups) >= _MAX_ENTRIES:
                    raise ValueError("Too many packed pages. Increase rows_per_page.")
                groups[group, priority, start] = (name, region.offset + start, min(chunk, end - start))
    if not groups:
        raise ValueError("Cannot pack an empty shard.")
    count = max(key[0] for key in groups) + 1
    if order is None:
        order = range(count)
    if len(order) != count or set(order) != set(range(count)):
        raise ValueError("Expected a permutation of all physical page groups.")
    rank = {group: i for i, group in enumerate(order)}
    if bundle_major:
        def physical_order(key):
            group, priority, start = key
            bundle = priority[:2] if priority[0] == 0 else (1,)
            return bundle, rank[group], priority, start

        return [groups[key] for key in sorted(groups, key=physical_order)]
    return [groups[key] for key in sorted(groups, key=lambda key: (rank[key[0]], key[1], key[2]))]


def prepare_packed_pages(
    source: Path, *, rows_per_page: int = 8, order: Sequence[int] | None = None,
    min_saving: float = 0.05, rates: tuple[float, float] | None = None,
    field_bundles: Sequence[Sequence[str]] = (),
    bundle_major: bool = False,
    field_compression: Mapping[str, PageCompression] | None = None,
) -> Path:
    """Write one bounded shard at a time. Reuse an identical verified sidecar."""
    default = PageCompression(min_saving, rates)
    source = Path(source)
    target = _sidecar(source)
    layout = _layout(source, rows_per_page, order, field_bundles, bundle_major)
    policies = dict(field_compression or {})
    if policies.keys() - {name for name, _, _ in layout}:
        raise ValueError("Unknown or empty packed compression field.")
    if not all(isinstance(value, PageCompression) for value in policies.values()):
        raise TypeError("Expected PageCompression for each field.")
    # Preserve the v1 signature for artifacts prepared without overrides.
    signature = ([(offset, size) for _, offset, size in layout], float(min_saving), rates)
    if policies:
        signature += (sorted(policies.items()),)
    options = hashlib.sha256(ascii(signature).encode("ascii")).digest()
    if target.exists():
        reader = PackedPageReader(source)
        try:
            if reader.options != options:
                raise ValueError("Existing packed page layout or compression policy differs.")
            for page in reader.pages:
                reader.decode(page)
        finally:
            reader.close()
        return target
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".partial")
    index = bytearray()
    with source.open("rb") as src, temporary.open("xb") as out:
        for name, logical, size in layout:
            src.seek(logical)
            raw = src.read(size)
            if len(raw) != size:
                raise EOFError("Short source page.")
            data = policies.get(name, default).encode(raw)
            index.extend(_ENTRY.pack(logical, out.tell(), size, len(data), hashlib.sha256(raw).digest()))
            out.write(data)
        out.write(index)
        out.write(_FOOTER.pack(_MAGIC, len(layout), options, hashlib.sha256(options + index).digest()))
        out.flush()
        os.fsync(out.fileno())
    if target.exists():
        raise FileExistsError(target)
    temporary.rename(target)
    return target


class PackedPageReader(PackedShardReader):
    """Translate source byte ranges into verified physical pages with bounded decode."""

    traces_pages = True
    trace_lane = None

    def __init__(self, source: Path):
        super().__init__(_sidecar(source))
        try:
            self._open_index(source)
        except BaseException:
            self.close()
            raise

    def _open_index(self, source: Path):
        size = os.fstat(self.file.fileno()).st_size
        if size < _FOOTER.size:
            raise ValueError("Truncated packed page footer.")
        self.file.seek(size - _FOOTER.size)
        magic, count, self.options, digest = _FOOTER.unpack(self.file.read(_FOOTER.size))
        if magic != _MAGIC or not 0 < count <= _MAX_ENTRIES:
            raise ValueError("Unsupported packed page format.")
        index_at = size - _FOOTER.size - count * _ENTRY.size
        if index_at < 0:
            raise ValueError("Truncated packed page index.")
        self.file.seek(index_at)
        index = self.file.read(count * _ENTRY.size)
        if hashlib.sha256(self.options + index).digest() != digest:
            raise ValueError("Packed page index checksum mismatch.")
        self.metadata_read_bytes = size - index_at
        self.validation_bytes = 0
        self.decoded_bytes = 0
        self.compressed_reads = 0
        self.raw_reads = 0
        self._prefix_lock = threading.Lock()
        self._prefixes = {}
        self._decoding = {}
        self.prefix_reserved = 0
        self.prefix_read = self.prefix_used = self.prefix_discarded = 0
        physical_end = 0
        for _, physical, raw, stored, _ in _ENTRY.iter_unpack(index):
            if physical != physical_end or not 0 < stored <= raw <= _LIMIT:
                raise ValueError("Invalid packed page extent.")
            physical_end += stored
        if physical_end != index_at:
            raise ValueError("Invalid packed page payload size.")
        self.pages = sorted(_ENTRY.iter_unpack(index))
        self.starts = [page[0] for page in self.pages]
        end = 0
        with source.open("rb") as src:
            source_size = os.fstat(src.fileno()).st_size
            for logical, _, raw, _, checksum in self.pages:
                if logical < end or logical + raw > source_size:
                    raise ValueError("Invalid packed page source range.")
                src.seek(logical)
                if hashlib.sha256(src.read(raw)).digest() != checksum:
                    raise ValueError("Packed page source checksum mismatch.")
                self.validation_bytes += raw
                end = logical + raw

    def page_index(self, offset):
        index = bisect_right(self.starts, offset) - 1
        if index < 0 or offset >= self.starts[index] + self.pages[index][2]:
            raise ValueError("Requested range is outside packed tensor pages.")
        return index

    def covering_pages(self, offset, length):
        end = offset + length
        while offset < end:
            page = self.pages[self.page_index(offset)]
            yield page
            offset = page[0] + page[2]

    def share_decodes(self, primary):
        """Join verified logical pages across replicas before any I/O workers start."""
        self._prefix_lock = primary._prefix_lock
        self._decoding = primary._decoding

    @staticmethod
    def _decode_key(page):
        # Replica offsets, compressed sizes and physical order are independent.
        logical, _, raw, _, checksum = page
        return logical, raw, checksum

    def has_prefix(self, page):
        with self._prefix_lock:
            return page in self._prefixes

    def reserve_prefix(self, page, token):
        size = page[3] // 2
        with self._prefix_lock:
            if not size or page in self._prefixes or self._decode_key(page) in self._decoding:
                return False
            self._prefixes[page] = (token, Future())
            self.prefix_reserved += size
            return True

    def cancel_prefixes(self, token=None):
        with self._prefix_lock:
            if token is None:
                # Detach prior-generation reads. Their existing callers still
                # own their futures and must be allowed to finish.
                self._decoding.clear()
            for page, (owner, future) in list(self._prefixes.items()):
                if token is not None and owner is not token:
                    continue
                del self._prefixes[page]
                self.prefix_reserved -= page[3] // 2
                if not future.cancel() and future.done() and future.exception() is None:
                    self.prefix_discarded += page[3] // 2

    def read_prefix(self, page, token):
        with self._prefix_lock:
            entry = self._prefixes.get(page)
            if entry is None or entry[0] is not token:
                return
            future = entry[1]
            if not future.set_running_or_notify_cancel():
                return
        try:
            prefix = bytearray(page[3] // 2)
            started = time.perf_counter()
            super().readinto(memoryview(prefix), page[1])
            if (request := _request.get()) is not None:
                request.read(self.trace_shard, page[1], 0, len(prefix), started, page=True, replica_lane=self.trace_lane)
        except BaseException as exc:
            future.set_exception(exc)
            raise
        with self._prefix_lock:
            self.prefix_read += len(prefix)
            future.set_result(prefix)
            if self._prefixes.get(page) is not entry:
                self.prefix_discarded += len(prefix)

    def _take_prefix(self, page):
        with self._prefix_lock:
            entry = self._prefixes.get(page)
            if entry is None:
                return None
            future = entry[1]
            if future.cancel():
                del self._prefixes[page]
                self.prefix_reserved -= page[3] // 2
                return None
        # A queued warm job must never block mandatory I/O. Only join an
        # already issued read, without holding the prefix or file lock.
        try:
            prefix = future.result(timeout=0.010)
        except Exception:
            prefix = None
        with self._prefix_lock:
            if self._prefixes.get(page) is not entry:
                return None
            del self._prefixes[page]
            self.prefix_reserved -= page[3] // 2
            if prefix is not None:
                self.prefix_used += len(prefix)
            elif future.done() and future.exception() is None:
                self.prefix_discarded += page[3] // 2
        return prefix

    def decode(self, page, *, prefix=None):
        _, physical, raw, stored, checksum = page
        data = bytearray(stored)
        skip = len(prefix) if prefix is not None else 0
        if skip:
            data[:skip] = prefix
        super().readinto(memoryview(data)[skip:], physical + skip)
        if stored < raw:
            decoder = zlib.decompressobj()
            try:
                data = decoder.decompress(data, raw + 1)
            except zlib.error as exc:
                raise ValueError("Invalid compressed packed page.") from exc
            if not decoder.eof or decoder.unused_data or len(data) != raw:
                raise ValueError("Invalid packed page decoded length.")
        if hashlib.sha256(data).digest() != checksum:
            raise ValueError("Packed page payload checksum mismatch.")
        with self._count_lock:
            self.decoded_bytes += raw
            self.compressed_reads += int(stored < raw)
            self.raw_reads += int(stored == raw)
        return data

    def _read_page(self, page):
        # Only join synchronous decodes already owned by a running reader.
        # Never wait on work queued on the caller's own executor.
        key = self._decode_key(page)
        with self._prefix_lock:
            pending = self._decoding.get(key)
            if pending is None:
                self._decoding[key] = future = Future()
        if pending is not None:
            return pending.result(), 0
        try:
            prefix = self._take_prefix(page) if self._prefixes else None
            skip = len(prefix) if prefix is not None else 0
            data = self.decode(page, prefix=prefix) if skip else self.decode(page)
            future.set_result(data)
            return data, page[3] - skip
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._prefix_lock:
                if self._decoding.get(key) is future:
                    del self._decoding[key]

    def readinto(self, buffer, offset):
        return self.readinto_batch([(buffer, offset)])[0]

    def readinto_batch(self, requests, *, priority="high"):
        if priority not in {"low", "high"}:
            raise ValueError("Invalid packed page priority.")
        targets = defaultdict(list)
        counts = [0] * len(requests)
        for i, (buffer, offset) in enumerate(requests):
            view = buffer.cast("B")
            pos = 0
            while pos < len(view):
                index = self.page_index(offset)
                begin = offset - self.starts[index]
                take = min(len(view) - pos, self.pages[index][2] - begin)
                targets[index].append((i, view[pos:pos + take], begin))
                offset += take
                pos += take
        for index in sorted(targets, key=lambda i: self.pages[i][1]):
            page = self.pages[index]
            request = _request.get()
            started = time.perf_counter() if request is not None else None
            decoded, storage = self._read_page(page)
            data = memoryview(decoded)
            del decoded
            if request is not None and storage:
                request.read(self.trace_shard, page[1] + page[3] - storage, page[2], storage, started,
                             page=True, replica_lane=self.trace_lane)
            counts[targets[index][0][0]] += storage
            for _, destination, begin in targets[index]:
                destination[:] = data[begin:begin + len(destination)]
            del data
        return counts
