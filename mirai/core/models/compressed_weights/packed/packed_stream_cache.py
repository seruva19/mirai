"""Bounded host cache for packed-stream slice and canonical expert-set requests."""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any


PackedStreamCacheKey = tuple[str, str, tuple[int, ...]]
PackedStreamCacheValue = tuple[Any, ...]


class PackedStreamHostCache:
    """Byte-bounded LRU over immutable host tensors returned by range reads."""

    def __init__(self, capacity_bytes: int = 0) -> None:
        capacity = int(capacity_bytes)
        if capacity < 0:
            raise ValueError("Packed stream cache capacity must be >= 0 bytes.")
        self._capacity_bytes = capacity
        self._entries: OrderedDict[
            PackedStreamCacheKey, tuple[PackedStreamCacheValue, int]
        ] = OrderedDict()
        self._resident_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._misses = 0
        self._hit_bytes = 0
        self._evictions = 0
        self._evicted_bytes = 0
        self._oversize_rejections = 0
        self._reservation_skips = 0
        self._reservations: dict[int, tuple[PackedStreamCacheKey, ...]] = {}
        self._reserved_counts: Counter[PackedStreamCacheKey] = Counter()
        self._next_reservation_token = 1
        self._layer_stats: dict[str, dict[str, int]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._capacity_bytes > 0

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    def contains(self, key: PackedStreamCacheKey) -> bool:
        with self._lock:
            return key in self._entries

    def reserve(self, keys: Sequence[PackedStreamCacheKey]) -> int:
        """Reserve cache keys by reference count without pinning extra memory."""

        unique = tuple(dict.fromkeys(keys))
        with self._lock:
            token = self._next_reservation_token
            self._next_reservation_token += 1
            self._reservations[token] = unique
            for key in unique:
                self._reserved_counts[key] += 1
            return token

    def release(self, token: int) -> None:
        with self._lock:
            keys = self._reservations.pop(int(token), None)
            if keys is None:
                raise KeyError(f"Unknown packed stream cache reservation token {token!r}.")
            for key in keys:
                remaining = self._reserved_counts[key] - 1
                if remaining:
                    self._reserved_counts[key] = remaining
                else:
                    del self._reserved_counts[key]

    @contextmanager
    def reservation(self, keys: Sequence[PackedStreamCacheKey]) -> Iterator[int]:
        token = self.reserve(keys)
        try:
            yield token
        finally:
            self.release(token)

    def get(
        self, key: PackedStreamCacheKey, *, miss_bytes: int = 0
    ) -> PackedStreamCacheValue | None:
        if not self.enabled:
            return None
        with self._lock:
            tensor_key = str(key[1])
            stats = self._layer_stats.setdefault(
                tensor_key, {"hits": 0, "misses": 0, "hit_bytes": 0, "miss_bytes": 0}
            )
            entry = self._entries.pop(key, None)
            if entry is None:
                self._misses += 1
                stats["misses"] += 1
                stats["miss_bytes"] += max(0, int(miss_bytes))
                return None
            self._entries[key] = entry
            tensors, nbytes = entry
            self._hits += 1
            self._hit_bytes += int(nbytes)
            stats["hits"] += 1
            stats["hit_bytes"] += int(nbytes)
            return tensors

    def put(
        self,
        key: PackedStreamCacheKey,
        tensors: Sequence[Any],
    ) -> bool:
        if not self.enabled:
            return False
        value = tuple(tensors)
        nbytes = sum(_tensor_nbytes(tensor) for tensor in value)
        if nbytes > self._capacity_bytes:
            with self._lock:
                self._oversize_rejections += 1
            return False
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._resident_bytes -= int(previous[1])
            while self._resident_bytes + nbytes > self._capacity_bytes:
                victim = next(
                    (
                        candidate
                        for candidate in self._entries
                        if self._reserved_counts.get(candidate, 0) == 0
                    ),
                    None,
                )
                if victim is None:
                    if previous is not None:
                        self._entries[key] = previous
                        self._resident_bytes += int(previous[1])
                    self._reservation_skips += 1
                    return False
                evicted_bytes = int(self._entries.pop(victim)[1])
                self._resident_bytes -= evicted_bytes
                self._evictions += 1
                self._evicted_bytes += evicted_bytes
            self._entries[key] = (value, nbytes)
            self._resident_bytes += nbytes
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._resident_bytes = 0

    def layer_snapshot(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            return {
                tensor_key: {
                    **stats,
                    "miss_rate": (
                        float(stats["misses"]) / float(stats["hits"] + stats["misses"])
                        if stats["hits"] + stats["misses"]
                        else 0.0
                    ),
                }
                for tensor_key, stats in sorted(self._layer_stats.items())
            }

    def _worst_layer(self) -> tuple[str, float, int]:
        worst_key = ""
        worst_rate = 0.0
        worst_bytes = 0
        for tensor_key, stats in sorted(self._layer_stats.items()):
            accesses = stats["hits"] + stats["misses"]
            rate = float(stats["misses"]) / float(accesses) if accesses else 0.0
            miss_bytes = int(stats["miss_bytes"])
            if (
                rate > worst_rate
                or (rate == worst_rate and miss_bytes > worst_bytes)
                or (rate == worst_rate and miss_bytes == worst_bytes and not worst_key and tensor_key)
            ):
                worst_key = tensor_key
                worst_rate = rate
                worst_bytes = miss_bytes
        return worst_key, worst_rate, worst_bytes

    def snapshot(self) -> dict[str, int | float | str]:
        with self._lock:
            worst_key, worst_rate, worst_bytes = self._worst_layer()
            return {
                "cache_capacity_bytes": int(self._capacity_bytes),
                "cache_resident_bytes": int(self._resident_bytes),
                "cache_peak_bytes": int(self._peak_bytes),
                "cache_entries": len(self._entries),
                "cache_hits": int(self._hits),
                "cache_misses": int(self._misses),
                "cache_hit_bytes": int(self._hit_bytes),
                "cache_evictions": int(self._evictions),
                "cache_evicted_bytes": int(self._evicted_bytes),
                "cache_oversize_rejections": int(self._oversize_rejections),
                "cache_reserved_keys": len(self._reserved_counts),
                "cache_active_reservations": len(self._reservations),
                "cache_reservation_skips": int(self._reservation_skips),
                "worst_layer_key": worst_key,
                "worst_layer_miss_rate": float(worst_rate),
                "worst_layer_miss_bytes": int(worst_bytes),
            }


def packed_stream_cache_key(
    tensor_key: str,
    indices: Sequence[int],
    *,
    access: str = "batch",
) -> PackedStreamCacheKey:
    return str(access), str(tensor_key), tuple(int(index) for index in indices)


def _tensor_nbytes(tensor: Any) -> int:
    return int(tensor.numel()) * int(tensor.element_size())
