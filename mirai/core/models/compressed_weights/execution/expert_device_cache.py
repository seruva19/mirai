"""Byte-bounded device cache for immutable quantized expert operands."""

from __future__ import annotations

from collections import OrderedDict
from functools import wraps
import math
from threading import RLock
from typing import Any, Callable


ExpertDeviceCacheKey = tuple[str, int, str]
ExpertDeviceCacheValue = tuple[Any, Any]
_MAX_FREQUENCY = (1 << 31) - 1


def _tensor_bytes(value: Any) -> int:
    return int(value.numel()) * int(value.element_size())


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._generation_lock:
            return method(self, *args, **kwargs)
    return wrapped


class ExpertDeviceCache:
    """LRU cache that never exceeds its explicit device-memory capacity."""

    def __init__(
        self,
        capacity_bytes: int = 0,
        *,
        admission_policy: str = "lru",
        frequency_capacity: int = 4096,
        hot_fraction: float = 0.5,
    ) -> None:
        capacity = int(capacity_bytes)
        if capacity < 0:
            raise ValueError("Expert device cache capacity must be >= 0 bytes.")
        policy = str(admission_policy).strip().lower()
        if policy not in {"lru", "routing_frequency", "oled_temporal", "mira_hot_stage"}:
            raise ValueError(
                "Expert device cache admission policy must be lru or "
                "routing_frequency, oled_temporal or mira_hot_stage."
            )
        fraction = float(hot_fraction)
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError("Expert cache hot fraction must be finite and between 0 and 1.")
        hot_bytes = int(capacity * fraction)
        if policy == "mira_hot_stage" and not 0 < hot_bytes < capacity:
            raise ValueError("HOT and STAGE must each have a positive byte capacity.")
        frequency_capacity = int(frequency_capacity)
        if frequency_capacity <= 0:
            raise ValueError("Expert device cache frequency capacity must be > 0.")
        self._capacity_bytes = capacity
        self._admission_policy = policy
        self._frequency_capacity = frequency_capacity
        self._hot_fraction = fraction
        self._entries: OrderedDict[
            ExpertDeviceCacheKey, tuple[ExpertDeviceCacheValue, int]
        ] = OrderedDict()
        self._frequencies: OrderedDict[ExpertDeviceCacheKey, int] = OrderedDict()
        self._temporal_demand: dict[ExpertDeviceCacheKey, int] = {}
        self._hot_capacity = hot_bytes
        self._tier: dict[ExpertDeviceCacheKey, str] = {}
        self._mira_sizes: dict[ExpertDeviceCacheKey, int] = {}
        self._mira_scores: dict[ExpertDeviceCacheKey, float] = {}
        self._pending: dict[ExpertDeviceCacheKey, tuple[Any, ExpertDeviceCacheValue]] = {}
        self._async_entries: set[ExpertDeviceCacheKey] = set()
        # A generation is a cache lineage, not a count of individual mutations.
        self._generation = 0
        self._generation_lock = RLock()
        self._readers: dict[ExpertDeviceCacheKey, int] = {}
        self._reader_fences: list[tuple[ExpertDeviceCacheKey, Any]] = []
        self._resident_bytes = 0
        self._peak_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._oversize_rejections = 0
        self._admission_rejections = 0
        self._request_calls = 0
        self._requested_rows = 0
        self._request_hit_rows = 0
        self._request_miss_rows = 0
        self._unique_transferred_rows = 0
        self._deduplicated_miss_rows = 0
        self._transferred_bytes = 0
        self._prefetch_transferred_bytes = 0
        self._coalesced_requests = 0
        self._transfer_fallback_requests = 0

    def __deepcopy__(self, memo: dict[int, Any]) -> "ExpertDeviceCache":
        clone = ExpertDeviceCache(
            self._capacity_bytes,
            admission_policy=self._admission_policy,
            frequency_capacity=self._frequency_capacity,
            hot_fraction=self._hot_fraction,
        )
        memo[id(self)] = clone
        return clone

    def _observe(self, key: ExpertDeviceCacheKey) -> int:
        frequency = min(_MAX_FREQUENCY, self._frequencies.pop(key, 0) + 1)
        self._frequencies[key] = frequency
        while len(self._frequencies) > self._frequency_capacity:
            self._frequencies.popitem(last=False)
        return frequency

    @property
    def enabled(self) -> bool:
        return self._capacity_bytes > 0

    @property
    def admission_policy(self) -> str:
        return self._admission_policy

    @staticmethod
    def key(namespace: str, expert: int, device: Any) -> ExpertDeviceCacheKey:
        return str(namespace), int(expert), str(device)

    @_synchronized
    def get(self, key: ExpertDeviceCacheKey) -> ExpertDeviceCacheValue | None:
        if not self.enabled:
            return None
        self._observe(key)
        if self._admission_policy == "mira_hot_stage" and self._tier.get(key) == "stage":
            size = self._entries[key][1]
            if self._mira_room(key, size, "hot"):
                self._tier[key] = "hot"
        entry = self._entries.pop(key, None)
        if entry is None:
            self._misses += 1
            return None
        self._entries[key] = entry
        pending = self._pending.get(key)
        if key in self._async_entries:
            import torch

            stream = torch.cuda.current_stream(device=entry[0][0].device)
            if pending is not None:
                stream.wait_event(pending[0])
            for tensor in entry[0]:
                tensor.record_stream(stream)
        self._hits += 1
        return entry[0]

    @_synchronized
    def contains(self, key: ExpertDeviceCacheKey) -> bool:
        """Include transfers still in flight without waiting or updating recency."""
        return key in self._entries

    def availability_snapshot(self) -> tuple[int, frozenset[ExpertDeviceCacheKey]]:
        """Return the lineage and ready physical keys without changing cache state.

        Pending transfers are excluded even when their event has completed but
        has not yet been reaped. This is intentionally conservative.
        """
        with self._generation_lock:
            return self._generation, frozenset(self._entries.keys() - self._pending.keys())

    def generation(self) -> int:
        """Return the cache lineage without enumerating resident entries."""
        with self._generation_lock:
            return self._generation

    @_synchronized
    def reprioritize_ready(self, priorities: dict[ExpertDeviceCacheKey, float], *, generation: int) -> None:
        """Reorder ready LRU entries within their existing positions after access.

        Larger predicted eviction distances move toward eviction. Unrelated
        cache entries retain their positions; no entry is loaded or evicted.
        """
        if self._admission_policy != "lru" or generation != self._generation:
            raise ValueError("CECAR replacement requires the original LRU cache generation.")
        if any(key not in self._entries or key in self._pending
               or not math.isfinite(float(value)) or float(value) < 0
               for key, value in priorities.items()):
            raise ValueError("CECAR replacement requires finite scores for ready entries.")
        positions = list(self._entries)
        selected = sorted((key for key in positions if key in priorities),
                          key=lambda key: -float(priorities[key]))
        ordered = iter(selected)
        self._entries = OrderedDict(
            (replacement, self._entries[replacement])
            for key in positions
            for replacement in (next(ordered) if key in priorities else key,)
        )

    @_synchronized
    def acquire(
        self, key: ExpertDeviceCacheKey, *, wait_for_pending: bool = False,
    ) -> ExpertDeviceCacheLease | None:
        """Pin an entry, optionally ordering the current stream after its transfer."""
        self._reap_readers()
        if key in self._pending and not wait_for_pending:
            return None
        value = self.get(key)
        if value is None:
            return None
        self._readers[key] = self._readers.get(key, 0) + 1
        return ExpertDeviceCacheLease(self, key, value)

    def _reap_readers(self) -> None:
        if not self._reader_fences:
            return
        for key, fence in tuple(self._reader_fences):
            if fence.query():
                self._reader_fences.remove((key, fence))
                self._release_reader(key)

    def _release_reader(self, key: ExpertDeviceCacheKey) -> None:
        remaining = self._readers[key] - 1
        if remaining:
            self._readers[key] = remaining
        else:
            del self._readers[key]

    def put_if_generation(
        self, key: ExpertDeviceCacheKey, value: ExpertDeviceCacheValue, *, generation: int,
    ) -> bool:
        """Publish an asynchronous result only into its original lineage."""
        with self._generation_lock:
            if generation != self._generation or key in self._entries:
                return False
            return self.put(key, value)

    def load_ticket(self, key: ExpertDeviceCacheKey) -> ExpertDeviceCacheLoadTicket:
        """Capture the current generation for an independently produced load."""
        generation, _keys = self.availability_snapshot()
        return ExpertDeviceCacheLoadTicket(self, key, generation)

    @_synchronized
    def set_temporal_demand(self, scores: dict[ExpertDeviceCacheKey, int]) -> None:
        """Replace predicted next-visit load; the caller owns route lineage."""
        if self._admission_policy != "oled_temporal":
            raise RuntimeError("Temporal demand requires oled_temporal admission.")
        if len(scores) > self._frequency_capacity or any(type(v) is not int or v < 0 for v in scores.values()):
            raise ValueError("Temporal demand must be non-negative and metadata-bounded.")
        self._temporal_demand = {key: int(value) for key, value in scores.items()}

    @_synchronized
    def configure_mira_layout(self, sizes: dict[ExpertDeviceCacheKey, int]) -> None:
        """Install the complete validated physical layout for this generation."""
        if self._admission_policy != "mira_hot_stage" or self._entries:
            raise RuntimeError("HOT/STAGE layout requires an empty matching cache.")
        if not sizes or any(type(size) is not int or size <= 0 for size in sizes.values()):
            raise ValueError("HOT/STAGE physical sizes must be positive.")
        self._mira_sizes = dict(sizes)

    @_synchronized
    def set_mira_savings(self, scores: dict[ExpertDeviceCacheKey, float]) -> None:
        if self._admission_policy != "mira_hot_stage" or not self._mira_sizes:
            raise RuntimeError("HOT/STAGE savings require a validated layout.")
        if any(key not in self._mira_sizes or not math.isfinite(score) or score < 0
               for key, score in scores.items()):
            raise ValueError("HOT/STAGE savings must be finite and match the physical layout.")
        self._mira_scores = dict(scores)

    def _mira_room(self, key: ExpertDeviceCacheKey, size: int, tier: str) -> bool:
        """Choose all victims before mutating; a failed promotion keeps STAGE intact."""
        if self._mira_sizes.get(key) != size:
            raise ValueError("HOT/STAGE entry does not match the measured physical layout.")
        self._reap_pending()
        self._reap_readers()
        limit = self._hot_capacity if tier == "hot" else self._capacity_bytes - self._hot_capacity
        occupied = sum(entry[1] for resident, entry in self._entries.items()
                       if self._tier.get(resident) == tier and resident != key)
        needed = occupied + size - limit
        if needed <= 0:
            return True
        candidate = (-self._mira_scores.get(key, 0.0), key)
        victims = sorted(
            (resident for resident in self._entries if resident != key
             and self._tier.get(resident) == tier and resident not in self._pending
             and resident not in self._readers),
            key=lambda resident: (-self._mira_scores.get(resident, 0.0), resident),
            reverse=True,
        )
        selected = []
        for victim in victims:
            if candidate >= (-self._mira_scores.get(victim, 0.0), victim):
                break
            selected.append(victim)
            needed -= self._entries[victim][1]
            if needed <= 0:
                break
        if needed > 0:
            self._admission_rejections += 1
            return False
        for victim in selected:
            _value, old_size = self._entries.pop(victim)
            self._resident_bytes -= old_size
            self._tier.pop(victim)
            self._async_entries.discard(victim)
            self._evictions += 1
        return True

    def _reap_pending(self) -> None:
        for key, (event, _source) in tuple(self._pending.items()):
            if event.query():
                del self._pending[key]

    def _temporal_room(self, key: ExpertDeviceCacheKey, size: int) -> bool:
        """Reserve capacity without evicting an unfinished H2D transfer."""
        self._reap_pending()
        self._reap_readers()
        prior_size = self._entries[key][1] if key in self._entries else 0
        needed = self._resident_bytes - prior_size + size - self._capacity_bytes
        if needed <= 0:
            return True
        candidate = self._temporal_demand.get(key, 0)
        victims = sorted(
            (resident for resident in self._entries
             if resident != key and resident not in self._pending and resident not in self._readers),
            key=lambda resident: self._temporal_demand.get(resident, 0),
        )
        selected: list[ExpertDeviceCacheKey] = []
        for victim in victims:
            if self._temporal_demand.get(victim, 0) >= candidate:
                break
            selected.append(victim)
            needed -= self._entries[victim][1]
            if needed <= 0:
                break
        if needed > 0:
            self._admission_rejections += 1
            return False
        for victim in selected:
            _value, old_size = self._entries.pop(victim)
            self._resident_bytes -= old_size
            self._async_entries.discard(victim)
            self._evictions += 1
        return True

    @_synchronized
    def prefetch(
        self,
        key: ExpertDeviceCacheKey,
        source: Callable[[], ExpertDeviceCacheValue],
        *,
        device: Any,
        stream: Any,
    ) -> bool:
        """Queue one pinned-host pair on a CUDA stream, deduplicating in-flight work."""
        if self._admission_policy not in {"oled_temporal", "mira_hot_stage"}:
            raise RuntimeError("Temporal prefetch requires oled_temporal admission.")
        if not self.enabled or self.contains(key):
            return False
        import torch

        target = torch.device(device)
        if target.type != "cuda" or torch.device(stream.device) != target or torch.device(key[2]) != target:
            raise ValueError("Temporal prefetch requires a stream on the target CUDA device.")
        host = source()
        if len(host) != 2 or any(t.device.type != "cpu" or not t.is_pinned() for t in host):
            raise ValueError("Temporal prefetch requires pinned CPU tensor pairs.")
        size = sum(_tensor_bytes(tensor) for tensor in host)
        if size > self._capacity_bytes:
            self._oversize_rejections += 1
            return False
        if self._admission_policy == "mira_hot_stage":
            if not self._mira_room(key, size, "stage"):
                return False
        elif not self._temporal_room(key, size):
            return False
        with torch.cuda.stream(stream):
            value = tuple(tensor.detach().to(device=target, non_blocking=True) for tensor in host)
            event = torch.cuda.Event()
            event.record(stream)
        self._entries[key] = (value, size)
        if self._admission_policy == "mira_hot_stage":
            self._tier[key] = "stage"
        self._pending[key] = (event, host)
        self._async_entries.add(key)
        self._resident_bytes += size
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        self._prefetch_transferred_bytes += size
        return True

    @_synchronized
    def put(
        self,
        key: ExpertDeviceCacheKey,
        value: ExpertDeviceCacheValue,
    ) -> bool:
        if not self.enabled:
            return False
        self._reap_readers()
        if key in self._readers:
            self._admission_rejections += 1
            return False
        if key not in self._frequencies:
            self._observe(key)
        immutable_value = tuple(tensor.detach() for tensor in value)
        size = sum(_tensor_bytes(tensor) for tensor in immutable_value)
        if size > self._capacity_bytes:
            self._oversize_rejections += 1
            return False
        if self._admission_policy == "mira_hot_stage":
            self._reap_pending()
            if self._mira_sizes.get(key) != size:
                raise ValueError("HOT/STAGE entry does not match the measured physical layout.")
            if key in self._pending:
                return False
            if key in self._entries:
                if self._tier[key] == "stage" and self._mira_room(key, size, "hot"):
                    self._tier[key] = "hot"
                return True
            if not self._mira_room(key, size, "hot"):
                return False
            # Demand rows may be views into a larger batched transfer allocation.
            if any(getattr(tensor.device, "type", None) == "cuda" for tensor in immutable_value):
                if any(str(tensor.device) != key[2] for tensor in immutable_value):
                    raise ValueError("HOT/STAGE tensors must share their physical key device.")
            immutable_value = tuple(tensor.clone() for tensor in immutable_value)
            event = None
            if any(getattr(tensor.device, "type", None) == "cuda" for tensor in immutable_value):
                import torch

                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(device=immutable_value[0].device))
            self._entries[key] = (immutable_value, size)
            self._tier[key] = "hot"
            if event is not None:
                self._pending[key] = (event, value)
                self._async_entries.add(key)
            self._resident_bytes += size
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
            return True
        if self._admission_policy == "oled_temporal":
            self._reap_pending()
            if key in self._pending or not self._temporal_room(key, size):
                return False
            prior = self._entries.pop(key, None)
            if prior is not None:
                self._resident_bytes -= prior[1]
            # Clone sliced views into larger batched transfer allocations so
            # one cached expert never pins the entire gather buffer in VRAM.
            immutable_value = tuple(
                tensor.clone()
                if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size()
                else tensor
                for tensor in immutable_value
            )
            self._async_entries.discard(key)
            self._entries[key] = (immutable_value, size)
            self._resident_bytes += size
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
            return True
        prior = self._entries.get(key)
        needed = self._resident_bytes - (prior[1] if prior is not None else 0) + size - self._capacity_bytes
        if needed > 0 and self._readers:
            available = sum(entry[1] for resident, entry in self._entries.items()
                            if resident != key and resident not in self._readers)
            if available < needed:
                self._admission_rejections += 1
                return False
        prior = self._entries.pop(key, None)
        if prior is not None:
            self._resident_bytes -= prior[1]
        candidate_frequency = max(1, self._frequencies.get(key, 0))
        if (
            self._admission_policy == "routing_frequency"
            and prior is None
            and self._entries
            and self._resident_bytes + size > self._capacity_bytes
        ):
            candidates = (resident for resident in self._entries if resident not in self._readers)
            victim_key = min(candidates, key=lambda resident: self._frequencies.get(resident, 0), default=None)
            if victim_key is None or candidate_frequency <= self._frequencies.get(victim_key, 0):
                self._admission_rejections += 1
                return False
        while self._entries and self._resident_bytes + size > self._capacity_bytes:
            if self._admission_policy == "routing_frequency":
                old_key = min(
                    (resident for resident in self._entries if resident not in self._readers),
                    key=lambda resident_key: self._frequencies.get(resident_key, 0),
                )
                _old_value, old_size = self._entries.pop(old_key)
            else:
                old_key = next(resident for resident in self._entries if resident not in self._readers)
                _old_value, old_size = self._entries.pop(old_key)
            self._resident_bytes -= old_size
            self._evictions += 1
        self._entries[key] = (immutable_value, size)
        self._resident_bytes += size
        self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
        return True

    def clear(self) -> None:
        with self._generation_lock:
            self._reap_readers()
            queued: dict[ExpertDeviceCacheKey, int] = {}
            for key, _fence in self._reader_fences:
                queued[key] = queued.get(key, 0) + 1
            if any(count != queued.get(key, 0) for key, count in self._readers.items()):
                raise RuntimeError("Cannot clear expert cache while entries are leased.")
            for _key, fence in self._reader_fences:
                synchronize = getattr(fence, "synchronize", None)
                if not callable(synchronize):
                    raise RuntimeError("Outstanding expert reader fence cannot be synchronized.")
                synchronize()
            self._reap_readers()
            if self._readers:
                raise RuntimeError("Expert reader fence did not complete during synchronization.")
            for event, _source in self._pending.values():
                event.synchronize()
            self._generation += 1
            self._entries.clear()
            self._frequencies.clear()
            self._pending.clear()
            self._async_entries.clear()
            self._temporal_demand.clear()
            self._tier.clear()
            self._mira_sizes.clear()
            self._mira_scores.clear()
            self._resident_bytes = 0

    def record_transfer_request(
        self,
        *,
        requested_rows: int,
        hit_rows: int,
        miss_rows: int,
        unique_transferred_rows: int,
        transferred_bytes: int,
        coalesced: bool,
        fallback: bool,
    ) -> None:
        """Record scalar transfer accounting without retaining route identities."""

        requested = int(requested_rows)
        hits = int(hit_rows)
        misses = int(miss_rows)
        unique = int(unique_transferred_rows)
        moved = int(transferred_bytes)
        if min(requested, hits, misses, unique, moved) < 0:
            raise ValueError("Expert transfer telemetry values must be non-negative.")
        if hits + misses != requested:
            raise ValueError("Expert transfer hit and miss rows must equal requested rows.")
        if unique > misses:
            raise ValueError("Unique transferred rows cannot exceed miss rows.")
        if coalesced and fallback:
            raise ValueError("A transfer request cannot be coalesced and fallback.")
        self._request_calls += 1
        self._requested_rows += requested
        self._request_hit_rows += hits
        self._request_miss_rows += misses
        self._unique_transferred_rows += unique
        self._deduplicated_miss_rows += misses - unique
        self._transferred_bytes += moved
        self._coalesced_requests += int(bool(coalesced))
        self._transfer_fallback_requests += int(bool(fallback))

    def snapshot(self) -> dict[str, object]:
        result = {
            "enabled": self.enabled,
            "admission_policy": self._admission_policy,
            "capacity_bytes": self._capacity_bytes,
            "resident_bytes": self._resident_bytes,
            "peak_bytes": self._peak_bytes,
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "oversize_rejections": self._oversize_rejections,
            "admission_rejections": self._admission_rejections,
            "frequency_entries": len(self._frequencies),
            "frequency_capacity": self._frequency_capacity,
            "transfer_request_calls": self._request_calls,
            "transfer_requested_rows": self._requested_rows,
            "transfer_hit_rows": self._request_hit_rows,
            "transfer_miss_rows": self._request_miss_rows,
            "transfer_unique_rows": self._unique_transferred_rows,
            "transfer_deduplicated_rows": self._deduplicated_miss_rows,
            "transfer_bytes": self._transferred_bytes,
            "prefetch_transfer_bytes": self._prefetch_transferred_bytes,
            "transfer_coalesced_requests": self._coalesced_requests,
            "transfer_fallback_requests": self._transfer_fallback_requests,
        }
        if self._admission_policy == "oled_temporal":
            result["temporal_pending_transfers"] = len(self._pending)
        if self._admission_policy == "mira_hot_stage":
            result["temporal_pending_transfers"] = len(self._pending)
            result["hot_capacity_bytes"] = self._hot_capacity
            result["stage_capacity_bytes"] = self._capacity_bytes - self._hot_capacity
            result["hot_bytes"] = sum(entry[1] for key, entry in self._entries.items() if self._tier[key] == "hot")
            result["stage_bytes"] = sum(entry[1] for key, entry in self._entries.items() if self._tier[key] == "stage")
        return result


class ExpertDeviceCacheLease:
    """A cache entry pin; CUDA readers release with a completion event."""

    def __init__(self, cache: ExpertDeviceCache, key: ExpertDeviceCacheKey,
                 value: ExpertDeviceCacheValue) -> None:
        self._cache = cache
        self.key = key
        self.value = value
        self._released = False

    def release(self, fence: Any | None = None) -> None:
        with self._cache._generation_lock:
            if self._released:
                raise RuntimeError("Expert cache lease has already been released.")
            if fence is None:
                if any(getattr(tensor.device, "type", None) == "cuda" for tensor in self.value):
                    raise RuntimeError("CUDA cache readers require a completion fence.")
                self._cache._release_reader(self.key)
            else:
                if not callable(getattr(fence, "query", None)):
                    raise TypeError("Expert cache reader fence must support query().")
                self._cache._reader_fences.append((self.key, fence))
            self._released = True


class ExpertDeviceCacheLoadTicket:
    """Cancelable publication of a completed load into one cache generation."""

    def __init__(self, cache: ExpertDeviceCache, key: ExpertDeviceCacheKey, generation: int) -> None:
        self._cache, self.key, self.generation = cache, key, generation
        self._lock = RLock()
        self._closed = False

    def cancel(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._closed = True
            return True

    def publish(self, value: ExpertDeviceCacheValue, *, fence: Any | None = None) -> bool:
        """Publish only after a CUDA producer reports completion; never block."""
        with self._lock:
            if self._closed:
                return False
            if any(getattr(tensor.device, "type", None) == "cuda" for tensor in value):
                if fence is None or not callable(getattr(fence, "query", None)):
                    raise ValueError("CUDA load publication requires a completion fence.")
                if not fence.query():
                    return False
            self._closed = True
            return self._cache.put_if_generation(self.key, value, generation=self.generation)


__all__ = [
    "ExpertDeviceCache", "ExpertDeviceCacheKey", "ExpertDeviceCacheLease",
    "ExpertDeviceCacheLoadTicket", "ExpertDeviceCacheValue",
]
