"""Byte-bounded device cache for immutable quantized expert operands."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from functools import wraps
import math
from threading import RLock
from typing import Any, Callable, ContextManager, Iterator, Protocol


ExpertDeviceCacheKey = tuple[str, int, str]
ExpertDeviceCacheValue = tuple[Any, Any]
_MAX_FREQUENCY = (1 << 31) - 1


def _tensor_bytes(value: Any) -> int:
    return int(value.numel()) * int(value.element_size())


def _compact_rows(value: ExpertDeviceCacheValue) -> ExpertDeviceCacheValue:
    return tuple(
        tensor.clone() if tensor.untyped_storage().nbytes() > _tensor_bytes(tensor) else tensor
        for tensor in value
    )


def _synchronized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._generation_lock:
            return method(self, *args, **kwargs)
    return wrapped


class _BudgetPlanner(Protocol):
    def lend_reservation(
        self, source: str, owner: str, amount: int, *, expected: int, coordinator: object | None = None,
    ) -> ContextManager[None]: ...


class ExpertDeviceCache:
    """LRU cache that never exceeds its explicit device-memory capacity."""

    def __init__(
        self,
        capacity_bytes: int = 0,
        *,
        admission_policy: str = "lru",
        frequency_capacity: int = 4096,
        hot_fraction: float = 0.5,
        hysteresis_ratio: float = 1.0,
        hysteresis_margin: float = 0.0,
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
        for name, value, minimum in (("ratio", hysteresis_ratio, 1.0), ("margin", hysteresis_margin, 0.0)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
                raise ValueError(f"hysteresis_{name} must be finite and >= {minimum}.")
        self._ratio = float(hysteresis_ratio)
        self._margin = float(hysteresis_margin)
        self._hysteresis = self._ratio > 1 or self._margin > 0
        if self._hysteresis and (policy == "lru" or not capacity):
            raise ValueError("Cache hysteresis requires a positive cache and score-based admission.")
        self._hysteresis_rejections = 0
        self._base_capacity = self._capacity_bytes = capacity
        self._loans: dict[str, int] = {}
        self._planner: _BudgetPlanner | None = None
        self._reservation = ""
        self._loan_coordinator = object()
        self._lend_count = 0
        self._admission_policy = policy
        self._frequency_capacity = frequency_capacity
        self._hot_fraction = fraction
        self._entries: OrderedDict[
            ExpertDeviceCacheKey, tuple[ExpertDeviceCacheValue, int]
        ] = OrderedDict()
        self._frequencies: OrderedDict[ExpertDeviceCacheKey, int] = OrderedDict()
        self._protected_projections: tuple[str, ...] = ()
        self._temporal_demand: dict[ExpertDeviceCacheKey, int] = {}
        self._distances: dict[ExpertDeviceCacheKey, int] = {}
        self._deferred_discard: set[ExpertDeviceCacheKey] = set()
        self._speculative: set[ExpertDeviceCacheKey] = set()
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
            self._base_capacity,
            hysteresis_ratio=self._ratio,
            hysteresis_margin=self._margin,
            admission_policy=self._admission_policy,
            frequency_capacity=self._frequency_capacity,
            hot_fraction=self._hot_fraction,
        )
        memo[id(self)] = clone
        return clone

    def _evict(self, victims: list[ExpertDeviceCacheKey]) -> None:
        for victim in victims:
            self._resident_bytes -= self._entries.pop(victim)[1]
            self._tier.pop(victim, None)
            self._async_entries.discard(victim)
            self._deferred_discard.discard(victim)
            self._speculative.discard(victim)
            self._evictions += 1

    def _temporal_priority(self, key: ExpertDeviceCacheKey) -> tuple[int, int]:
        return -self._distances.get(key, 3), self._temporal_demand.get(key, 0)

    def _shrink_victims(self, target: int) -> list[ExpertDeviceCacheKey]:
        # Query fences without changing ownership until the reservation succeeds.
        readers = self._readers.copy()
        for key, fence in self._reader_fences:
            if fence.query():
                readers[key] -= 1
        tiers = {None: target}
        if self._admission_policy == "mira_hot_stage":
            hot = int(target * self._hot_fraction)
            tiers = {"stage": target - hot, "hot": hot}
        selected = []
        for tier, limit in tiers.items():
            keys = [k for k in self._entries if self._tier.get(k) == tier]
            needed = sum(self._entries[k][1] for k in keys) - limit
            if needed <= 0:
                continue
            if tier:
                keys.sort(key=lambda k: (-self._mira_scores.get(k, 0), k), reverse=True)
            elif self._admission_policy == "oled_temporal":
                keys.sort(key=self._temporal_priority)
            elif self._admission_policy == "routing_frequency":
                keys.sort(key=lambda k: self._frequencies.get(k, 0))
            for key in keys:
                if readers.get(key) or key[0] in self._protected_projections:
                    continue
                if key in self._pending and not self._pending[key][0].query():
                    continue
                selected.append(key)
                needed -= self._entries[key][1]
                if needed <= 0:
                    break
            if needed > 0:
                raise MemoryError("Protected projections, readers or transfers prevent budget lending.")
        return selected

    @contextmanager
    def lend_vram_budget(
        self, owner: str, lend_bytes: int, *, planner: _BudgetPlanner | None = None,
        cache_reservation: str = "expert_device_cache",
    ) -> Iterator[None]:
        """Temporarily shrink the cache. Evicted rows stay cold after repayment."""
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Loan owner must be a non-empty string.")
        if type(lend_bytes) is not int or lend_bytes < 0:
            raise ValueError("Loan bytes must be a nonnegative integer.")
        if not lend_bytes:
            yield
            return
        if not isinstance(cache_reservation, str) or not cache_reservation.strip():
            raise ValueError("Cache reservation must be a non-empty string.")
        owner, source = owner.strip(), cache_reservation.strip()
        transfer = ExitStack()
        with self._generation_lock:
            if owner == source or owner in self._loans or lend_bytes > self._capacity_bytes:
                raise ValueError("Conflicting borrower or insufficient cache capacity.")
            if self._loans and (planner is not self._planner or source != self._reservation):
                raise ValueError("Overlapping loans require the same planner and cache reservation.")
            target = self._capacity_bytes - lend_bytes
            victims = self._shrink_victims(target)
            if planner is not None:
                transfer.enter_context(planner.lend_reservation(
                    source, owner, lend_bytes, expected=self._capacity_bytes, coordinator=self._loan_coordinator,
                ))
            for key in victims:
                self._pending.pop(key, None)
                self._readers.pop(key, None)
            if self._reader_fences:
                removed = set(victims)
                self._reader_fences = [(k, fence) for k, fence in self._reader_fences if k not in removed]
            self._evict(victims)
            self._capacity_bytes = target
            self._hot_capacity = int(target * self._hot_fraction)
            self._planner, self._reservation = planner, source
            self._loans[owner] = lend_bytes
            self._lend_count += 1
        try:
            yield
        finally:
            with self._generation_lock:
                transfer.close()
                self._capacity_bytes += self._loans.pop(owner)
                self._hot_capacity = int(self._capacity_bytes * self._hot_fraction)
                if not self._loans:
                    self._planner, self._reservation = None, ""

    def _blocked(self, candidate: float, victim: float) -> bool:
        if candidate > self._ratio * victim + self._margin:
            return False
        self._hysteresis_rejections += 1
        return True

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

    @property
    def frequency_capacity(self) -> int:
        return self._frequency_capacity

    @staticmethod
    def key(namespace: str, expert: int, device: Any) -> ExpertDeviceCacheKey:
        return str(namespace), int(expert), str(device)

    @_synchronized
    def get(self, key: ExpertDeviceCacheKey) -> ExpertDeviceCacheValue | None:
        value = self._lookup(key)
        if value is not None:
            self._consume(key)
        return value

    def _consume(self, key: ExpertDeviceCacheKey) -> None:
        self._deferred_discard.discard(key)
        self._speculative.discard(key)

    def _lookup(self, key: ExpertDeviceCacheKey) -> ExpertDeviceCacheValue | None:
        if not self.enabled:
            return None
        self._observe(key)
        if self._admission_policy == "mira_hot_stage" and self._tier.get(key) == "stage":
            self._promote_stage(key, self._entries[key][1])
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
        if key in self._deferred_discard:
            self._reap_readers()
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
        value = self._lookup(key)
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
            if key in self._deferred_discard:
                self._evict([key])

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
    def discard_temporal_prefetch(self, keys: set[ExpertDeviceCacheKey]) -> None:
        """Release obsolete transfers only after their pinned sources are safe."""
        if self._admission_policy != "oled_temporal":
            raise RuntimeError("Temporal discard requires oled_temporal admission.")
        self._reap_readers()
        for key in keys:
            if key not in self._speculative:
                continue
            if key in self._pending:
                self._pending[key][0].synchronize()
                del self._pending[key]
            if key in self._readers:
                self._speculative.discard(key)
                self._deferred_discard.add(key)
            else:
                self._evict([key])

    @_synchronized
    def set_temporal_demand(
        self, scores: dict[ExpertDeviceCacheKey, int], *, protected_projections: tuple[str, ...] = (),
        distances: dict[ExpertDeviceCacheKey, int] | None = None,
    ) -> None:
        """Replace predicted next-visit load; the caller owns route lineage."""
        if self._admission_policy != "oled_temporal":
            raise RuntimeError("Temporal demand requires oled_temporal admission.")
        if len(scores) > self._frequency_capacity or any(type(v) is not int or v < 0 for v in scores.values()):
            raise ValueError("Temporal demand must be non-negative and metadata-bounded.")
        if distances is not None and (distances.keys() != scores.keys() or any(
            type(d) is not int or d not in (1, 2) for d in distances.values()
        )):
            raise ValueError("Temporal distances must match demand and be either 1 or 2.")
        if self._speculative:
            self.discard_temporal_prefetch({
                key for key in self._speculative if key not in scores and key[0] not in protected_projections
            })
        self._distances = dict(distances or {})
        self._protected_projections = protected_projections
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

    def _promote_stage(self, key: ExpertDeviceCacheKey, size: int) -> None:
        victims = self._mira_victims(key, size, "hot")
        if victims is not None:
            self._evict(victims)
            self._tier[key] = "hot"

    def _mira_victims(self, key: ExpertDeviceCacheKey, size: int, tier: str) -> list[ExpertDeviceCacheKey] | None:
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
            return []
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
            score = self._mira_scores.get(victim, 0.0)
            if self._hysteresis:
                if self._blocked(-candidate[0], score):
                    break
            elif candidate >= (-score, victim):
                break
            selected.append(victim)
            needed -= self._entries[victim][1]
            if needed <= 0:
                break
        if needed > 0:
            self._admission_rejections += 1
            return None
        return selected

    def _reap_pending(self) -> None:
        for key, (event, _source) in tuple(self._pending.items()):
            if event.query():
                del self._pending[key]

    def _score_victims(self, key: ExpertDeviceCacheKey, size: int) -> list[ExpertDeviceCacheKey] | None:
        """Select all eligible victims without committing an eviction."""
        self._reap_pending()
        self._reap_readers()
        prior_size = self._entries[key][1] if key in self._entries else 0
        needed = self._resident_bytes - prior_size + size - self._capacity_bytes
        if needed <= 0:
            return []
        frequency = self._admission_policy == "routing_frequency"
        scores = self._frequencies if frequency else self._temporal_demand
        distance = self._distances.get(key, 3)
        candidate = scores.get(key, 0)
        if frequency:
            candidate = max(1, candidate)
        victims = sorted(
            (resident for resident in self._entries
             if resident != key and resident not in self._pending and resident not in self._readers
             and resident[0] not in self._protected_projections),
            key=(lambda resident: scores.get(resident, 0)) if frequency else self._temporal_priority,
        )
        selected: list[ExpertDeviceCacheKey] = []
        for victim in victims:
            score = scores.get(victim, 0)
            victim_distance = self._distances.get(victim, 3)
            if distance > victim_distance:
                break
            if self._hysteresis:
                if self._blocked(candidate, score):
                    break
            elif distance == victim_distance and score >= candidate:
                break
            selected.append(victim)
            needed -= self._entries[victim][1]
            if needed <= 0:
                break
        if needed > 0:
            self._admission_rejections += 1
            return None
        return selected

    @_synchronized
    def prefetch(
        self,
        key: ExpertDeviceCacheKey,
        source: Callable[[], ExpertDeviceCacheValue],
        *,
        device: Any,
        stream: Any,
        transfer: Callable[[], ExpertDeviceCacheValue | None] | None = None,
    ) -> bool:
        """Admit one pair before starting its direct or packed transfer."""
        if self._admission_policy not in {"oled_temporal", "mira_hot_stage"}:
            raise RuntimeError("Temporal prefetch requires oled_temporal admission.")
        if not self.enabled or self.contains(key):
            return False
        import torch

        target = torch.device(device)
        synchronous = transfer is not None and target.type == "cpu" and stream is None
        if torch.device(key[2]) != target or not synchronous and (
            target.type != "cuda" or stream is None or torch.device(stream.device) != target
        ):
            raise ValueError("Temporal prefetch requires a stream on the target CUDA device.")
        host = source()
        if len(host) != 2 or any(t.device.type != "cpu" or not (synchronous or t.is_pinned()) for t in host):
            raise ValueError("Temporal prefetch requires pinned CPU tensor pairs.")
        size = sum(_tensor_bytes(tensor) for tensor in host)
        if size > self._capacity_bytes:
            self._oversize_rejections += 1
            return False
        victims = (self._mira_victims(key, size, "stage") if self._admission_policy == "mira_hot_stage"
                   else self._score_victims(key, size))
        if victims is None:
            return False
        event = None
        if synchronous:
            value = transfer()
        else:
            with torch.cuda.stream(stream):
                value = transfer() if transfer is not None else tuple(
                    tensor.detach().to(device=target, non_blocking=True) for tensor in host
                )
                if value is not None:
                    event = torch.cuda.Event()
                    event.record(stream)
        if value is None:
            return False
        if transfer is not None and (len(value) != len(host) or any(
            t.device != target or t.shape != h.shape or t.dtype != h.dtype
            for t, h in zip(value, host)
        )):
            raise ValueError("Packed transfer does not match the admitted expert pair.")
        self._evict(victims)
        self._entries[key] = (value, size)
        if key in self._distances:
            self._speculative.add(key)
        if self._admission_policy == "mira_hot_stage":
            self._tier[key] = "stage"
        if event is not None:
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
        immutable_value = tuple(tensor.detach() for tensor in value)
        size = sum(_tensor_bytes(tensor) for tensor in immutable_value)
        if size > self._capacity_bytes:
            if key not in self._frequencies:
                self._observe(key)
            self._oversize_rejections += 1
            return False
        if self._admission_policy == "mira_hot_stage":
            self._reap_pending()
            if self._mira_sizes.get(key) != size:
                raise ValueError("HOT/STAGE entry does not match the measured physical layout.")
            if key in self._pending:
                return False
            if key in self._entries:
                if self._tier[key] == "stage":
                    self._promote_stage(key, size)
                return True
            victims = self._mira_victims(key, size, "hot")
            if victims is None:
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
            if key not in self._frequencies:
                self._observe(key)
            self._evict(victims)
            self._entries[key] = (immutable_value, size)
            self._tier[key] = "hot"
            if event is not None:
                self._pending[key] = (event, value)
                self._async_entries.add(key)
            self._resident_bytes += size
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
            return True
        if self._admission_policy == "oled_temporal" or (
            self._hysteresis and self._admission_policy == "routing_frequency"
        ):
            self._reap_pending()
            if key in self._pending:
                return False
            victims = self._score_victims(key, size)
            if victims is None:
                if key not in self._frequencies:
                    self._observe(key)
                return False
            immutable_value = _compact_rows(immutable_value)
            if key not in self._frequencies:
                self._observe(key)
            self._evict(victims)
            prior = self._entries.pop(key, None)
            if prior is not None:
                self._resident_bytes -= prior[1]
            self._async_entries.discard(key)
            self._consume(key)
            self._entries[key] = (immutable_value, size)
            self._resident_bytes += size
            self._peak_bytes = max(self._peak_bytes, self._resident_bytes)
            return True
        immutable_value = _compact_rows(immutable_value)
        if key not in self._frequencies:
            self._observe(key)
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
            self._protected_projections = ()
            self._temporal_demand.clear()
            self._distances.clear()
            self._deferred_discard.clear()
            self._speculative.clear()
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

    @_synchronized
    def snapshot(self) -> dict[str, object]:
        result = {
            "enabled": self.enabled,
            "admission_policy": self._admission_policy,
            "capacity_bytes": self._base_capacity,
            "effective_capacity_bytes": self._capacity_bytes,
            "lent_bytes": self._base_capacity - self._capacity_bytes,
            "active_lends": len(self._loans),
            "lend_count": self._lend_count,
            "hysteresis_ratio": self._ratio,
            "hysteresis_margin": self._margin,
            "hysteresis_rejections": self._hysteresis_rejections,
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
        self._value = value
        self._released = False

    @property
    def value(self) -> ExpertDeviceCacheValue:
        """Only reading the leased operands converts a speculative pin to demand."""
        with self._cache._generation_lock:
            if not self._released:
                self._cache._consume(self.key)
            return self._value

    def release(self, fence: Any | None = None) -> None:
        with self._cache._generation_lock:
            if self._released:
                raise RuntimeError("Expert cache lease has already been released.")
            if fence is None:
                if any(getattr(tensor.device, "type", None) == "cuda" for tensor in self._value):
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
