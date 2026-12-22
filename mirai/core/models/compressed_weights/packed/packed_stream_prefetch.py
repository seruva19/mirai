"""Bounded asynchronous request ring for packed expert streaming."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any, Hashable

from .packed_stream_cache import snapshot_delta
from .packed_trace import backward_trace, save_packed_trace, trace_prefetch


@dataclass
class _PrefetchEntry:
    loader: Callable[[], Any]
    discard: Callable[[Any], None] | None = None
    future: Future[Any] | None = None
    distance: int = 0


@dataclass
class _SpeculativeClaim:
    """Bind a prediction to the exact entry accepted under the ring lock."""

    entry: _PrefetchEntry | None = None


class PackedStreamPrefetchRing:
    """Keep a bounded number of packed requests in flight until consumption."""

    def __init__(self, depth: int, *, inline: bool = False, backward_cache=None) -> None:
        from mirai.core.training.residency.worker_affinity import worker_affinity

        resolved = int(depth)
        if resolved <= 0 or resolved > 16:
            raise ValueError("Packed stream prefetch depth must be between 1 and 16.")
        self._depth = resolved
        self._backward_cache = backward_cache
        self._queue_limit = resolved * 4
        self._inline = bool(inline)
        self._executor = (
            None
            if self._inline
            else ThreadPoolExecutor(
                max_workers=resolved,
                thread_name_prefix="mirai-packed-prefetch",
                initializer=worker_affinity("STAGING"),
            )
        )
        self._lock = threading.Lock()
        self._drained = threading.Condition(self._lock)
        self._callback = threading.local()
        self._generation = 0
        self._retirement_error = None
        self._entries: dict[Hashable, _PrefetchEntry] = {}
        self._pending: deque[Hashable] = deque()
        self._lookahead: deque[Hashable] = deque()
        self._far: deque[Hashable] = deque()
        self._queues = (self._pending, self._lookahead, self._far)
        self._far_submitted = self._far_cancelled = 0
        self._promoted = self._reserved_rejections = self._cancelled_pending = 0
        self._active = 0
        self._claimed = 0
        self._closed = False
        self._submitted = 0
        self._deduplicated = 0
        self._consumed = 0
        self._misses = 0
        self._rejected = 0
        self._evicted = 0
        self._peak_entries = 0
        self._wait_seconds = 0.0
        self._layer_reads = self._layer_reuses = self._layer_gathers = 0

    def record_layer_read(self, *, reuse: bool, gather: bool) -> None:
        with self._lock:
            self._layer_reads += 1
            self._layer_reuses += int(reuse)
            self._layer_gathers += int(gather)

    def submit(
        self, identity: Hashable, loader: Callable[[], Any], *, discard: Callable[[Any], None] | None = None,
        lookahead: bool = False, lookahead_distance: int | None = None,
        claim: _SpeculativeClaim | None = None,
    ) -> bool:
        distance = int(bool(lookahead)) if lookahead_distance is None else lookahead_distance
        if type(distance) is not int or distance not in (0, 1, 2) or (lookahead and not distance):
            raise ValueError("Packed lookahead distance must be 0 (demand), 1 or 2.")
        with self._lock:
            if self._closed:
                raise RuntimeError("Packed stream prefetch ring is closed.")
            if identity in self._entries:
                self._deduplicated += 1
                entry = self._entries[identity]
                if claim is not None:
                    claim.entry = entry
                if distance >= entry.distance:
                    return True
                if entry.future is None or entry.distance == 2 or lookahead_distance is not None:
                    self._promoted += 1
                if entry.future is not None:
                    entry.distance = distance
                    return True
                self._queues[entry.distance].remove(identity)
                entry.distance = distance
                self._queues[distance].append(identity)
                inline = self._fill_slots_locked()
            elif distance and (self._depth <= distance
                               or len(self._entries) + self._claimed >= self._queue_limit - distance):
                self._reserved_rejections += 1
                self._rejected += 1
                return False
            elif len(self._entries) + self._claimed >= self._queue_limit:
                self._rejected += 1
                return False
            else:
                entry = _PrefetchEntry(loader=loader, discard=discard, distance=distance)
                self._entries[identity] = entry
                if claim is not None:
                    claim.entry = entry
                self._queues[distance].append(identity)
                self._far_submitted += int(distance == 2)
                self._submitted += 1
                self._peak_entries = max(self._peak_entries, len(self._entries) + self._claimed)
                inline = self._fill_slots_locked()
        self._run_inline(inline)
        return True

    def invalidate(self) -> None:
        """Revoke cached transfers without waiting for a worker or reusing its slot."""
        with self._lock:
            self._generation += 1
            active = [(e.future, e.discard) for e in self._entries.values() if e.future is not None]
            self._cancelled_pending += len(self._entries) - len(active)
            self._evicted += len(active)
            self._entries.clear()
            self._pending.clear()
            self._lookahead.clear()
            self._far.clear()
            self._claimed += len(active)
        for future, discard in active:
            future.add_done_callback(lambda done, release=discard: self._retire(done, release))
            future.cancel()

    def _retire(self, future, discard):
        error = None
        try:
            if discard is not None and not future.cancelled() and future.exception() is None:
                self._run_discard(discard, future.result())
        except Exception as exc:
            error = exc
        finally:
            with self._drained:
                if error is not None and self._retirement_error is None:
                    self._retirement_error = error
                self._claimed -= 1
                self._active -= 1
                self._drained.notify_all()
                inline = self._fill_slots_locked() if not self._closed else ()
            self._run_inline(inline)

    def discard_many(self, identities: Sequence[Hashable]) -> None:
        """Detach a whole layer before any release can start more of its work."""
        self._discard(identities)

    def cancel_lookahead(self, *, minimum_distance: int = 2) -> None:
        """Drop stale speculation atomically with respect to promotion."""
        if type(minimum_distance) is not int or minimum_distance not in (1, 2):
            raise ValueError("Minimum lookahead distance must be 1 or 2.")
        self._discard(None, minimum_distance)

    def _discard(self, identities: Sequence[Hashable] | None, minimum_distance: int = 0) -> None:
        self._reject_callback_wait("discard entries in")
        active = []
        with self._lock:
            if identities is None:
                identities = [key for key, entry in self._entries.items() if entry.distance >= minimum_distance]
            for identity in identities:
                entry = self._entries.pop(identity, None)
                if entry is None:
                    continue
                self._far_cancelled += int(entry.distance == 2)
                if entry.future is None:
                    self._queues[entry.distance].remove(identity)
                    self._cancelled_pending += 1
                else:
                    active.append(entry)
                    self._claimed += 1
                    self._evicted += 1
        if not active:
            return
        try:
            with ExitStack() as cleanup:
                for entry in active:
                    cleanup.callback(self._discard_active, entry)
        finally:
            with self._drained:
                self._active -= len(active)
                self._claimed -= len(active)
                self._drained.notify_all()
                inline = self._fill_slots_locked() if not self._closed else ()
            self._run_inline(inline)

    def _reject_callback_wait(self, action: str) -> None:
        kind = getattr(self._callback, "kind", None)
        if kind is not None:
            raise RuntimeError(f"Cannot {action} a packed prefetch ring from its own {kind} callback.")

    def _run_callback(self, kind: str, callback: Callable[..., Any], *args: Any) -> Any:
        previous = getattr(self._callback, "kind", None)
        self._callback.kind = kind
        try:
            return callback(*args)
        finally:
            self._callback.kind = previous

    def _run_discard(self, discard: Callable[[Any], None], value: Any) -> None:
        self._run_callback("discard", discard, value)

    def _discard_active(self, entry: _PrefetchEntry) -> None:
        value = entry.future.result()
        if entry.discard is not None:
            self._run_discard(entry.discard, value)

    def take(self, identity: Hashable, *, claim: _SpeculativeClaim | None = None) -> tuple[bool, Any | None]:
        retired = None
        with self._lock:
            generation = self._generation
            entry = self._entries.get(identity)
            if claim is not None and (entry is None or entry is not claim.entry or not entry.distance):
                return False, None
            if entry is not None:
                if entry.future is not None and not entry.future.done():
                    self._reject_callback_wait("wait for a request in")
                del self._entries[identity]
            if entry is None or entry.future is None:
                self._misses += 1
                if entry is not None:
                    self._queues[entry.distance].remove(identity)
                    if entry.distance:
                        return False, None
                elif len(self._entries) + self._claimed < self._queue_limit:
                    return False, None
                # Demand overtook the queue. An unused completed request must
                # not hold a depth slot indefinitely. Claimed entries are absent.
                completed = (
                    (key, candidate) for key, candidate in self._entries.items()
                    if candidate.future is not None and candidate.future.done()
                )
                victim = max(completed, key=lambda item: item[1].distance, default=None)
                if victim is None:
                    return False, None
                retired = self._entries.pop(victim[0])
                self._evicted += 1
                future = retired.future
            else:
                future = entry.future
            self._claimed += 1
        started = time.perf_counter()
        try:
            if retired is not None:
                if retired.discard is not None and not future.cancelled() and future.exception() is None:
                    self._run_discard(retired.discard, future.result())
                return False, None
            cache = self._backward_cache
            try:
                marker = cache.begin_gpu_demand(identity) if cache is not None else None
            except BaseException:
                # The ring already transferred ownership to this consumer.
                self._discard_active(entry)
                raise
            value = future.result()
            if generation != self._generation:
                if entry.discard is not None:
                    self._run_discard(entry.discard, value)
                if claim is not None:
                    return False, None
                raise RuntimeError("Packed prefetch invalidated during demand.")
            if marker is not None and isinstance(value, (PackedCudaTransfer, PackedCudaSlotTransfer)):
                try:
                    cache.finish_gpu_demand(marker, value)
                except BaseException:
                    if entry.discard is not None:
                        self._run_discard(entry.discard, value)
                    raise
        finally:
            elapsed = time.perf_counter() - started
            with self._drained:
                self._active -= 1
                self._claimed -= 1
                self._drained.notify_all()
                self._consumed += int(retired is None)
                self._wait_seconds += float(elapsed)
                inline = self._fill_slots_locked() if not self._closed else ()
            self._run_inline(inline)
        return True, value

    def reset_telemetry(self) -> None:
        with self._lock:
            self._telemetry_start = self._snapshot_locked()

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return snapshot_delta(getattr(self, "_telemetry_start", {}), self._snapshot_locked())

    def _snapshot_locked(self) -> dict[str, int | float]:
        return {
            "prefetch_depth": self._depth,
            "prefetch_inline": int(self._inline),
            "prefetch_submitted": self._submitted,
            "prefetch_deduplicated": self._deduplicated,
            "prefetch_consumed": self._consumed,
            "prefetch_misses": self._misses,
            "prefetch_rejected": self._rejected,
            "prefetch_evicted": self._evicted,
            "prefetch_active": self._active,
            "prefetch_queued": len(self._entries) + self._claimed,
            "prefetch_peak_queued": self._peak_entries,
            "prefetch_wait_seconds": self._wait_seconds,
            **({
                "prefetch_far_submitted": self._far_submitted,
                "prefetch_far_cancelled": self._far_cancelled,
                "prefetch_far_outstanding": sum(entry.distance == 2 for entry in self._entries.values()),
            } if self._far_submitted else {}),
            **({
                "prefetch_promoted": self._promoted,
                "prefetch_reserved_rejections": self._reserved_rejections,
                "prefetch_cancelled_pending": self._cancelled_pending,
            } if self._promoted or self._reserved_rejections or self._cancelled_pending else {}),
            **({
                "prefetch_layer_reads": self._layer_reads,
                "prefetch_layer_reuses": self._layer_reuses,
                "prefetch_layer_gathers": self._layer_gathers,
            } if self._layer_reads else {}),
        }

    def close(self) -> None:
        self._reject_callback_wait("close")
        with self._drained:
            if self._closed:
                self._drained.wait_for(lambda: not self._claimed)
                return
            self._closed = True
            entries = tuple(
                (future, entry.discard) for entry in self._entries.values() if (future := entry.future) is not None
            )
            self._entries.clear()
            self._active -= len(entries)
            self._pending.clear()
            self._lookahead.clear()
            self._far.clear()
        for future, _ in entries:
            future.cancel()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
        with self._drained:
            # Detached cancellations, invalidations and consumers still own their slots.
            self._drained.wait_for(lambda: not self._claimed)
        with ExitStack() as cleanup:
            for future, discard in entries:
                if not future.cancelled() and future.exception() is None and discard is not None:
                    cleanup.callback(self._run_discard, discard, future.result())
            if self._retirement_error is not None:
                raise RuntimeError("Failed to release invalidated packed prefetch.") from self._retirement_error

    def _fill_slots_locked(self) -> list[_PrefetchEntry]:
        inline = []
        while self._active < self._depth:
            if self._pending:
                identity = self._pending.popleft()
            elif self._lookahead and self._active < self._depth - 1:
                identity = self._lookahead.popleft()
            elif self._far and self._active < self._depth - 2:
                identity = self._far.popleft()
            else:
                break
            entry = self._entries.get(identity)
            if entry is None:
                continue
            if self._executor is None:
                entry.future = Future()
                inline.append(entry)
            else:
                entry.future = self._executor.submit(self._run_callback, "loader", entry.loader)
            self._active += 1
        return inline

    def _run_inline(self, entries: Sequence[_PrefetchEntry]) -> None:
        for entry in entries:
            future = entry.future
            if future is not None and future.set_running_or_notify_cancel():
                try:
                    future.set_result(self._run_callback("loader", entry.loader))
                except BaseException as exc:
                    future.set_exception(exc)


@dataclass(frozen=True)
class PackedCudaTransfer:
    tensor: Any
    ready: Any


@dataclass(frozen=True)
class PackedCudaSlotTransfer:
    tensor: Any
    ready: Any
    producer: Any
    release: Callable[[], None]
    slot_lease: Any = None

    @contextmanager
    def borrow(self):
        import torch

        if self.slot_lease is not None:
            try:
                consumer = torch.cuda.current_stream(self.tensor.device)
                consumer.wait_event(self.ready)
                self.slot_lease.finish_on(consumer)
                yield self.tensor
            finally:
                self.release()
            return
        consumer = torch.cuda.current_stream(self.tensor.device)
        try:
            consumer.wait_event(self.ready)
            yield self.tensor
        finally:
            try:
                consumed = torch.cuda.Event()
                consumed.record(consumer)
                self.producer.wait_event(consumed)
            except Exception:
                consumer.synchronize()
                self.release()
                raise
            self.release()


class _LayerField:
    """One immutable union request, borrowed only on the first consumer stream."""

    def __init__(self, ring, identity, leases):
        self.ring = ring
        self.generation = ring._generation
        self.identity = identity
        self.leases = leases
        self.positions = {idx: pos for pos, idx in enumerate(identity[1])}
        self.tensor = None
        self.stream = None
        self.attempted = False

    def _materialize(self):
        import torch

        if self.generation != self.ring._generation:
            return None, False
        reuse = self.attempted
        if not self.attempted:
            self.attempted = True
            found, value = self.ring.take(self.identity)
            if not found or value is None:
                return None, reuse
            if isinstance(value, PackedCudaSlotTransfer):
                self.tensor = self.leases.enter_context(value.borrow())
            elif isinstance(value, PackedCudaTransfer):
                self.tensor = value.tensor
                current = torch.cuda.current_stream(self.tensor.device)
                current.wait_event(value.ready)
                self.tensor.record_stream(current)
            else:
                self.tensor = value
            if self.tensor.is_cuda:
                self.stream = torch.cuda.current_stream(self.tensor.device)
        if self.tensor is None or (
            self.stream is not None and torch.cuda.current_stream(self.tensor.device) != self.stream
        ):
            return None, reuse
        return self.tensor, reuse

    def select(self, requested):
        import torch

        if self.generation != self.ring._generation or not requested or not all(i in self.positions for i in requested):
            return None
        tensor, reuse = self._materialize()
        if tensor is None:
            return None
        if requested == self.identity[1]:
            self.ring.record_layer_read(reuse=reuse, gather=False)
            return tensor, True
        offsets = [self.positions[i] for i in requested]
        start = offsets[0]
        if all(offset == start + i for i, offset in enumerate(offsets)):
            self.ring.record_layer_read(reuse=reuse, gather=False)
            return tensor.narrow(0, start, len(offsets)), True
        index = torch.tensor(offsets, dtype=torch.long, device="cpu", pin_memory=tensor.is_cuda)
        gathered = tensor.index_select(0, index.to(tensor.device, non_blocking=True))
        self.ring.record_layer_read(reuse=reuse, gather=True)
        return gathered, False


def _select_from_layer_fields(chunk_fields, requested):
    import torch

    if not chunk_fields or not requested:
        return None
    for field in chunk_fields:
        selected = field.select(requested)
        if selected is not None:
            return selected
    if len(chunk_fields) == 1:
        return None
    owners = []
    for idx in requested:
        owner = next(
            (
                field
                for field in chunk_fields
                if field.generation == field.ring._generation and idx in field.positions
            ),
            None,
        )
        if owner is None:
            return None
        owners.append((owner, idx))
    materialized = {}
    any_reuse = False
    for owner, _ in owners:
        key = id(owner)
        if key not in materialized:
            tensor, reuse = owner._materialize()
            if tensor is None:
                return None
            materialized[key] = tensor
            any_reuse = any_reuse or reuse
    parts = []
    run_owner = None
    run_offsets = []

    def _flush() -> None:
        if run_owner is None or not run_offsets:
            return
        tensor = materialized[id(run_owner)]
        start = run_offsets[0]
        if all(offset == start + i for i, offset in enumerate(run_offsets)):
            parts.append(tensor.narrow(0, start, len(run_offsets)))
        else:
            index = torch.tensor(run_offsets, dtype=torch.long, device="cpu", pin_memory=tensor.is_cuda)
            parts.append(tensor.index_select(0, index.to(tensor.device, non_blocking=True)))

    for owner, idx in owners:
        offset = owner.positions[idx]
        if owner is not run_owner:
            _flush()
            run_owner = owner
            run_offsets = [offset]
        else:
            run_offsets.append(offset)
    _flush()
    if not parts:
        return None
    combined = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
    chunk_fields[0].ring.record_layer_read(reuse=any_reuse, gather=True)
    return combined, False


class _ReuseBinding:
    """A revocable capability for one layer's cache on an autograd worker."""

    def __init__(self, variable, value, parent=None):
        self.variable = variable
        self.value = value
        self.parent = parent
        self.lock = threading.RLock()


_reuse_binding: ContextVar[_ReuseBinding | None] = ContextVar("packed_reuse_binding", default=None)


@contextmanager
def bind_packed_reuse(variable, value):
    binding = _ReuseBinding(variable, value, parent=_reuse_binding.get())
    token = variable.set(value)
    current = _reuse_binding.set(binding)
    try:
        yield
    finally:
        _reuse_binding.reset(current)
        variable.reset(token)
        # A retained graph must never resurrect rows or released CUDA leases.
        with binding.lock:
            binding.value = None


def save_packed_reuse(ctx):
    save_packed_trace(ctx)
    binding = _reuse_binding.get()
    if binding is not None:
        ctx.packed_reuse = binding


def with_packed_reuse(backward):
    """Restore only the originating layer cache and active packed traces."""
    @wraps(backward)
    def run(ctx, *args):
        trace = getattr(ctx, "packed_trace", None)
        if trace is None:
            return invoke(ctx, *args)
        with backward_trace(*trace):
            return invoke(ctx, *args)

    def invoke(ctx, *args):
        binding = getattr(ctx, "packed_reuse", None)
        if binding is None or _reuse_binding.get() is not None:
            return backward(ctx, *args)
        chain = []
        cursor = binding
        while cursor is not None:
            chain.append(cursor)
            cursor = cursor.parent
        chain.reverse()
        acquired = []
        tokens = []
        top_binding = None
        try:
            for node in chain:
                if not node.lock.acquire(blocking=False):
                    continue
                acquired.append(node)
                if node.value is None:
                    continue
                tokens.append((node.variable, node.variable.set(node.value)))
                top_binding = node
            if top_binding is None:
                return backward(ctx, *args)
            current = _reuse_binding.set(top_binding)
            try:
                return backward(ctx, *args)
            finally:
                _reuse_binding.reset(current)
        finally:
            for variable, token in reversed(tokens):
                variable.reset(token)
            for node in reversed(acquired):
                node.lock.release()

    return run


_layer_fields: ContextVar[dict | None] = ContextVar("packed_layer_fields", default=None)


@contextmanager
def reuse_layer_prefetches(requests):
    """Keep accepted union transfers alive until all microbatches leave the layer."""
    with ExitStack() as leases:
        fields = {}
        for ring, identity in requests:
            key, _, device, dtype = identity
            fields.setdefault((ring, key, device, dtype), []).append(_LayerField(ring, identity, leases))
        try:
            with bind_packed_reuse(_layer_fields, fields):
                yield
        finally:
            fields.clear()


class PackedStreamPrefetchHost:
    """Request-consumption contract mixed into the packed stream mapping."""

    _prefetch: PackedStreamPrefetchRing | None
    _scale_cache = None

    def cancel_lookahead(self, *, minimum_distance: int = 2) -> None:
        if self._prefetch is not None:
            self._prefetch.cancel_lookahead(minimum_distance=minimum_distance)

    def temporal_pair(
        self, names: Mapping[str, str], projection: str, expert: int, *, device: Any, distance: int,
    ) -> tuple[Any, Any] | None:
        """Hand both row transfers to the device cache on its producer stream."""
        rows = []
        for suffix in ("int8", "scale"):
            name = names[f"{projection}_{suffix}"]
            claim = _SpeculativeClaim() if distance else None
            accepted = self.prefetch_slices_to_device(
                name, (expert,), device=device, lookahead_distance=distance, claim=claim,
            )
            if distance and not accepted:
                return None
            batch = self.get_slices_to_device(name, (expert,), device=device, claim=claim)
            if batch is None:
                return None
            rows.append(batch[0])
        return rows[0], rows[1]

    def _prefetch_loader(self, key, requested, target, loader):
        if self._scale_cache is not None:
            loader = self._scale_cache.speculative_loader(loader)
        return trace_prefetch(self, key, requested, target, loader)

    def _union_covers(self, key, indices, device):
        fields = _layer_fields.get()
        if not fields:
            return False
        import torch

        chunk_fields = fields.get((self._prefetch, key, str(device), str(None)))
        if not chunk_fields:
            return False
        valid = [
            field
            for field in chunk_fields
            if field.generation == field.ring._generation
            and (not field.attempted or field.tensor is not None)
            and (field.stream is None or torch.cuda.current_stream(field.tensor.device) == field.stream)
        ]
        if not valid:
            return False
        return all(any(i in field.positions for field in valid) for i in indices)

    def get_slices_to_device(
        self,
        key: str,
        indices: Sequence[int],
        *,
        device: Any,
        dtype: Any | None = None,
        claim: _SpeculativeClaim | None = None,
    ) -> Any:
        with self._borrow_slices_to_device(key, indices, device=device, dtype=dtype, claim=claim) as (tensor, borrowed):
            return tensor.clone() if borrowed else tensor

    @contextmanager
    def _borrow_slices_to_device(self, key, indices, *, device, dtype=None, on_miss=None, claim=None):
        import torch

        requested = self._normalize_indices(str(key), indices)
        found, value = False, None
        if self._prefetch is not None:
            identity = packed_prefetch_identity(
                str(key), requested, device=torch.device(device), dtype=dtype
            )
            fields = _layer_fields.get() if claim is None else None
            if fields:
                chunk_fields = fields.get((self._prefetch, identity[0], identity[2], identity[3]))
                if chunk_fields:
                    selected = _select_from_layer_fields(chunk_fields, requested)
                    if selected is not None:
                        if self._scale_cache is not None:
                            self._scale_cache.consume_prefetch(str(key), requested)
                        yield selected
                        return
            found, value = self._prefetch.take(identity, claim=claim)
            if found and value is not None and self._scale_cache is not None:
                self._scale_cache.consume_prefetch(str(key), requested)
        if not found or value is None:
            if claim is not None:
                yield None, False
                return
            if on_miss is not None:
                yield on_miss(str(key), requested), True
                return
            value = self._get_slices_to_device_now(
                str(key), requested, device=device, dtype=dtype, _normalized=True
            )
        if isinstance(value, PackedCudaTransfer):
            current = torch.cuda.current_stream(value.tensor.device)
            current.wait_event(value.ready)
            value.tensor.record_stream(current)
            yield value.tensor, False
        elif isinstance(value, PackedCudaSlotTransfer):
            with value.borrow() as tensor:
                yield tensor, True
        else:
            yield value, False

    def prefetch_slices_to_device(
        self,
        key: str,
        indices: Sequence[int],
        *,
        device: Any,
        dtype: Any | None = None,
        lookahead: bool = False,
        lookahead_distance: int | None = None,
        claim: _SpeculativeClaim | None = None,
    ) -> bool:
        if self._prefetch is None:
            return False
        import torch

        requested = self._normalize_indices(str(key), indices)
        if not requested:
            raise ValueError("Packed stream prefetch requires at least one expert.")
        target = torch.device(device)
        identity = packed_prefetch_identity(
            str(key), requested, device=target, dtype=dtype
        )
        return self._prefetch.submit(
            identity,
            self._prefetch_loader(
                str(key), requested, target,
                lambda: self._get_slices_to_device_now(str(key), requested, device=target, dtype=dtype),
            ),
            lookahead=lookahead, lookahead_distance=lookahead_distance, claim=claim,
        )

    def prefetch_expert_tensors(
        self,
        tensor_names: Mapping[str, str],
        *,
        quant_format: str,
        keys: Sequence[str],
        expert_indices: Sequence[int],
        device: Any,
    ) -> int:
        if self._prefetch is None:
            return 0
        return prefetch_expert_tensors(
            self,
            tensor_names,
            quant_format=quant_format,
            keys=keys,
            expert_indices=expert_indices,
            device=device,
        )


def packed_prefetch_identity(
    key: str,
    indices: Sequence[int],
    *,
    device: Any,
    dtype: Any | None,
) -> tuple[str, tuple[int, ...], str, str]:
    return (
        str(key),
        tuple(int(index) for index in indices),
        str(device),
        str(dtype),
    )


def prefetch_expert_tensors(
    source: Any | None,
    tensor_names: Mapping[str, str],
    *,
    quant_format: str,
    keys: Sequence[str],
    expert_indices: Sequence[int],
    device: Any,
) -> int:
    """Submit fields whose exact expert set is already known by dispatch."""

    submit = getattr(source, "prefetch_slices_to_device", None)
    if not callable(submit):
        return 0
    fmt = str(quant_format).strip().lower()
    if fmt == "nf4":
        fields: tuple[tuple[str, Any | None], ...] = (
            ("nf4", None),
            ("nf4_absmax", None),
            ("nf4_nabsmax", None),
            ("nf4_offset", None),
        )
    elif fmt in {"fp8", "fp8_blockwise", "fp8_e4m3", "mxfp8_e4m3"}:
        fields = (
            ("fp8", None),
            ("fp8_scale", None),
            ("codes", None),
            ("scales", None),
            ("global_scales", None),
        )
    elif fmt in {"nvfp4", "mxfp4", "mxfp8", "int4"}:
        fields = (
            ("mx", None),
            ("mx_scale", None),
            ("mx_global", None),
            ("codes", None),
            ("scales", None),
            ("global_scales", None),
        )
    elif fmt.startswith("gguf"):
        fields = (("gguf", None), ("codes", None), ("scales", None))
    elif fmt == "w4a8":
        fields = (("w4a8_packed", None), ("w4a8_scale", None), ("codes", None), ("scales", None))
    else:
        try:
            import torch
        except ModuleNotFoundError:  # pragma: no cover
            return 0
        fields = (("int8", None), ("scale", torch.float32))
    submitted = 0
    for key in keys:
        for suffix, dtype in fields:
            tensor_name = tensor_names.get(f"{key}_{suffix}")
            if tensor_name is None:
                continue
            submitted += int(
                bool(
                    submit(
                        tensor_name,
                        expert_indices,
                        device=device,
                        dtype=dtype,
                    )
                )
            )
    return submitted
