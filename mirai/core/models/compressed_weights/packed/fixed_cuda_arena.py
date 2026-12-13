"""Fixed-size CUDA staging slots backed by a single raw allocation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Condition
from typing import Any


class ArenaGenerationMismatchError(RuntimeError):
    """A lease no longer owns its arena slot."""


@dataclass
class ArenaSlotLease:
    arena: FixedCudaArena
    slot_index: int
    generation: int
    storage: Any
    released: bool = False
    completion_stream: Any = None

    def finish_on(self, consumer) -> None:
        """Transfer the release fence after the consumer has waited on the producer."""
        self.assert_valid("stream handoff")
        if self.completion_stream is not None:
            raise RuntimeError("CUDA arena slot already has a consumer.")
        self.completion_stream = consumer

    def is_valid(self) -> bool:
        return not self.released and self.arena.verify_generation(self.slot_index, self.generation)

    def assert_valid(self, context: str = "") -> None:
        if not self.is_valid():
            raise ArenaGenerationMismatchError(
                f"CUDA arena lease for slot {self.slot_index}, generation {self.generation}, "
                f"is no longer valid ({context})."
            )

    def view_bytes(self, nbytes: int) -> Any:
        self.assert_valid("view_bytes")
        return self.storage[:nbytes]


class FixedCudaArena:
    """Own aligned byte slots outside the PyTorch caching allocator.

    The caller orders all uses of a slot and drains its streams before
    dropping the arena. Slot views must stay inside that ownership boundary.
    """

    def __init__(self, *, device: Any, slots: int, slot_bytes: int, alignment: int) -> None:
        if min(slots, slot_bytes, alignment) <= 0 or slot_bytes % alignment:
            raise ValueError("CUDA arena requires a positive number of aligned slots.")
        import torch

        try:
            import cupy
        except (ImportError, OSError) as exc:
            raise RuntimeError("The raw packed CUDA arena requires CuPy for the active CUDA major.") from exc
        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("The raw packed arena requires a CUDA device.")
        stream = torch.cuda.current_stream(target)
        total_bytes = slots * slot_bytes
        with cupy.cuda.Device(stream.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            memory = cupy.cuda.Memory(total_bytes + alignment - 1)
            padding = -int(memory.ptr) % alignment
            pointer = cupy.cuda.MemoryPointer(memory, padding)
            array = cupy.ndarray((total_bytes,), dtype=cupy.uint8, memptr=pointer)
            self._storage = torch.from_dlpack(array)
        self._slots = slots
        self._slot_bytes = slot_bytes
        self._available = list(range(slots))
        self._release_events: dict[int, Any] = {}
        self._leases = Condition()
        self._failed = False
        self._generations = [0] * slots
        self._active_generations: dict[int, int] = {}
        self._total_leases_issued = 0

    def slot(self, index: int):
        if not 0 <= index < self._slots:
            raise IndexError(index)
        start = index * self._slot_bytes
        return self._storage[start:start + self._slot_bytes]

    def slot_generation(self, index: int) -> int:
        if not 0 <= index < self._slots:
            raise IndexError(index)
        with self._leases:
            return self._generations[index]

    @property
    def active_leases(self) -> int:
        with self._leases:
            return len(self._active_generations)

    def verify_generation(self, index: int, generation: int) -> bool:
        with self._leases:
            return self._active_generations.get(index) == generation

    def assert_generation(self, index: int, generation: int, *, context: str = "") -> None:
        if not self.verify_generation(index, generation):
            raise ArenaGenerationMismatchError(
                f"CUDA arena slot {index} has no active lease for generation {generation} ({context})."
            )

    def snapshot(self) -> dict[str, int]:
        with self._leases:
            return {
                "total_slots": self._slots,
                "available_slots": len(self._available),
                "active_leases": len(self._active_generations),
                "total_leases_issued": self._total_leases_issued,
            }

    @contextmanager
    def lease(self, stream, *, wait: bool = True):
        with self.lease_checked(stream, wait=wait) as lease:
            yield None if lease is None else lease.storage

    @contextmanager
    def lease_checked(self, stream, *, wait: bool = True, prefer_ready: bool = False):
        """Borrow a slot for reads and writes enqueued on the given stream."""
        import torch

        with self._leases:
            if wait:
                self._leases.wait_for(lambda: self._failed or bool(self._available))
            if self._failed:
                raise RuntimeError("CUDA arena slot completion could not be verified.")
            position = 0
            if prefer_ready and len(self._available) > 1:
                # Only stall a producer on a busy consumer when every slot is busy.
                for pos, candidate in enumerate(self._available):
                    event = self._release_events.get(candidate)
                    if event is None or event.query():
                        position = pos
                        break
            index = self._available.pop(position) if self._available else None
            previous = self._release_events.get(index)
            if index is not None:
                self._generations[index] += 1
                generation = self._generations[index]
                self._active_generations[index] = generation
                self._total_leases_issued += 1
        if index is None:
            yield None
            return
        if previous is not None:
            try:
                stream.wait_event(previous)
            except BaseException:
                # No use was submitted. Retain the original fence for the next borrower.
                with self._leases:
                    self._active_generations.pop(index)
                self._return_slot(index, previous)
                raise
        lease = None
        try:
            lease = ArenaSlotLease(self, index, generation, self.slot(index))
            yield lease
        finally:
            with self._leases:
                if lease is not None:
                    lease.released = True
                    if lease.completion_stream is not None:
                        stream = lease.completion_stream
                self._active_generations.pop(index)
            try:
                released = torch.cuda.Event()
                released.record(stream)
            except Exception:
                try:
                    stream.synchronize()
                except Exception:
                    with self._leases:
                        self._failed = True
                        self._leases.notify_all()
                    raise
                self._return_slot(index, None)
                raise
            self._return_slot(index, released)

    def _return_slot(self, index: int, event: Any) -> None:
        with self._leases:
            self._release_events[index] = event
            self._available.append(index)
            self._leases.notify()

    def synchronize(self) -> None:
        """Drain returned leases after the owner has stopped new submissions."""
        with self._leases:
            if self._failed or len(self._available) != self._slots:
                raise RuntimeError("CUDA arena has outstanding slot usage.")
            for event in self._release_events.values():
                if event is not None:
                    event.synchronize()


class ScopedWeightBorrowScope:
    def __init__(self) -> None:
        self._active: dict[int, ArenaSlotLease] = {}
        self.total_borrows = 0
        self.generation_checks = 0
        self.peak_active_leases = 0

    def enter_lease(self, lease: ArenaSlotLease) -> None:
        self._active[id(lease)] = lease
        self.total_borrows += 1
        self.peak_active_leases = max(self.peak_active_leases, len(self._active))

    def exit_lease(self, lease: ArenaSlotLease) -> None:
        del self._active[id(lease)]

    def record_generation_check(self) -> None:
        self.generation_checks += 1

    def assert_no_leaks(self, context: str = "") -> None:
        for lease in self._active.values():
            lease.assert_valid(context)
            raise RuntimeError(f"CUDA arena slot {lease.slot_index} leaked a scoped weight lease ({context}).")

    def snapshot(self) -> dict[str, int]:
        return {
            "active_leases": len(self._active),
            "total_borrows": self.total_borrows,
            "generation_checks": self.generation_checks,
            "peak_active_leases": self.peak_active_leases,
        }


_scoped_weight_scope: ContextVar[ScopedWeightBorrowScope | None] = ContextVar(
    "scoped_weight_borrow_scope", default=None
)


@contextmanager
def scoped_weight_borrow_scope(*, enabled: bool = True):
    scope = ScopedWeightBorrowScope() if enabled else None
    token = _scoped_weight_scope.set(scope)
    try:
        yield scope
    finally:
        _scoped_weight_scope.reset(token)


def current_scoped_weight_borrow_scope() -> ScopedWeightBorrowScope | None:
    return _scoped_weight_scope.get()


def is_scoped_weight_borrow_active() -> bool:
    return current_scoped_weight_borrow_scope() is not None


@dataclass
class _ScopedSavedTensor:
    tensor: Any
    version: int
    lease: ArenaSlotLease | None


_guarded_ranges: ContextVar[tuple[tuple[ArenaSlotLease, Any, int, int], ...]] = ContextVar(
    "guarded_saved_tensor_ranges", default=()
)


@contextmanager
def guard_scoped_saved_tensors(lease: ArenaSlotLease, tensor: Any):
    import torch

    if not isinstance(tensor, torch.Tensor) or not torch.is_grad_enabled():
        yield
        return

    base_ptr = lease.storage.data_ptr()
    end_ptr = base_ptr + lease.storage.numel() * lease.storage.element_size()
    ranges = (*_guarded_ranges.get(), (lease, tensor.device, base_ptr, end_ptr))

    def pack_hook(saved):
        matching_lease = None
        if saved.layout == torch.strided and saved.device.type != "meta":
            ptr = saved.data_ptr()
            for candidate, device, start, end in reversed(ranges):
                if saved.device == device and start <= ptr < end:
                    matching_lease = candidate
                    break
        # Detaching shares the version counter without retaining the autograd graph.
        return _ScopedSavedTensor(saved.detach(), saved._version, matching_lease)

    def unpack_hook(packed):
        if packed.lease is not None:
            packed.lease.assert_valid("backward.saved_tensor_unpack")
            scope = current_scoped_weight_borrow_scope()
            if scope is not None:
                scope.record_generation_check()
        if packed.tensor._version != packed.version:
            raise RuntimeError(
                "one of the variables needed for gradient computation has been modified by an inplace operation"
            )
        return packed.tensor

    token = _guarded_ranges.set(ranges)
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            yield
    finally:
        _guarded_ranges.reset(token)
