"""Bounded page ownership for weights and explicitly managed workspaces.

Forecast-guided eviction and shared pages are motivated by SeqMoE, Rimuru, and
WiSP: https://arxiv.org/abs/2609.12978, https://arxiv.org/abs/2610.40305,
and https://arxiv.org/abs/2606.21868. This module does not intercept PyTorch's
allocator; only the backing tensor and its leased pages are accounted here.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush
from itertools import chain
from typing import Any, Hashable, Protocol, Sequence
from uuid import uuid4

from .device_residency import DeviceResidencyPlanner


class PageGenerationMismatchError(ValueError):
    """A page handle refers to a superseded generation."""


class PageKind(str, Enum):
    WEIGHT = "weight"
    WORKSPACE = "workspace"


class CompletionFence(Protocol):
    """An event whose query is nonblocking and proves all prior uses completed."""

    def query(self) -> bool: ...


class ExclusiveHostCacheHook(Protocol):
    """Optional host RAM cache notified on VRAM weight admission and eviction."""

    def mark_vram_resident(self, keys: Sequence[Hashable]) -> Any: ...

    def unmark_vram_resident(self, keys: Sequence[Hashable]) -> Any: ...


class _CompletedFence:
    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


@dataclass(frozen=True)
class PageHandle:
    pool_id: str
    slot: int
    generation: int
    key: Hashable
    kind: PageKind
    size_bytes: int
    pages: tuple[int, ...]


@dataclass
class _Entry:
    handle: PageHandle
    state: str
    readers: int = 0
    writer: bool = False
    fence: CompletionFence | None = None
    source: Any = None
    reuse_fences: tuple[CompletionFence, ...] = ()
    ordered_stream: Any = None
    alias: Any = None
    mapping: ExitStack | None = None

    def unmap(self):
        if self.mapping is not None:
            self.alias = None
            self.mapping.close()
            self.mapping = None


class PageReadLease:
    """A page pin; CUDA readers retain it until their completion event fires."""

    def __init__(self, pool: UnifiedPagedPool, handle: PageHandle) -> None:
        self._pool = pool
        self.handle = handle
        self._released = False

    def release(self, fence: CompletionFence | None = None) -> None:
        if self._released:
            raise RuntimeError("Page read lease has already been released.")
        self._pool._release_reader(self.handle, fence)
        self._released = True

    def __enter__(self) -> PageReadLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.release()


class PageWriteLease:
    """An exclusive workspace pin retained until its completion fence fires."""

    def contiguous_bytes(self) -> Any:
        if self._released:
            raise RuntimeError("Cannot view a released workspace lease.")
        pages = self.handle.pages
        if pages != tuple(range(pages[0], pages[0] + len(pages))):
            entry = self._pool._entry(self.handle)
            if entry.alias is not None:
                return entry.alias.reshape(-1)[:self.handle.size_bytes]
            raise ValueError("Workspace pages are not contiguous.")
        storage = self._pool._storage[pages[0]:pages[-1] + 1]
        return storage.reshape(-1)[:self.handle.size_bytes]

    def __init__(self, pool: UnifiedPagedPool, handle: PageHandle) -> None:
        self._pool, self.handle = pool, handle
        self._released = False

    def release(self, fence: CompletionFence | None = None) -> None:
        if self._released:
            raise RuntimeError("Page write lease has already been released.")
        self._pool._release_writer(self.handle, fence)
        self._released = True


class UnifiedPagedPool:
    """One fixed allocation with deterministic pages and generation-checked handles.

    Calls are serialized by the owner. Eviction never selects workspaces,
    transfers, or graph readers, and preserves the weight admission floor.
    A CUDA backend must order all transfers and consumers and supply fences;
    this class does not itself publish a device page table.
    """

    def __init__(
        self,
        *,
        planner: DeviceResidencyPlanner,
        owner: str,
        capacity_bytes: int,
        page_bytes: int,
        device: Any = "cpu",
        weight_floor_pages: int = 0,
        training_mode: bool = False,
        host_cache: ExclusiveHostCacheHook | None = None,
        exclusive_host_cache: bool = False,
        virtual_pages: bool = False,
    ) -> None:
        if (type(capacity_bytes) is not int or type(page_bytes) is not int
                or page_bytes <= 0 or capacity_bytes <= 0 or capacity_bytes % page_bytes):
            raise ValueError("Pool capacity must be a positive multiple of page size.")
        count = capacity_bytes // page_bytes
        if type(weight_floor_pages) is not int or not 0 <= weight_floor_pages <= count:
            raise ValueError("Weight admission floor must fit the pool.")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Pool reservation owner must be non-empty.")
        owner = owner.strip()
        import torch

        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("Paged pool supports CPU and CUDA storage only.")
        if virtual_pages and target.type != "cuda":
            raise ValueError("Virtual pages require CUDA.")
        self._virtual = None
        planner.reserve_new(owner, capacity_bytes)
        try:
            if virtual_pages:
                from .cuda_virtual_pages import VirtualPages

                self._virtual = VirtualPages(target, count, page_bytes)
                storage = self._virtual.storage
            else:
                storage = torch.empty((count, page_bytes), dtype=torch.uint8, device=target)
        except BaseException:
            planner.release(owner)
            raise
        self._planner, self._owner = planner, owner
        self._storage = storage
        self.device = storage.device
        self.page_bytes = page_bytes
        self.capacity_bytes = capacity_bytes
        self.weight_floor_pages = weight_floor_pages
        self._id = uuid4().hex
        self._free = set(range(count))
        self._generations = [0] * count
        self._entries: dict[Hashable, _Entry] = {}
        self._read_fences: list[tuple[PageHandle, CompletionFence]] = []
        self._write_fences: list[tuple[PageHandle, CompletionFence]] = []
        self._retired_transfers: list[tuple[CompletionFence, Any]] = []
        self._retired_pages: list[tuple[tuple[int, ...], tuple[CompletionFence, ...]]] = []
        self._closed = False
        self.training_mode = bool(training_mode)
        self._step_active = False
        self._host_cache = host_cache
        self._exclusive_host_cache = bool(exclusive_host_cache) and host_cache is not None
        self._host_exclusive_keys: set[Hashable] = set()
        self._lifo_tail_keys: set[Hashable] = set()

    def set_lifo_tail_keys(self, keys: Sequence[Hashable]) -> None:
        """Protect backward LIFO tail weight keys from eviction before non-tail entries."""
        self._lifo_tail_keys = set(keys)

    def clear_lifo_tail_keys(self) -> None:
        self._lifo_tail_keys.clear()

    def _notify_host_admitted(self, key: Hashable) -> None:
        if self._exclusive_host_cache and self._host_cache is not None:
            self._host_exclusive_keys.add(key)
            self._host_cache.mark_vram_resident((key,))

    def _notify_host_evicted(self, key: Hashable) -> None:
        if self._exclusive_host_cache and self._host_cache is not None and key in self._host_exclusive_keys:
            self._host_exclusive_keys.discard(key)
            self._host_cache.unmark_vram_resident((key,))

    def _entry(self, handle: PageHandle) -> _Entry:
        if self._closed or handle.pool_id != self._id:
            raise ValueError("Page handle does not belong to an open pool.")
        entry = self._entries.get(handle.key)
        if entry is None or entry.handle != handle:
            if 0 <= handle.slot < len(self._generations):
                expected = self._generations[handle.slot]
                if handle.generation != expected or (entry is not None and entry.handle.generation != handle.generation):
                    raise PageGenerationMismatchError(
                        f"Page handle generation mismatch for key {handle.key!r} slot {handle.slot}: "
                        f"expected generation {expected}, got {handle.generation}. The handle is stale."
                    )
            raise ValueError("Page handle is stale or invalid.")
        return entry

    @property
    def allocated_pages(self) -> int:
        return len(self._generations) - len(self._free)

    def verify_handle_generation(self, handle: PageHandle) -> None:
        self._entry(handle)

    def current_handle(self, key: Hashable) -> PageHandle | None:
        if self._closed:
            raise RuntimeError("Paged pool is closed.")
        entry = self._entries.get(key)
        return entry.handle if entry is not None else None

    def _pages_needed(self, size_bytes: int) -> int:
        if type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("Page request size must be a positive integer.")
        return (size_bytes + self.page_bytes - 1) // self.page_bytes

    def _victims(
        self, needed: int, forecast: Sequence[Hashable], *, exclude: Hashable,
        incoming_weight_pages: int = 0,
    ) -> list[_Entry]:
        shortfall = needed - len(self._free)
        if shortfall <= 0:
            return []
        first_use: dict[Hashable, int] = {}
        for index, key in enumerate(forecast):
            first_use.setdefault(key, index)
        weights = sum(len(e.handle.pages) for e in self._entries.values() if e.handle.kind is PageKind.WEIGHT)
        candidates = sorted(
            (e for e in self._entries.values()
             if e.handle.key != exclude and e.handle.kind is PageKind.WEIGHT
             and e.state == "ready" and not e.readers and not e.reuse_fences),
            key=lambda e: (
                e.handle.key not in self._lifo_tail_keys,
                first_use.get(e.handle.key, float("inf")),
                -e.handle.slot,
            ),
            reverse=True,
        )
        victims: list[_Entry] = []
        for entry in candidates:
            pages = len(entry.handle.pages)
            if weights - pages + incoming_weight_pages < self.weight_floor_pages:
                continue
            victims.append(entry)
            weights -= pages
            shortfall -= pages
            if shortfall <= 0:
                return victims
        raise MemoryError("Paged pool cannot satisfy the request without evicting protected pages.")

    def _remove(self, entry: _Entry) -> None:
        entry.unmap()
        del self._entries[entry.handle.key]
        self._free.update(entry.handle.pages)
        if entry.handle.kind is PageKind.WEIGHT:
            self._notify_host_evicted(entry.handle.key)

    def request(
        self, key: Hashable, size_bytes: int, *, kind: PageKind,
        forecast: Sequence[Hashable] = (),
    ) -> tuple[PageHandle, bool]:
        """Reserve pages; duplicate requests return the existing generation."""
        if self._closed:
            raise RuntimeError("Paged pool is closed.")
        hash(key)
        if not isinstance(kind, PageKind):
            raise TypeError("Page kind must be a PageKind.")
        count = self._pages_needed(size_bytes)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.handle.size_bytes != size_bytes or existing.handle.kind is not kind:
                raise ValueError("Duplicate page request has incompatible size or kind.")
            if existing.state == "failed":
                raise RuntimeError("A failed transfer still owns this page request.")
            return existing.handle, False
        if count > len(self._generations):
            raise MemoryError("Page request exceeds the pool capacity.")
        if kind is PageKind.WORKSPACE:
            workspace_pages = sum(len(e.handle.pages) for e in self._entries.values()
                                  if e.handle.kind is PageKind.WORKSPACE)
            if workspace_pages + count > len(self._generations) - self.weight_floor_pages:
                raise MemoryError("Workspace request violates the weight admission floor.")
        victims = self._victims(
            count, forecast, exclude=key,
            incoming_weight_pages=count if kind is PageKind.WEIGHT else 0,
        )
        # All potentially failing checks precede changes to pages or generations.
        victim_keys = {entry.handle.key for entry in victims}
        available_slots = set(range(len(self._generations))) - {
            e.handle.slot for e in self._entries.values() if e.handle.key not in victim_keys
        }
        slot = min(available_slots)
        for entry in victims:
            self._remove(entry)
        pages = tuple(sorted(self._free)[:count])
        self._free.difference_update(pages)
        self._generations[slot] += 1
        handle = PageHandle(self._id, slot, self._generations[slot], key, kind, size_bytes, pages)
        self._entries[key] = _Entry(handle, "ready" if kind is PageKind.WORKSPACE else "reserved")
        return handle, True

    def request_ordered_weight(
        self, key: Hashable, size_bytes: int, *, stream: Any,
        forecast: Sequence[Hashable] = (),
    ) -> tuple[PageHandle, bool]:
        """Admit a weight whose writes will be submitted on ``stream``.

        Fenced readers and transfers can be superseded only after their events
        have been waited on by the overwrite stream. Transfer sources remain
        owned until the original H2D event actually completes. Active leases,
        incomplete or failed transfers, and forecast keys are never victims.
        """
        if self._closed:
            raise RuntimeError("Paged pool is closed.")
        if (self.device.type != "cuda" or getattr(stream, "device", None) != self.device
                or not callable(getattr(stream, "wait_event", None))
                or not isinstance(getattr(stream, "cuda_stream", None), int)):
            raise ValueError("Ordered weight admission requires a stream on the CUDA pool device.")
        hash(key)
        count = self._pages_needed(size_bytes)
        existing = self._entries.get(key)
        if existing is not None:
            return self.request(key, size_bytes, kind=PageKind.WEIGHT, forecast=forecast)
        if count > len(self._generations):
            raise MemoryError("Page request exceeds the pool capacity.")

        protected = set(forecast)
        fences_by_handle: dict[PageHandle, list[CompletionFence]] = {}
        for handle, fence in self._read_fences:
            fences_by_handle.setdefault(handle, []).append(fence)
        retired_selection: set[int] = set()
        retired_dependencies: list[CompletionFence] = []
        for retired_pages, fences in self._retired_pages:
            need = count - len(self._free) - len(retired_selection)
            if need <= 0:
                break
            selected = retired_pages[:need]
            if selected:
                retired_selection.update(selected)
                retired_dependencies.extend(fences)
        weights = sum(len(e.handle.pages) for e in self._entries.values() if e.handle.kind is PageKind.WEIGHT)
        candidates = sorted(
            (entry for entry in self._entries.values()
             if entry.handle.kind is PageKind.WEIGHT and entry.handle.key not in protected
             and not entry.writer and entry.readers == len(fences_by_handle.get(entry.handle, ()))
             and (entry.state == "ready" or (entry.state == "transferring" and entry.fence is not None))),
            key=lambda entry: (
                entry.handle.key in self._lifo_tail_keys,
                len(entry.handle.pages) != count,
                abs(len(entry.handle.pages) - count),
                -entry.handle.slot,
            ),
        )
        shortfall = count - len(self._free) - len(retired_selection)
        victims: list[_Entry] = []
        if shortfall > 0:
            for entry in candidates:
                pages = len(entry.handle.pages)
                if weights - pages + count < self.weight_floor_pages:
                    continue
                victims.append(entry)
                weights -= pages
                shortfall -= pages
                if shortfall <= 0:
                    break
            if shortfall > 0:
                raise MemoryError("Paged pool cannot satisfy the request without evicting protected pages.")

        transferring = [entry for entry in victims if entry.state == "transferring"]
        if len(self._retired_transfers) + len(transferring) > 2 * len(self._generations):
            raise MemoryError("Paged pool transfer retirement is full; retry after completion.")
        # Leave ownership unchanged if any wait fails, even after earlier waits
        # were successfully enqueued on the stream.
        dependencies: list[CompletionFence] = list(retired_dependencies)
        for entry in victims:
            dependencies.extend(entry.reuse_fences)
            if entry.state == "transferring":
                dependencies.append(entry.fence)
            dependencies.extend(fences_by_handle.get(entry.handle, ()))
        for fence in dependencies:
            stream.wait_event(fence)

        victim_handles = {entry.handle for entry in victims}
        self._retired_transfers.extend((entry.fence, entry.source) for entry in transferring)
        self._read_fences = [(handle, fence) for handle, fence in self._read_fences
                             if handle not in victim_handles]
        self._retired_pages = [(remaining, fences) for pages, fences in self._retired_pages
                               if (remaining := tuple(page for page in pages if page not in retired_selection))]
        available_slots = set(range(len(self._generations))) - {
            entry.handle.slot for entry in self._entries.values() if entry.handle not in victim_handles
        }
        slot = min(available_slots)
        for entry in victims:
            self._remove(entry)
        victim_pages = {page for entry in victims for page in entry.handle.pages}
        choices = sorted(retired_selection) + sorted(victim_pages) + sorted(self._free - victim_pages)
        pages = tuple(choices[:count])
        self._free.difference_update(pages)
        surplus = tuple(sorted(victim_pages - set(pages)))
        if surplus and dependencies:
            self._free.difference_update(surplus)
            self._retired_pages.append((surplus, tuple(dependencies)))
        self._generations[slot] += 1
        handle = PageHandle(self._id, slot, self._generations[slot], key, PageKind.WEIGHT, size_bytes, pages)
        self._entries[key] = _Entry(handle, "reserved", reuse_fences=tuple(dependencies),
                                    ordered_stream=stream)
        return handle, True

    def resize_workspace(
        self, handle: PageHandle, size_bytes: int, *, forecast: Sequence[Hashable] = (),
    ) -> PageHandle:
        entry = self._entry(handle)
        if handle.kind is not PageKind.WORKSPACE or entry.state != "ready" or entry.readers or entry.writer:
            raise RuntimeError("Only an unpinned ready workspace can be resized.")
        count = self._pages_needed(size_bytes)
        delta = count - len(handle.pages)
        workspace_pages = sum(len(e.handle.pages) for e in self._entries.values()
                              if e.handle.kind is PageKind.WORKSPACE)
        if workspace_pages + delta > len(self._generations) - self.weight_floor_pages:
            raise MemoryError("Workspace growth violates the weight admission floor.")
        victims = self._victims(delta, forecast, exclude=handle.key) if delta > 0 else []
        entry.unmap()
        for victim in victims:
            self._remove(victim)
        pages = list(handle.pages[:count])
        if delta < 0:
            self._free.update(handle.pages[count:])
        elif delta > 0:
            extra = sorted(self._free)[:delta]
            self._free.difference_update(extra)
            pages.extend(extra)
        self._generations[handle.slot] += 1
        updated = PageHandle(self._id, handle.slot, self._generations[handle.slot], handle.key,
                             handle.kind, size_bytes, tuple(pages))
        entry.handle = updated
        return updated

    def request_contiguous_workspace(
        self, key: Hashable, size_bytes: int, *, suffix: bool = False, evict_weights: bool = False,
        forecast: Sequence[Hashable] = (), allow_alias: bool = False,
    ) -> tuple[PageHandle, bool]:
        """Reserve contiguous pages, optionally evicting complete idle weights.

        Equal-cost spans prefer the farthest earliest victim use in ``forecast``;
        unseen weights sort after all forecast uses. The sliding scan is O(P)
        without a forecast and O(F + P log P) with one, for P pages and F uses.
        """
        if self._closed:
            raise RuntimeError("Paged pool is closed.")
        hash(key)
        count = self._pages_needed(size_bytes)
        total = len(self._generations)
        existing = self._entries.get(key)
        if existing is not None:
            handle = existing.handle
            if (handle.kind is not PageKind.WORKSPACE or handle.size_bytes != size_bytes
                    or (handle.pages != tuple(range(handle.pages[0], handle.pages[0] + count))
                        and (suffix or not allow_alias or existing.alias is None))
                    or (suffix and handle.pages[-1] != total - 1)):
                raise ValueError("Duplicate contiguous workspace request is incompatible.")
            return handle, False
        workspace_pages = sum(len(e.handle.pages) for e in self._entries.values()
                              if e.handle.kind is PageKind.WORKSPACE)
        if workspace_pages + count > total - self.weight_floor_pages:
            raise MemoryError("Workspace request violates the weight admission floor.")
        if count > total:
            raise MemoryError("Contiguous workspace exceeds the pool capacity.")
        first_page = total - count if suffix else 0
        weight_pages = sum(len(e.handle.pages) for e in self._entries.values() if e.handle.kind is PageKind.WEIGHT)
        owners = {
            page: e.handle.slot for e in self._entries.values()
            if evict_weights and e.handle.kind is PageKind.WEIGHT and e.state == "ready"
            and not e.readers and not e.reuse_fences
            for page in e.handle.pages
        }
        entries = {e.handle.slot: e for e in self._entries.values()}
        first_use: dict[Hashable, int] = {}
        next_use: dict[int, int] = {}
        if forecast:
            for index, forecast_key in enumerate(forecast):
                first_use.setdefault(forecast_key, index)
            next_use = {slot: first_use.get(entry.handle.key, len(forecast)) for slot, entry in entries.items()}
        active_uses: list[tuple[int, int]] = []
        window: dict[int, int] = {}
        blocked = cost = 0
        best_start = None
        best_cost = total + 1
        best_next_use = -1

        def update(page: int, delta: int) -> None:
            nonlocal blocked, cost
            if page in self._free:
                return
            owner = owners.get(page)
            if owner is None:
                blocked += delta
                return
            before = window.get(owner, 0)
            after = before + delta
            if not before or not after:
                cost += delta * len(entries[owner].handle.pages)
            if forecast and not before:
                heappush(active_uses, (next_use[owner], owner))
            if after:
                window[owner] = after
            else:
                del window[owner]

        for page in range(first_page, total):
            update(page, 1)
            start = page - count + 1
            if start < first_page:
                continue
            if blocked == 0 and cost <= best_cost and (cost == 0 or weight_pages - cost >= self.weight_floor_pages):
                earliest = -1
                if forecast and cost:
                    while active_uses[0][1] not in window:
                        heappop(active_uses)
                    earliest = active_uses[0][0]
                if cost < best_cost or (forecast and cost and earliest > best_next_use):
                    best_start, best_cost, best_next_use = start, cost, earliest
                    if cost == 0:
                        break
            update(start, -1)
        pages = None if best_start is None else tuple(range(best_start, best_start + count))
        if (allow_alias and self._virtual is not None and not suffix and len(self._free) >= count
                and (pages is None or best_cost)):
            # Only lease-based consumers can use aliases. Page tables and suffix
            # reservations always address the original contiguous allocation.
            with ExitStack() as mapping:
                free = tuple(sorted(self._free)[:count])
                alias = self._virtual.map(free, mapping)
                handle, created = self.request(key, size_bytes, kind=PageKind.WORKSPACE)
                entry = self._entry(handle)
                entry.alias = alias
                entry.mapping = mapping.pop_all()
                return handle, created
        if pages is not None and best_cost:
            for owner in {owners[page] for page in pages if page in owners}:
                self._remove(entries[owner])
        if pages is None:
            raise MemoryError("No free contiguous pages satisfy the workspace request.")
        occupied_slots = {entry.handle.slot for entry in self._entries.values()}
        slot = next(slot for slot in range(total) if slot not in occupied_slots)
        self._free.difference_update(pages)
        self._generations[slot] += 1
        handle = PageHandle(self._id, slot, self._generations[slot], key,
                            PageKind.WORKSPACE, size_bytes, pages)
        self._entries[key] = _Entry(handle, "ready")
        return handle, True

    def begin_transfer(self, handle: PageHandle, *, source: Any, stream: Any = None) -> None:
        entry = self._entry(handle)
        if handle.kind is not PageKind.WEIGHT or entry.state != "reserved":
            raise RuntimeError("Only a reserved weight can start a transfer.")
        if entry.ordered_stream is not None and (
            getattr(stream, "device", None) != self.device
            or getattr(stream, "cuda_stream", None) != entry.ordered_stream.cuda_stream
        ):
            raise RuntimeError("Ordered weight transfers must use their admission stream.")
        entry.state, entry.source = "transferring", source

    def finish_transfer(self, handle: PageHandle, fence: CompletionFence, *, source: Any) -> None:
        entry = self._entry(handle)
        if entry.state != "transferring" or entry.fence is not None:
            raise RuntimeError("Transfer is not awaiting a completion fence.")
        if not callable(getattr(fence, "query", None)):
            raise TypeError("Transfer completion requires a queryable fence.")
        entry.fence, entry.source = fence, (entry.source, source)

    def fail_transfer(self, handle: PageHandle, fence: CompletionFence | None = None) -> None:
        entry = self._entry(handle)
        if entry.state != "transferring":
            raise RuntimeError("No transfer is in progress.")
        if entry.readers:
            raise RuntimeError("Cannot fail a transfer after ordered readers have acquired it.")
        if fence is not None and not callable(getattr(fence, "query", None)):
            raise TypeError("Transfer completion requires a queryable fence.")
        # Without a fence, a potentially submitted device operation is quarantined.
        entry.state, entry.fence = "failed", fence if fence is not None else entry.fence

    def fence_failed_transfer(self, handle: PageHandle, fence: CompletionFence) -> None:
        entry = self._entry(handle)
        if entry.state != "failed" or entry.fence is not None:
            raise RuntimeError("Transfer does not need a failure fence.")
        if not callable(getattr(fence, "query", None)):
            raise TypeError("Transfer completion requires a queryable fence.")
        entry.fence = fence

    def reap(self) -> None:
        """Reclaim only pages whose transfer or reader fence reports completion."""
        pending_pages = []
        for pages, fences in self._retired_pages:
            if all(fence.query() for fence in fences):
                self._free.update(pages)
            else:
                pending_pages.append((pages, fences))
        self._retired_pages = pending_pages
        self._retired_transfers = [(fence, source) for fence, source in self._retired_transfers
                                   if not fence.query()]
        for key, entry in tuple(self._entries.items()):
            if entry.reuse_fences and all(fence.query() for fence in entry.reuse_fences):
                entry.reuse_fences = ()
            if entry.state in {"transferring", "failed"} and entry.fence is not None and entry.fence.query():
                if entry.state == "failed":
                    if not entry.readers:
                        self._remove(entry)
                else:
                    entry.state, entry.fence, entry.source = "ready", None, None
                    if entry.handle.kind is PageKind.WEIGHT:
                        self._notify_host_admitted(entry.handle.key)
        index = 0
        while index < len(self._read_fences):
            handle, fence = self._read_fences[index]
            if fence.query():
                self._entry(handle).readers -= 1
                self._read_fences.pop(index)
            else:
                index += 1
        index = 0
        while index < len(self._write_fences):
            handle, fence = self._write_fences[index]
            if fence.query():
                self._entry(handle).writer = False
                self._write_fences.pop(index)
            else:
                index += 1

    def acquire(self, handle: PageHandle) -> PageReadLease:
        entry = self._entry(handle)
        if entry.state != "ready" or entry.writer:
            raise RuntimeError("Page handle is not ready for readers.")
        entry.readers += 1
        return PageReadLease(self, handle)

    def acquire_ordered(self, handle: PageHandle, *, stream: Any) -> PageReadLease:
        """Pin a ready page or order a pending transfer before this reader.

        A transfer remains pending in the pool until its fence completes, so a
        reader on a different stream cannot bypass the wait by using acquire().
        """
        entry = self._entry(handle)
        if entry.writer:
            raise RuntimeError("Page handle has an exclusive writer.")
        if entry.state == "transferring" and entry.fence is not None:
            stream.wait_event(entry.fence)
        elif entry.state != "ready":
            raise RuntimeError("Page handle is not ready for ordered readers.")
        entry.readers += 1
        return PageReadLease(self, handle)

    @contextmanager
    def borrow_weight_lease(self, handle: PageHandle, *, stream: Any = None, release_fence: Any = None):
        self.verify_handle_generation(handle)
        target_stream = stream
        if self.device.type == "cuda":
            import torch

            if target_stream is None:
                target_stream = torch.cuda.current_stream(self.device)
        lease = self.acquire_ordered(handle, stream=stream) if stream is not None else self.acquire(handle)
        body_exc = None
        try:
            yield lease
        except BaseException as exc:
            body_exc = exc
            raise
        finally:
            self.verify_handle_generation(handle)
            try:
                fence = release_fence() if callable(release_fence) else release_fence
                if fence is None and self.device.type == "cuda":
                    fence = torch.cuda.Event()
                    fence.record(target_stream)
                lease.release(fence)
            except BaseException:
                try:
                    fallback = None
                    if self.device.type == "cuda":
                        target_stream.synchronize()
                        fallback = _CompletedFence()
                    lease.release(fallback)
                except BaseException:
                    # Keep the pin and prohibit new readers if completion is unknown.
                    self._entry(handle).state = "failed"
                    if body_exc is None:
                        raise
                if body_exc is None:
                    raise

    def acquire_workspace(self, handle: PageHandle) -> PageWriteLease:
        entry = self._entry(handle)
        if (handle.kind is not PageKind.WORKSPACE or entry.state != "ready"
                or entry.readers or entry.writer):
            raise RuntimeError("Workspace is not available for exclusive use.")
        entry.writer = True
        return PageWriteLease(self, handle)

    def _release_reader(self, handle: PageHandle, fence: CompletionFence | None) -> None:
        entry = self._entry(handle)
        if entry.readers <= 0:
            raise RuntimeError("Page handle has no reader lease.")
        if fence is None:
            if self.device.type != "cpu":
                raise RuntimeError("CUDA page readers require a completion fence.")
            entry.readers -= 1
        elif isinstance(fence, _CompletedFence):
            entry.readers -= 1
        else:
            if not callable(getattr(fence, "query", None)):
                raise TypeError("Page reader completion requires a queryable fence.")
            self._read_fences.append((handle, fence))

    def _release_writer(self, handle: PageHandle, fence: CompletionFence | None) -> None:
        entry = self._entry(handle)
        if not entry.writer:
            raise RuntimeError("Page handle has no writer lease.")
        if fence is None:
            if self.device.type != "cpu":
                raise RuntimeError("CUDA workspace writers require a completion fence.")
            entry.writer = False
        else:
            if not callable(getattr(fence, "query", None)):
                raise TypeError("Workspace completion requires a queryable fence.")
            self._write_fences.append((handle, fence))

    def invalidate(self, handle: PageHandle) -> None:
        self.invalidate_many((handle,))

    def invalidate_many(self, handles: Sequence[PageHandle]) -> None:
        entries = [self._entry(handle) for handle in handles]
        if len({entry.handle.key for entry in entries}) != len(entries):
            raise ValueError("Invalidation contains duplicate page handles.")
        if any(entry.readers or entry.writer or entry.reuse_fences
               or entry.state in {"transferring", "failed"} for entry in entries):
            raise RuntimeError("Cannot invalidate pages with outstanding use.")
        for entry in entries:
            self._remove(entry)

    def write_reference(self, handle: PageHandle, chunks: Sequence[Any]) -> None:
        """Copy CPU byte views to a reserved weight without an intermediate buffer."""
        import torch

        entry = self._entry(handle)
        if self.device.type != "cpu" or handle.kind is not PageKind.WEIGHT or entry.state != "reserved":
            raise RuntimeError("Reference writes require a reserved CPU weight.")
        if any(not isinstance(c, torch.Tensor) or c.device.type != "cpu" or c.dtype != torch.uint8
               or c.ndim != 1 or not c.is_contiguous() for c in chunks):
            raise ValueError("Reference source chunks must be contiguous CPU byte tensors.")
        if sum(c.numel() for c in chunks) != handle.size_bytes:
            raise ValueError("Reference source length must match the requested size.")
        self.begin_transfer(handle, source=chunks)
        try:
            page_index = offset = 0
            for chunk in chunks:
                position = 0
                while position < chunk.numel():
                    count = min(self.page_bytes - offset, chunk.numel() - position)
                    self._storage[handle.pages[page_index], offset:offset + count].copy_(chunk[position:position + count])
                    position += count
                    offset += count
                    if offset == self.page_bytes:
                        page_index += 1
                        offset = 0
            if offset:
                self._storage[handle.pages[page_index], offset:].zero_()
        except BaseException:
            self._remove(entry)
            raise
        entry.state, entry.source = "ready", None
        self._notify_host_admitted(entry.handle.key)

    def reference_views(self, lease: PageReadLease) -> tuple[Any, ...]:
        if self.device.type != "cpu" or lease._pool is not self or lease._released:
            raise RuntimeError("Reference lookup requires an active CPU lease.")
        self._entry(lease.handle)
        remaining = lease.handle.size_bytes
        result = []
        for page in lease.handle.pages:
            count = min(remaining, self.page_bytes)
            result.append(self._storage[page, :count])
            remaining -= count
        return tuple(result)

    def gather_reference(
        self, sources: Sequence[PageReadLease], destination: PageReadLease,
    ) -> None:
        """Gather ordered CPU byte pages into a leased, preallocated workspace."""
        if destination.handle.kind is not PageKind.WORKSPACE:
            raise ValueError("Reference gather destination must be a workspace.")
        target = self.reference_views(destination)
        source_views = tuple(self.reference_views(lease) for lease in sources)
        if any(set(lease.handle.pages) & set(destination.handle.pages) for lease in sources):
            raise ValueError("Reference gather source and destination pages overlap.")
        if sum(lease.handle.size_bytes for lease in sources) > destination.handle.size_bytes:
            raise MemoryError("Reference gather output exceeds its workspace.")
        # Clear both the unused logical bytes and the physical tail of the last page.
        for page in destination.handle.pages:
            self._storage[page].zero_()
        target_index = target_offset = 0
        for views in source_views:
            for view in views:
                position = 0
                while position < view.numel():
                    count = min(target[target_index].numel() - target_offset, view.numel() - position)
                    target[target_index][target_offset:target_offset + count].copy_(view[position:position + count])
                    position += count
                    target_offset += count
                    if target_offset == target[target_index].numel():
                        target_index += 1
                        target_offset = 0

    def _drain_completion_fences(self) -> None:
        fences = chain(
            (fence for _, fence in self._read_fences),
            (fence for _, fence in self._write_fences),
            (fence for fence, _ in self._retired_transfers),
            (fence for _, fences in self._retired_pages for fence in fences),
            (fence for entry in self._entries.values() for fence in entry.reuse_fences),
            (entry.fence for entry in self._entries.values() if entry.fence is not None),
        )
        for fence in fences:
            synchronize = getattr(fence, "synchronize", None)
            if callable(synchronize) and not fence.query():
                synchronize()

    @contextmanager
    def step_scope(self, *, release_entries: bool = True):
        if self._step_active:
            raise RuntimeError("UnifiedPagedPool training steps cannot be nested.")
        if not self._closed:
            self.reap()
        if self._closed or self._has_step_state(self.snapshot()):
            raise RuntimeError("A training step requires an open, empty UnifiedPagedPool.")
        self._step_active = True
        failed = False
        try:
            yield self
        except BaseException:
            failed = True
            raise
        finally:
            self._step_active = False
            try:
                if release_entries:
                    self._drain_completion_fences()
                self.reap()
                if release_entries:
                    for entry in tuple(self._entries.values()):
                        if entry.state == "ready" and not (entry.readers or entry.writer or entry.reuse_fences):
                            self._remove(entry)
            except Exception:
                if not failed:
                    raise
            snap = self.snapshot()
            if not failed and self._has_step_state(snap):
                raise RuntimeError(
                    "UnifiedPagedPool training step exited with leaked state: "
                    f"allocated_pages={self.allocated_pages}, reader_leases={snap['reader_leases']}, "
                    f"writer_leases={snap['writer_leases']}, pending_transfers={snap['pending_transfers']}."
                )

    @staticmethod
    def _has_step_state(snap: dict[str, int]) -> bool:
        return any(snap[key] for key in (
            "allocated_pages", "reader_leases", "writer_leases", "pending_transfers",
            "retired_transfers", "retired_pages",
        ))

    def snapshot(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "allocated_bytes": self.allocated_pages * self.page_bytes,
            "allocated_pages": self.allocated_pages,
            "free_pages": len(self._free),
            "total_pages": len(self._generations),
            "training_mode": int(self.training_mode),
            "free_bytes": len(self._free) * self.page_bytes,
            "weight_bytes": sum(len(e.handle.pages) * self.page_bytes for e in self._entries.values()
                                if e.handle.kind is PageKind.WEIGHT),
            "workspace_bytes": sum(len(e.handle.pages) * self.page_bytes for e in self._entries.values()
                                   if e.handle.kind is PageKind.WORKSPACE),
            "pending_transfers": sum(e.state in {"transferring", "failed"} for e in self._entries.values()),
            "retired_transfers": len(self._retired_transfers),
            "retired_pages": sum(len(pages) for pages, _ in self._retired_pages),
            "reader_leases": sum(e.readers for e in self._entries.values()),
            "writer_leases": sum(e.writer for e in self._entries.values()),
        }

    def close(self) -> None:
        if self._closed:
            return
        if (self._retired_transfers or self._retired_pages
                or any(e.readers or e.writer or e.reuse_fences or e.state in {"transferring", "failed"}
                       for e in self._entries.values())):
            raise RuntimeError("Paged pool has outstanding transfer or reader leases.")
        if self._exclusive_host_cache and self._host_cache is not None and self._host_exclusive_keys:
            keys_to_release = tuple(self._host_exclusive_keys)
            self._host_exclusive_keys.clear()
            self._host_cache.unmark_vram_resident(keys_to_release)
        self._lifo_tail_keys.clear()
        for entry in self._entries.values():
            entry.unmap()
        self._entries.clear()
        self._storage = None
        if self._virtual is not None:
            self._virtual.close()
        self._planner.release(self._owner)
        self._closed = True


class TrainingPagedPoolManager:
    """Own the page budget and step lifetime of a training pool."""

    def __init__(
        self,
        capacity_bytes: int,
        page_bytes: int = 2 * 1024 * 1024,
        device: Any = "cpu",
        planner: DeviceResidencyPlanner | None = None,
        owner: str = "training_unified_paged_pool",
    ) -> None:
        if type(page_bytes) is not int or page_bytes <= 0 or capacity_bytes < page_bytes:
            raise ValueError("Training pool capacity must fit at least one positive-sized page.")
        aligned_capacity = capacity_bytes // page_bytes * page_bytes
        self._planner = DeviceResidencyPlanner(aligned_capacity) if planner is None else planner
        self.pool = UnifiedPagedPool(
            planner=self._planner, owner=owner, capacity_bytes=aligned_capacity,
            page_bytes=page_bytes, device=device, weight_floor_pages=0, training_mode=True,
        )

    @property
    def allocated_pages(self) -> int:
        return self.pool.allocated_pages

    def step_scope(self):
        return self.pool.step_scope()

    def snapshot(self) -> dict[str, int]:
        return self.pool.snapshot()

    def close(self) -> None:
        self.pool.close()


__all__ = [
    "CompletionFence", "ExclusiveHostCacheHook", "PageGenerationMismatchError", "PageHandle",
    "PageKind", "PageReadLease", "PageWriteLease", "TrainingPagedPoolManager", "UnifiedPagedPool",
]
