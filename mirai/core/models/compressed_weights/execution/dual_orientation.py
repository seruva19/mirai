"""Exact device-local dX layouts owned by one training runtime."""

from dataclasses import dataclass
import math
from weakref import finalize, ref

import torch

_GIB = 1 << 30


@dataclass
class _Entry:
    epoch: object
    tensor: torch.Tensor


@dataclass(frozen=True)
class _Ticket:
    cache: "DualOrientationCache"
    owner: torch.nn.Module
    key: object
    rows: tuple[int | None, ...]
    dtype: torch.dtype
    epoch: tuple
    batched: bool

    def fetch(self, device):
        return self.cache.fetch(self, device)


class DualOrientationCache:
    def __init__(
        self,
        *,
        enabled: bool,
        available_ram_bytes: int | None,
        minimum_system_memory_gib=0.0,
        dual_orientation_host_budget_gib=0.0,
        max_pinned_host_gib=0.0,
        capacity_probe=None,
    ):
        if enabled and (type(available_ram_bytes) is not int or available_ram_bytes < 0):
            raise ValueError("Host capacity information unavailable")
        for value in (
            minimum_system_memory_gib,
            dual_orientation_host_budget_gib,
            max_pinned_host_gib,
        ):
            if type(value) not in (int, float) or not 0 <= value < math.inf:
                raise ValueError("Invalid host memory budget")
        self.enabled = enabled
        self._floor = math.ceil(minimum_system_memory_gib * _GIB)
        free = max(0, (available_ram_bytes or 0) - self._floor)
        self._limit = min(
            free,
            int(dual_orientation_host_budget_gib * _GIB)
            if dual_orientation_host_budget_gib
            else free,
        )
        self._probe = capacity_probe
        self._pinned_limit = int(max_pinned_host_gib * _GIB)
        self.reserved_bytes = self.host_bytes = self._pinned = 0
        self.device_bytes = self._device_reserved = 0
        self.dual_orientation_hits = self.dual_orientation_misses = 0
        self._entries: dict[object, _Entry] = {}
        self._owners = {}

    def reserve(
        self,
        *,
        forward_bytes,
        resident_bytes,
        backward_bytes,
        scale_bytes=0,
        padding_bytes=0,
        staging_bytes=0,
        hot_slots=1,
        pinned=False,
    ):
        if not self.enabled:
            return
        sizes = (
            forward_bytes,
            resident_bytes,
            backward_bytes,
            scale_bytes,
            padding_bytes,
            staging_bytes,
            hot_slots,
        )
        if (
            any(type(n) is not int or n < 0 for n in sizes)
            or not hot_slots
            or resident_bytes > forward_bytes
        ):
            raise ValueError("Invalid host reservation")
        additional = hot_slots * (
            forward_bytes
            - resident_bytes
            + backward_bytes
            + scale_bytes
            + padding_bytes
            + staging_bytes
        )
        if self.reserved_bytes + additional > self._limit:
            raise RuntimeError("Dual orientation host budget exceeded")
        if self._probe is not None:
            available = self._probe()
            if type(available) is not int or available < 0:
                raise RuntimeError("Host capacity information unavailable")
            if additional > max(0, available - self._floor):
                raise RuntimeError("Insufficient available host capacity")
        if pinned and self._pinned + additional > self._pinned_limit:
            raise RuntimeError("Dual orientation pinned host budget exceeded")
        self.reserved_bytes += additional
        if pinned:
            self._pinned += additional

    def evict(self, slot):
        entry = self._entries.pop(slot, None)
        if entry is not None:
            size = entry.tensor.untyped_storage().nbytes()
            if entry.tensor.is_cuda:
                self.device_bytes -= size
                finalize(entry.tensor, self._release_device, size)
                return
            self.host_bytes -= size
            # A caller can still hold the evicted orientation or a transpose view.
            finalize(entry.tensor, self._release_reservation, size)

    def invalidate(self, owner):
        self._drop(id(owner))

    def _drop(self, identity):
        for slot in tuple(self._entries):
            if isinstance(slot, tuple) and slot and slot[0] == identity:
                self.evict(slot)

    def attach(self, owner):
        if not self.enabled:
            return
        if getattr(owner, "_dual_orientation_cache", self) is not self:
            raise ValueError("Projection already belongs to another dual orientation cache")
        fmt = getattr(owner, "_quant_format", None) or getattr(owner, "quant_format", None)
        if fmt is None and getattr(owner, "dual_orientation_bf16", False):
            fmt = "bf16"
        if fmt not in ("nf4", "int8", "bf16"):
            raise ValueError(f"Unsupported dual orientation format: {fmt}")
        if (
            getattr(owner, "_physical_weight_provider", None) is not None
            or getattr(owner, "_packed_source", None) is not None
        ):
            raise ValueError("Dual orientation requires resident projections")
        identity = id(owner)

        def release(_):
            self._drop(identity)
            self._owners.pop(identity, None)

        self._owners[identity] = ref(owner, release)
        owner._dual_orientation_cache = self

    def backward_view(self, slab, *, slot, epoch):
        if not self.enabled:
            return slab.mT
        if slab.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.int8):
            raise ValueError("Unsupported dual orientation slab dtype")
        stamp = (epoch, slab.data_ptr(), slab._version, slab.shape, slab.stride(), slab.dtype)
        return self._store(slab, slot, stamp)

    def _store(self, weight, slot, epoch):
        entry = self._entries.get(slot)
        if entry is not None and entry.epoch == epoch and entry.tensor.device == weight.device:
            self.dual_orientation_hits += 1
            return entry.tensor
        del entry
        self.evict(slot)
        size = weight.numel() * weight.element_size()
        # Apply the same cache ceiling independently, without charging VRAM
        # to the live host capacity probe or pinned allocator.
        if weight.is_cuda:
            if self._device_reserved + size > self._limit:
                raise RuntimeError("Dual orientation device budget exceeded")
            self._device_reserved += size
        else:
            resident = weight.untyped_storage().nbytes()
            self.reserve(forward_bytes=resident, resident_bytes=resident, backward_bytes=size)
        try:
            result = weight.detach().mT.clone(memory_format=torch.contiguous_format)
        except BaseException:
            if weight.is_cuda:
                self._release_device(size)
            else:
                self._release_reservation(size)
            raise
        if result.is_cuda:
            self.device_bytes += size
        else:
            self.host_bytes += size
        self._entries[slot] = _Entry(epoch, result)
        self.dual_orientation_misses += 1
        return result

    @staticmethod
    def _epoch(owner):
        return (
            getattr(owner, "weight_generation", 0),
            tuple(
                (id(t), t.device, t.data_ptr(), t._version)
                for t in (*owner.buffers(recurse=False), *owner.parameters(recurse=False))
                if not t.requires_grad
            ),
        )

    def project(self, x, owner, key, index):
        return _FrozenSlab.apply(x, owner, key, index)

    def prime(self, owner, key, weight, indices=None):
        rows = (None,) if indices is None else tuple(int(i) for i in indices)
        epoch = self._epoch(owner)
        for i, index in enumerate(rows):
            slot = (id(owner), key, index, weight.dtype)
            self._store(weight if indices is None else weight[i], slot, epoch)
        return _Ticket(self, owner, key, rows, weight.dtype, epoch, indices is not None)

    def _release_device(self, size):
        self._device_reserved -= size

    def _release_reservation(self, size):
        self.reserved_bytes -= size

    def fetch(self, ticket: _Ticket, device):
        owner, key, rows = ticket.owner, ticket.key, ticket.rows
        dtype, epoch = ticket.dtype, ticket.epoch
        if ticket.cache is not self or epoch != self._epoch(owner):
            raise RuntimeError("Dual orientation weight changed before backward")
        tensors = []
        for index in rows:
            entry = self._entries.get((id(owner), key, index, dtype))
            if entry is None or entry.epoch != epoch:
                raise RuntimeError("Stale dual orientation slot")
            tensors.append(entry.tensor)
            self.dual_orientation_hits += 1
        if not ticket.batched:
            return tensors[0] if tensors[0].device == torch.device(device) else tensors[0].to(device)
        size = sum(t.untyped_storage().nbytes() for t in tensors)
        if torch.device(device).type == "cpu":
            self.reserve(forward_bytes=0, resident_bytes=0, backward_bytes=0, staging_bytes=size)
            try:
                result = torch.stack(tensors)
            except BaseException:
                self._release_reservation(size)
                raise
            finalize(result, self._release_reservation, size)
            return result
        result = torch.empty((len(rows), *tensors[0].shape), device=device, dtype=dtype)
        for row, tensor in zip(result, tensors):
            row.copy_(tensor)
        return result


class _FrozenSlab(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, owner, key, index):
        slab = getattr(owner, key)
        if slab.requires_grad or slab.dtype != torch.bfloat16:
            raise ValueError("Dual orientation requires a frozen BF16 slab")
        weight = slab[index]
        ctx.ticket = owner._dual_orientation_cache.prime(owner, (key, index), weight)
        return x @ weight.mT

    @staticmethod
    def backward(ctx, grad):
        return torch.nn.functional.linear(grad, ctx.ticket.fetch(grad.device)), None, None, None


def install_dual_orientation(model, memory):
    import psutil
    from .linear import CompressedLinear
    from .experts import CompressedGroupedExperts

    if model is None:
        raise ValueError("Dual orientation requires initialized resident weights")

    def available():
        return psutil.virtual_memory().available

    cache = DualOrientationCache(
        enabled=True,
        available_ram_bytes=available(),
        capacity_probe=available,
        minimum_system_memory_gib=memory.minimum_system_memory_gib,
        dual_orientation_host_budget_gib=memory.dual_orientation_host_budget_gib,
        max_pinned_host_gib=memory.max_pinned_host_gib,
    )
    for module in model.modules():
        if isinstance(module, (CompressedLinear, CompressedGroupedExperts)) or getattr(
            module, "dual_orientation_supported", False
        ):
            cache.attach(module)
    if not cache._owners:
        raise ValueError("dual_orientation_packed_backward requires supported frozen projections")
    return cache
