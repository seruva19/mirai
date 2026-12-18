"""Reusable flat-buffer H2D residency for immutable module blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


_BUFFER_ALIGNMENT = 16


def _align(value: int, alignment: int = _BUFFER_ALIGNMENT) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


@dataclass
class _TensorBinding:
    owner: Any
    name: str
    kind: str
    shape: tuple[int, ...]
    dtype: Any
    offset: int
    nbytes: int

    def view(self, flat: Any) -> Any:
        raw = flat.narrow(0, self.offset, self.nbytes)
        return raw.view(self.dtype).view(self.shape)

    def assign(self, tensor: Any) -> None:
        if self.kind == "parameter":
            self.owner._parameters[self.name].data = tensor
        else:
            self.owner._buffers[self.name] = tensor


@dataclass
class _RingSlot:
    flat: Any
    owner: FlatRingModuleResidency | None = None
    free_event: Any | None = None


class FlatRingModuleResidency:
    """One immutable block backed by a flat CPU master or direct mmap views."""

    def __init__(
        self,
        pool: FlatRingResidencyPool,
        *,
        module: Any,
        rank: int,
        bindings: list[_TensorBinding],
        cpu_flat: Any | None,
        pinned_bytes: int,
        total_bytes: int | None = None,
        cpu_views: list[Any] | None = None,
        mmap_sources: list[Any] | None = None,
        mmap_offsets: list[int] | None = None,
    ) -> None:
        self._pool = pool
        self.module = module
        self.rank = int(rank)
        self._bindings = bindings
        self._cpu_flat = cpu_flat
        self._cpu_views = cpu_views
        self._mmap_sources = mmap_sources
        self._mmap_offsets = mmap_offsets
        self._total_bytes = (
            int(total_bytes)
            if total_bytes is not None
            else (int(cpu_flat.numel()) if cpu_flat is not None else 0)
        )
        self._pinned_bytes = int(pinned_bytes)
        self._device: Any | None = None
        self._slot_index: int | None = None
        self._device_tensors: list[Any] = []

    @property
    def bytes(self) -> int:
        return self._total_bytes

    @property
    def host_bytes(self) -> int:
        """Unique physical host-RAM backing retained by this ring unit."""
        if self._cpu_flat is None:
            return 0
        return int(self._cpu_flat.untyped_storage().nbytes())

    @property
    def device_bytes(self) -> int:
        """Ring units view preallocated pool slots counted in ring_buffer_bytes."""
        return 0

    @property
    def pinned_bytes(self) -> int:
        return self._pinned_bytes

    @property
    def backing_store_bytes(self) -> int:
        return 0

    @property
    def device(self) -> str:
        return "cpu" if self._device is None else str(self._device)

    def _assign_cpu(self) -> None:
        if self._cpu_views is not None:
            for binding, cpu_tensor in zip(self._bindings, self._cpu_views, strict=True):
                binding.assign(cpu_tensor)
            return
        for binding in self._bindings:
            binding.assign(binding.view(self._cpu_flat))

    def _assign_device(self, flat: Any) -> None:
        tensors = [binding.view(flat) for binding in self._bindings]
        for binding, tensor in zip(self._bindings, tensors, strict=True):
            binding.assign(tensor)
        self._device_tensors = tensors

    def load(self, device: Any, *, stream: Any | None = None) -> Any | None:
        return self._pool.load(self, device=device, stream=stream)

    def record_stream(self, stream: Any) -> None:
        for tensor in self._device_tensors:
            tensor.record_stream(stream)

    def mark_consumed(self, stream: Any) -> None:
        self._pool.mark_consumed(self, stream=stream)

    def offload(self) -> None:
        self._pool.offload(self)


class FlatRingResidencyPool:
    """Pack immutable blocks on CPU and stream them through reusable GPU slots."""

    def __init__(
        self,
        modules: Iterable[Any],
        *,
        ring_size: int,
        pin_budget_bytes: int | None,
        direct_mmap: bool = False,
        staging_pool: Any | None = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("torch is required for flat H2D residency.")
        self.ring_size = max(1, int(ring_size))
        self._direct_mmap = bool(direct_mmap)
        self._staging_pool = staging_pool
        self._target: Any | None = None
        self._slots: list[_RingSlot] = []
        self._h2d_copies = 0
        self._h2d_bytes = 0
        self.units: list[FlatRingModuleResidency] = []
        remaining = pin_budget_bytes
        for rank, module in enumerate(modules):
            if self._direct_mmap:
                bindings, cpu_views, unique_sources, unique_offsets, total_bytes = (
                    self._inventory_direct_mmap(module)
                )
                unit = FlatRingModuleResidency(
                    self,
                    module=module,
                    rank=rank,
                    bindings=bindings,
                    cpu_flat=None,
                    pinned_bytes=0,
                    total_bytes=total_bytes,
                    cpu_views=cpu_views,
                    mmap_sources=unique_sources,
                    mmap_offsets=unique_offsets,
                )
                unit._assign_cpu()
                self.units.append(unit)
                continue
            bindings, sources, total_bytes = self._inventory(module)
            use_pinned = remaining is None or total_bytes <= int(remaining)
            cpu_flat = self._allocate_cpu(total_bytes, pin=use_pinned)
            pinned_bytes = total_bytes if bool(cpu_flat.is_pinned()) else 0
            for binding, source in zip(bindings, sources, strict=True):
                binding.view(cpu_flat).copy_(source)
            unit = FlatRingModuleResidency(
                self,
                module=module,
                rank=rank,
                bindings=bindings,
                cpu_flat=cpu_flat,
                pinned_bytes=pinned_bytes,
            )
            unit._assign_cpu()
            self.units.append(unit)
            if remaining is not None:
                remaining = max(0, int(remaining) - pinned_bytes)
        self._slot_bytes = max((unit.bytes for unit in self.units), default=0)

    @staticmethod
    def _inventory_direct_mmap(
        module: Any,
    ) -> tuple[list[_TensorBinding], list[Any], list[Any], list[int], int]:
        bindings: list[_TensorBinding] = []
        cpu_views: list[Any] = []
        unique_sources: list[Any] = []
        unique_offsets: list[int] = []
        by_view: dict[tuple[Any, ...], int] = {}
        offset = 0

        def _register(owner: Any, name: str, kind: str, tensor: Any) -> None:
            nonlocal offset
            source = tensor.detach().to(device="cpu").contiguous()
            nbytes = int(source.numel()) * int(source.element_size())
            view_key = (
                source.data_ptr(),
                tuple(source.shape),
                tuple(source.stride()),
                source.dtype,
            )
            if view_key in by_view:
                binding_offset = by_view[view_key]
            else:
                offset = _align(offset)
                binding_offset = offset
                by_view[view_key] = binding_offset
                unique_sources.append(source)
                unique_offsets.append(binding_offset)
                offset += nbytes
            bindings.append(
                _TensorBinding(
                    owner=owner,
                    name=str(name),
                    kind=kind,
                    shape=tuple(source.shape),
                    dtype=source.dtype,
                    offset=binding_offset,
                    nbytes=nbytes,
                )
            )
            cpu_views.append(source)

        for owner in module.modules():
            for name, parameter in owner._parameters.items():
                if parameter is None or bool(parameter.requires_grad):
                    continue
                _register(owner, str(name), "parameter", parameter)
            for name, buffer in owner._buffers.items():
                if buffer is None or not torch.is_tensor(buffer):
                    continue
                _register(owner, str(name), "buffer", buffer)
        return bindings, cpu_views, unique_sources, unique_offsets, _align(offset)

    @staticmethod
    def _inventory(module: Any) -> tuple[list[_TensorBinding], list[Any], int]:
        bindings: list[_TensorBinding] = []
        sources: list[Any] = []
        offset = 0
        for owner in module.modules():
            for name, parameter in owner._parameters.items():
                if parameter is None or bool(parameter.requires_grad):
                    continue
                source = parameter.detach().to(device="cpu").contiguous()
                offset = _align(offset)
                nbytes = int(source.numel()) * int(source.element_size())
                bindings.append(
                    _TensorBinding(
                        owner=owner,
                        name=str(name),
                        kind="parameter",
                        shape=tuple(source.shape),
                        dtype=source.dtype,
                        offset=offset,
                        nbytes=nbytes,
                    )
                )
                sources.append(source)
                offset += nbytes
            for name, buffer in owner._buffers.items():
                if buffer is None or not torch.is_tensor(buffer):
                    continue
                source = buffer.detach().to(device="cpu").contiguous()
                offset = _align(offset)
                nbytes = int(source.numel()) * int(source.element_size())
                bindings.append(
                    _TensorBinding(
                        owner=owner,
                        name=str(name),
                        kind="buffer",
                        shape=tuple(source.shape),
                        dtype=source.dtype,
                        offset=offset,
                        nbytes=nbytes,
                    )
                )
                sources.append(source)
                offset += nbytes
        return bindings, sources, _align(offset)

    @staticmethod
    def _allocate_cpu(size: int, *, pin: bool) -> Any:
        try:
            return torch.empty(int(size), dtype=torch.uint8, pin_memory=bool(pin))
        except (RuntimeError, OSError):
            return torch.empty(int(size), dtype=torch.uint8)

    @property
    def pinned_bytes(self) -> int:
        return sum(unit.pinned_bytes for unit in self.units)

    @property
    def ring_buffer_bytes(self) -> int:
        return int(self.ring_size * self._slot_bytes)

    @property
    def h2d_copies(self) -> int:
        return self._h2d_copies

    @property
    def h2d_bytes(self) -> int:
        return self._h2d_bytes

    def _ensure_slots(self, target: Any) -> None:
        if target.type != "cuda":
            raise ValueError("flat_ring block swap requires a CUDA device.")
        if self._target is not None and self._target != target:
            raise ValueError("A flat H2D ring cannot span multiple CUDA devices.")
        if not self._slots:
            self._slots = [
                _RingSlot(torch.empty(self._slot_bytes, dtype=torch.uint8, device=target))
                for _ in range(self.ring_size)
            ]
            self._target = target

    def load(
        self,
        unit: FlatRingModuleResidency,
        *,
        device: Any,
        stream: Any | None,
    ) -> Any | None:
        target = torch.device(device)
        if unit._device == target:
            return None
        self._ensure_slots(target)
        slot_index = unit.rank % self.ring_size
        slot = self._slots[slot_index]
        if slot.owner is not None and slot.owner is not unit:
            raise RuntimeError(
                "flat H2D ring slot collision; increase prefetch ring capacity or "
                "reduce memory.block_swap_prefetch_depth."
            )

        def _copy() -> Any | None:
            active_stream = stream if stream is not None else torch.cuda.current_stream(target)
            if slot.free_event is not None:
                active_stream.wait_event(slot.free_event)
            if unit._mmap_sources is not None and unit._mmap_offsets is not None:
                if self._staging_pool is not None and stream is not None:
                    self._staging_pool.copy_coalesced_into(
                        unit._mmap_sources,
                        slot.flat,
                        unit._mmap_offsets,
                        stream=stream,
                        total_bytes=unit.bytes,
                    )
                else:
                    for src, offset in zip(
                        unit._mmap_sources, unit._mmap_offsets, strict=True
                    ):
                        nbytes = int(src.numel()) * int(src.element_size())
                        slot.flat.narrow(0, offset, nbytes).copy_(
                            src.view(-1).view(torch.uint8),
                            non_blocking=False,
                        )
            else:
                slot.flat.narrow(0, 0, unit.bytes).copy_(
                    unit._cpu_flat, non_blocking=bool(unit.pinned_bytes)
                )
            unit._assign_device(slot.flat)
            event = torch.cuda.Event()
            event.record(active_stream)
            return event

        if stream is None:
            event = _copy()
            if event is not None:
                event.synchronize()
                event = None
        else:
            with torch.cuda.stream(stream):
                event = _copy()
        slot.owner = unit
        unit._slot_index = slot_index
        unit._device = target
        self._h2d_copies += 1
        self._h2d_bytes += unit.bytes
        return event

    def mark_consumed(self, unit: FlatRingModuleResidency, *, stream: Any) -> None:
        if unit._slot_index is None:
            return
        slot = self._slots[unit._slot_index]
        if slot.owner is not unit:
            return
        event = torch.cuda.Event()
        event.record(stream)
        slot.free_event = event

    def offload(self, unit: FlatRingModuleResidency) -> None:
        if unit._device is None:
            return
        unit._assign_cpu()
        if unit._slot_index is not None:
            slot = self._slots[unit._slot_index]
            if slot.owner is unit:
                slot.owner = None
        unit._device_tensors.clear()
        unit._slot_index = None
        unit._device = None

    def release_device(self) -> None:
        """Drop every device binding and the reusable CUDA slot allocation.

        ``offload`` releases a block's ownership of a slot but deliberately
        keeps the ring itself allocated for the next block.  A pipeline-stage
        transition has no next block, so retaining those slots would keep the
        old stage's peak transfer window alive beside the next model.
        """

        for unit in self.units:
            self.offload(unit)
        self._slots.clear()
        self._target = None
