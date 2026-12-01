"""Step-scoped, byte-bounded representations of frozen expert weights."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import torch

from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


@dataclass
class _CacheEntry:
    value: torch.Tensor | tuple[torch.Tensor, ...]
    signature: tuple[Any, ...]
    sources: tuple[torch.Tensor, ...]
    storages: dict[int, Any]


class MicrobatchWeightCache:
    """Retain immutable representations until the accumulation scope exits."""

    def __init__(self, capacity_bytes: int, planner: DeviceResidencyPlanner) -> None:
        self.capacity_bytes = int(capacity_bytes)
        if self.capacity_bytes <= 0 or not isinstance(planner, DeviceResidencyPlanner):
            raise ValueError("Microbatch cache needs positive capacity and a residency planner.")
        self._planner = planner
        self._entries: OrderedDict[tuple[Any, ...], _CacheEntry] = OrderedDict()
        self._storage_refs: dict[int, tuple[Any, int]] = {}
        self._generations: dict[Any, int] = {}
        self._targets: list[Any] = []
        self.resident_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self._owner = f"microbatch_weight_cache:{id(self)}"
        self._planner.replace(self._owner, self.capacity_bytes)

    def bind_pipeline(self, pipeline: Any) -> None:
        from .experts import CompressedGroupedExperts
        from .mixed_precision import MixedPrecisionGroupedExperts

        seen: set[int] = set()
        try:
            for _, block in pipeline.get_block_swap_units():
                for module in block.modules():
                    if isinstance(module, MixedPrecisionGroupedExperts):
                        raise ValueError("Microbatch cache does not support mixed-precision expert pools.")
                    if not isinstance(module, CompressedGroupedExperts) or id(module) in seen:
                        continue
                    seen.add(id(module))
                    if (module._packed_source is not None
                            or module._physical_weight_provider is not None
                            or module.expert_weight_access != "chunked_dequant"
                            or module._quant_format not in {"int8", "nf4", "fp8", "mxfp4", "nvfp4"}
                            or not module.is_fully_loaded()):
                        raise ValueError("Microbatch cache requires resident, fully loaded frozen grouped experts.")
                    if getattr(module, "_microbatch_weight_cache", None) is not None:
                        raise RuntimeError("Expert module already has a microbatch weight cache.")
                    module._microbatch_weight_cache = self
                    self._targets.append(module)
            if not self._targets:
                raise ValueError("Pipeline has no compatible compressed grouped experts for microbatch caching.")
        except BaseException:
            self.close()
            raise

    def invalidate(self, owner: Any) -> None:
        self._generations[owner] = self._generations.get(owner, 0) + 1
        owner._nf4_pair_codebook_cache.clear()
        for key in list(self._entries):
            if key[0] is owner:
                self._discard(key)

    def _discard(self, key: tuple[Any, ...]) -> None:
        entry = self._entries.pop(key)
        for storage_id in entry.storages:
            storage, count = self._storage_refs[storage_id]
            if count == 1:
                self.resident_bytes -= int(storage.nbytes())
                del self._storage_refs[storage_id]
            else:
                self._storage_refs[storage_id] = (storage, count - 1)

    @staticmethod
    def _snapshot(owner: Any, keys: tuple[str, ...]) -> tuple[Any, ...]:
        sources = tuple(
            (name, tensor) for name, tensor in owner._buffers.items()
            if tensor is not None and any(name.startswith(f"{key}_") for key in keys)
        )
        if not sources or any(tensor.requires_grad for _, tensor in sources):
            raise RuntimeError("Microbatch cache accepts only frozen resident expert buffers.")
        storages = tuple(tensor.untyped_storage() for _, tensor in sources)
        try:
            signature = tuple(
                (name, id(tensor), int(tensor._version), storage._cdata,
                 tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(),
                 str(tensor.dtype), str(tensor.device))
                for (name, tensor), storage in zip(sources, storages)
            )
        except RuntimeError as exc:
            raise RuntimeError("Microbatch cache requires versioned expert tensors; inference tensors are unsupported.") from exc
        metadata = tuple(
            (name, repr(getattr(owner, name, None))) for name in (
                "_nf4_meta", "_nf4_shapes", "_microscaling_meta", "_microscaling_shapes",
                "_blockwise_fp8_meta", "_blockwise_fp8_shapes", "_expert_rotation_keys",
                *(f"{key}_group_size" for key in keys),
            )
        )
        return sources, storages, (signature, metadata)

    def guard(self, owner: Any, keys: tuple[str, ...]) -> tuple[Any, ...]:
        sources, storages, signature = self._snapshot(owner, keys)
        return signature, sources, storages, self._generations.get(owner, 0)

    def validate_guard(self, owner: Any, keys: tuple[str, ...], guard: tuple[Any, ...]) -> None:
        if (self._snapshot(owner, keys)[2] != guard[0]
                or self._generations.get(owner, 0) != guard[3]):
            self.invalidate(owner)
            raise RuntimeError("Frozen expert buffers changed between forward and backward.")

    def materialize(
        self, owner: Any, keys: tuple[str, ...], indices: tuple[int, ...],
        dtype: torch.dtype, device: torch.device, build: Callable[[], Any],
    ) -> Any:
        device = torch.device(device)
        sources, storages, signature = self._snapshot(owner, keys)
        stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
        cache_key = (owner, keys, indices, dtype, str(device), stream)
        entry = self._entries.get(cache_key)
        if entry is not None:
            if entry.signature == signature:
                self._entries.move_to_end(cache_key)
                self.hits += 1
                return entry.value
            self._discard(cache_key)
            owner._nf4_pair_codebook_cache.clear()
        self.misses += 1
        with torch.no_grad():
            value = build()
        values = value if isinstance(value, tuple) else (value,)
        if any(not isinstance(item, torch.Tensor) or item.requires_grad or item.grad_fn is not None
               for item in values):
            raise RuntimeError("Microbatch cache representation must be a frozen tensor.")
        # Source storages are retained to make storage rebinding and address reuse
        # unambiguous. Count complete storages, including views and shared bases.
        all_storages = (*storages, *(item.untyped_storage() for item in values))
        unique = {storage._cdata: storage for storage in all_storages}
        size = sum(int(storage.nbytes()) for storage in unique.values())
        if size > self.capacity_bytes:
            return value
        def extra_bytes() -> int:
            return sum(int(storage.nbytes()) for storage_id, storage in unique.items()
                       if storage_id not in self._storage_refs)

        while self._entries and self.resident_bytes + extra_bytes() > self.capacity_bytes:
            self._discard(next(iter(self._entries)))
        self._entries[cache_key] = _CacheEntry(
            value=value, signature=signature,
            sources=tuple(tensor for _, tensor in sources), storages=unique,
        )
        for storage_id, storage in unique.items():
            previous = self._storage_refs.get(storage_id)
            if previous is None:
                self._storage_refs[storage_id] = (storage, 1)
                self.resident_bytes += int(storage.nbytes())
            else:
                self._storage_refs[storage_id] = (previous[0], previous[1] + 1)
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes)
        return value

    def close(self) -> None:
        self._entries.clear()
        self._storage_refs.clear()
        self._generations.clear()
        self.resident_bytes = 0
        for module in self._targets:
            if getattr(module, "_microbatch_weight_cache", None) is self:
                del module._microbatch_weight_cache
        self._targets.clear()
        self._planner.release(self._owner)


__all__ = ["MicrobatchWeightCache"]
