"""Compact per-expert SVD operands for immutable physical expert weights."""

from __future__ import annotations

import copy
from typing import Any, Mapping

import torch

from mirai.core.moe.storage.physical_weights import (
    PhysicalWeightProviderContext,
    register_physical_weight_provider,
)

EXPERT_SVD_PROVIDER_NAME = "expert_svd"
EXPERT_SVD_REPRESENTATION = "svd_u_vt.v1"


class ExpertSVDPhysicalWeightProvider:
    """Store each W[out,in] as U[out,rank] and Vt[rank,in]."""

    name = EXPERT_SVD_PROVIDER_NAME
    representation = EXPERT_SVD_REPRESENTATION

    def __init__(self, context: PhysicalWeightProviderContext) -> None:
        spec = context.spec
        if spec.get("name") != self.name or spec.get("schema_version") != 1:
            raise ValueError("Unsupported expert SVD provider schema or name.")
        self.num_experts = int(context.num_experts)
        if not 0 < self.num_experts <= 65536:
            raise ValueError("Expert SVD requires a bounded positive expert count.")
        self._spec = copy.deepcopy(dict(spec))
        self._tensors = context.tensors
        self._shapes = {str(k): tuple(int(v) for v in shape) for k, shape in context.shapes.items()}
        if set(self._shapes) != {"w1", "w2", "w3"}:
            raise ValueError("Expert SVD requires w1, w2 and w3 projections.")
        if any(len(shape) != 3 or shape[0] != self.num_experts or min(shape) <= 0
               for shape in self._shapes.values()):
            raise ValueError("Expert SVD projection shapes are invalid.")
        a, b, c = self._shapes["w1"], self._shapes["w2"], self._shapes["w3"]
        if a != c or (a[1], a[2]) != (b[2], b[1]):
            raise ValueError("Expert SVD projections do not match gated MLP topology.")
        projections = spec.get("projections")
        if not isinstance(projections, Mapping) or set(projections) != set(self._shapes):
            raise ValueError("Expert SVD requires exactly three projection specifications.")
        self._projections: dict[str, tuple[str, str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {}
        all_names: set[str] = set()
        for key, raw in projections.items():
            if not isinstance(raw, Mapping) or set(raw) != {"u", "vt", "ranks"}:
                raise ValueError(f"Invalid expert SVD projection {key!r}.")
            names = (raw["u"], raw["vt"])
            ranks = raw["ranks"]
            if (any(not isinstance(n, str) or not n or n not in context.tensors for n in names)
                    or names[0] == names[1] or any(n in all_names for n in names)):
                raise ValueError("Expert SVD factor tensor names must be distinct and present.")
            if (not isinstance(ranks, list) or len(ranks) != self.num_experts
                    or any(type(rank) is not int or rank < 1 or rank > min(self._shapes[key][1:])
                           for rank in ranks)):
                raise ValueError(f"Expert SVD ranks for {key!r} are invalid.")
            u_offsets, vt_offsets = [0], [0]
            for rank in ranks:
                u_offsets.append(u_offsets[-1] + self._shapes[key][1] * rank)
                vt_offsets.append(vt_offsets[-1] + self._shapes[key][2] * rank)
            dtypes = []
            for name, length in zip(names, (u_offsets[-1], vt_offsets[-1])):
                metadata = getattr(context.tensors, "tensor_shape_dtype", None)
                if callable(metadata):
                    shape, dtype = metadata(name)
                else:
                    tensor = context.tensors[name]
                    shape, dtype = tuple(tensor.shape), str(tensor.dtype)
                if tuple(shape) != (length,) or str(dtype) not in {
                    "torch.float16", "torch.bfloat16", "torch.float32", "F16", "BF16", "F32"
                }:
                    raise ValueError(f"Expert SVD factor {name!r} has invalid shape or dtype.")
                dtypes.append(str(dtype))
            if dtypes[0] != dtypes[1]:
                raise ValueError("Expert SVD factor pairs must share a dtype.")
            self._projections[str(key)] = (
                names[0], names[1], tuple(ranks), tuple(u_offsets), tuple(vt_offsets)
            )
            all_names.update(names)
        self._names = frozenset(all_names)

    def expert_weight_shape(self, key: str) -> tuple[int, ...]:
        return self._shapes[str(key)]

    def packed_tensor_names(self) -> frozenset[str]:
        return self._names

    def manifest_spec(self) -> Mapping[str, Any]:
        return copy.deepcopy(self._spec)

    def packed_tensors(self) -> Mapping[str, Any]:
        return {name: self._tensors[name] for name in self._names}

    def physical_tensors(self, key: str) -> tuple[Any, Any]:
        u, vt, _, _, _ = self._projections[str(key)]
        cached = getattr(self._tensors, "cached_tensor", None)
        values = tuple(cached(name) if callable(cached) else self._tensors[name] for name in (u, vt))
        if any(value is None for value in values):
            raise ValueError("Expert SVD requires preloaded physical factor tensors.")
        return values  # type: ignore[return-value]

    def physical_pair(self, key: str, expert_index: int) -> tuple[Any, Any]:
        projection = str(key)
        u, vt, ranks, u_offsets, vt_offsets = self._projections[projection]
        expert = int(expert_index)
        if expert < 0 or expert >= self.num_experts:
            raise IndexError("Expert SVD index is out of range.")
        get_range = getattr(self._tensors, "get_range", None)

        def part(name: str, offsets: tuple[int, ...]) -> Any:
            start, end = offsets[expert:expert + 2]
            return (get_range(name, start, end) if callable(get_range)
                    else self._tensors[name][start:end])

        rank = ranks[expert]
        return (part(u, u_offsets).reshape(self._shapes[projection][1], rank),
                part(vt, vt_offsets).reshape(rank, self._shapes[projection][2]))

    def materialize_expert(self, key: str, expert_index: int, *, dtype: Any, device: Any) -> Any:
        u, vt = self.physical_pair(key, expert_index)
        with torch.no_grad():
            return (u.to(device=device, dtype=dtype) @ vt.to(device=device, dtype=dtype)).detach()


@register_physical_weight_provider(EXPERT_SVD_PROVIDER_NAME)
def _build_expert_svd(context: PhysicalWeightProviderContext) -> ExpertSVDPhysicalWeightProvider:
    return ExpertSVDPhysicalWeightProvider(context)


__all__ = ["EXPERT_SVD_PROVIDER_NAME", "EXPERT_SVD_REPRESENTATION", "ExpertSVDPhysicalWeightProvider"]
