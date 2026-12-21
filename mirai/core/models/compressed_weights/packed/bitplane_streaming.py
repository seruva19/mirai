"""Prefix-compatible scalar codebooks stored in native packed tensor ranges.

The tree and most-significant-bit-first planes follow PagedMoE section 5:
https://arxiv.org/abs/2611.03173. This reference builds its leaf codebooks
with bounded Lloyd iterations; it does not claim the paper's optimized solver.
"""

from __future__ import annotations

import copy
import hashlib
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

import torch

from mirai.core.moe.storage.physical_weights import (
    PhysicalWeightProviderContext,
    register_physical_weight_provider,
)


PREFIX_SCHEMA_VERSION = 1
PAGED_BITPLANE_PROVIDER_NAME = "paged_bitplane"
_MAX_EXPERT_ELEMENTS = 64 * 1024 * 1024
_MAX_GROUP_SIZE = 8192
_MAX_FIELD_BYTES = 1024 * 1024 * 1024
_MAX_DENSE_BUILD_BYTES = 512 * 1024 * 1024


def _sha(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class PrefixGeometry:
    experts: int
    rows: int
    columns: int
    group_size: int

    def __post_init__(self) -> None:
        if not (1 <= self.experts <= 65536 and 1 <= self.rows <= _MAX_EXPERT_ELEMENTS):
            raise ValueError("Invalid prefix expert count or row count.")
        if not (1 <= self.columns <= _MAX_EXPERT_ELEMENTS):
            raise ValueError("Invalid prefix column count.")
        if not (1 <= self.group_size <= _MAX_GROUP_SIZE) or self.columns % self.group_size:
            raise ValueError("Prefix groups must divide each row and fit the group limit.")
        if self.rows * self.columns > _MAX_EXPERT_ELEMENTS:
            raise ValueError("Prefix expert matrix exceeds the bounded decode limit.")
        if self.experts * self.rows * self.columns // self.group_size * 256 * 4 > _MAX_FIELD_BYTES:
            raise ValueError("Prefix codebook field exceeds the allocation limit.")
        if self.experts * ((self.rows * self.columns + 7) // 8) > _MAX_FIELD_BYTES:
            raise ValueError("Prefix plane field exceeds the allocation limit.")

    @property
    def elements(self) -> int:
        return self.rows * self.columns

    @property
    def groups(self) -> int:
        return self.elements // self.group_size

    @property
    def plane_bytes(self) -> int:
        return (self.elements + 7) // 8


def _tree_for_group(group: torch.Tensor, iterations: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    group = group.to(torch.float64)
    low, high = group.min(), group.max()
    centers = torch.linspace(float(low), float(high), 256, dtype=torch.float64)
    counts = torch.zeros(256, dtype=torch.float64)
    for _ in range(iterations):
        indices = (group[:, None] - centers[None, :]).abs().argmin(dim=1)
        counts = torch.bincount(indices, minlength=256).double()
        sums = torch.zeros(256, dtype=torch.float64).scatter_add_(0, indices, group)
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
        centers = centers.sort(stable=True).values
    indices = (group[:, None] - centers[None, :]).abs().argmin(dim=1)
    counts = torch.bincount(indices, minlength=256).double()
    sums = torch.zeros(256, dtype=torch.float64).scatter_add_(0, indices, group)
    centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    order = centers.argsort(stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(256)
    indices = inverse[indices]
    current, counts = centers[order], counts[order]
    levels: list[torch.Tensor] = [torch.empty(0)] * 8
    levels[7] = current.float()
    for depth in range(7, 0, -1):
        pairs = current.reshape(-1, 2)
        pair_counts = counts.reshape(-1, 2)
        totals = pair_counts.sum(dim=1)
        weighted = (pairs * pair_counts).sum(dim=1) / totals.clamp_min(1)
        current = torch.where(totals > 0, weighted, pairs.mean(dim=1))
        counts = totals
        levels[depth - 1] = current.float()
    return indices, levels


def pack_prefix_weights(
    weights: torch.Tensor, *, group_size: int, prefix: str, iterations: int = 8,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Create versioned native tensor fields for an [expert, row, column] array."""
    if not isinstance(weights, torch.Tensor) or weights.ndim != 3:
        raise ValueError("Prefix weights must be an [expert, row, column] tensor.")
    if type(group_size) is not int or type(iterations) is not int:
        raise ValueError("Prefix group size and Lloyd iterations must be integers.")
    geometry = PrefixGeometry(*(int(n) for n in weights.shape), group_size)
    if geometry.experts * geometry.elements * 4 > _MAX_DENSE_BUILD_BYTES:
        raise ValueError("Prefix construction exceeds the dense working-set limit.")
    if not isinstance(prefix, str) or not prefix or not 1 <= iterations <= 64:
        raise ValueError("Prefix name and bounded Lloyd iterations are required.")
    values = weights.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Prefix weights must be finite.")
    planes = [torch.zeros((geometry.experts, geometry.plane_bytes), dtype=torch.uint8) for _ in range(8)]
    books = [torch.empty((geometry.experts, geometry.groups, 1 << depth), dtype=torch.float32) for depth in range(1, 9)]
    for expert in range(geometry.experts):
        rows = values[expert].reshape(geometry.groups, geometry.group_size)
        index_groups = []
        for group_index, group in enumerate(rows):
            indices, levels = _tree_for_group(group, int(iterations))
            index_groups.append(indices)
            for depth, level in enumerate(levels):
                books[depth][expert, group_index] = level
        indices = torch.cat(index_groups)
        pad = geometry.plane_bytes * 8 - geometry.elements
        shifts = torch.arange(8, dtype=torch.int64)
        for plane in range(8):
            bits = ((indices >> (7 - plane)) & 1).to(torch.uint8)
            if pad:
                bits = torch.cat((bits, torch.zeros(pad, dtype=torch.uint8)))
            planes[plane][expert] = torch.sum(bits.reshape(-1, 8).to(torch.int64) << shifts, dim=1).to(torch.uint8)
    names = {"planes": [f"{prefix}.plane{d}" for d in range(1, 9)],
             "books": [f"{prefix}.book{d}" for d in range(1, 9)]}
    fields = {name: tensor for name, tensor in zip(names["planes"], planes)}
    fields.update({name: tensor for name, tensor in zip(names["books"], books)})
    hashes = {kind: [[_sha(fields[name][expert]) for expert in range(geometry.experts)]
                     for name in names[kind]] for kind in ("planes", "books")}
    spec: dict[str, Any] = {
        "version": PREFIX_SCHEMA_VERSION,
        "shape": [geometry.experts, geometry.rows, geometry.columns],
        "group_size": geometry.group_size,
        "names": names,
        "sha256": hashes,
        "physical_bytes_per_weight": sum(
            field.numel() * field.element_size() for field in fields.values()
        ) / weights.numel(),
        "cold_read_bytes_per_weight": {
            str(depth): (depth * geometry.plane_bytes + 4 * geometry.groups * (1 << depth))
            / geometry.elements
            for depth in range(1, 9)
        },
    }
    return spec, fields


def validate_prefix_spec(spec: Mapping[str, Any], source: Mapping[str, Any]) -> PrefixGeometry:
    """Validate all field ranges through source metadata before reading a plane."""
    if not isinstance(spec, Mapping) or type(spec.get("version")) is not int or spec.get("version") != PREFIX_SCHEMA_VERSION:
        raise ValueError("Unsupported prefix payload version.")
    shape = spec.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or any(type(v) is not int for v in shape):
        raise ValueError("Invalid prefix shape.")
    group_size = spec.get("group_size")
    if type(group_size) is not int:
        raise ValueError("Invalid prefix group size.")
    geometry = PrefixGeometry(*shape, group_size)
    names, hashes = spec.get("names"), spec.get("sha256")
    if not isinstance(names, Mapping) or not isinstance(hashes, Mapping):
        raise ValueError("Prefix names and checksums are required.")
    all_names: set[str] = set()
    shape_dtype = getattr(source, "tensor_shape_dtype", None)
    if not callable(shape_dtype) and not isinstance(source, dict):
        raise ValueError("Prefix source must expose tensor metadata before payload reads.")
    for kind in ("planes", "books"):
        entries, digest_rows = names.get(kind), hashes.get(kind)
        if not isinstance(entries, list) or len(entries) != 8 or not isinstance(digest_rows, list) or len(digest_rows) != 8:
            raise ValueError("Each prefix payload requires eight planes and eight codebooks.")
        for depth, (name, digests) in enumerate(zip(entries, digest_rows), start=1):
            if not isinstance(name, str) or not name or name in all_names or name not in source:
                raise ValueError("Prefix field names must be distinct and present.")
            all_names.add(name)
            if not isinstance(digests, list) or len(digests) != geometry.experts or any(
                not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdef" for c in item)
                for item in digests
            ):
                raise ValueError("Prefix fields require one SHA-256 digest per expert.")
            if callable(shape_dtype):
                actual_shape, dtype = shape_dtype(name)
            else:
                tensor = source[name]
                actual_shape, dtype = tuple(tensor.shape), str(tensor.dtype)
            expected = ((geometry.experts, geometry.plane_bytes) if kind == "planes"
                        else (geometry.experts, geometry.groups, 1 << depth))
            permitted = {"U8", "torch.uint8"} if kind == "planes" else {"F32", "torch.float32"}
            if tuple(actual_shape) != expected or str(dtype) not in permitted:
                raise ValueError(f"Invalid prefix {kind} field geometry or dtype.")
    return geometry


_PREFIX_VALIDATION_SEAL = object()


def _tensor_version(tensor: torch.Tensor) -> int:
    if tensor.is_inference():
        return -1
    return int(getattr(tensor, "_version", 0))


def _tensor_versions(planes: tuple[torch.Tensor, ...], codebook: torch.Tensor) -> tuple[int, ...]:
    return tuple(_tensor_version(t) for t in (*planes, codebook))


@dataclass(frozen=True)
class PrefixSlice:
    geometry: PrefixGeometry
    depth: int
    planes: tuple[torch.Tensor, ...]
    codebook: torch.Tensor
    _validation_seal: object = field(default=None, init=False, repr=False, compare=False)
    _validated_versions: tuple[int, ...] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def lut_dtype(self) -> str:
        dtype_map = {
            torch.float32: "fp32",
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
        }
        return dtype_map.get(self.codebook.dtype, str(self.codebook.dtype))

    @property
    def validated(self) -> bool:
        if any(t.is_inference() for t in (*self.planes, self.codebook)):
            return False
        return (
            self._validation_seal is _PREFIX_VALIDATION_SEAL
            and self._validated_versions is not None
            and _tensor_versions(self.planes, self.codebook) == self._validated_versions
        )


def _make_validated_prefix_slice(
    geometry: PrefixGeometry,
    depth: int,
    planes: tuple[torch.Tensor, ...],
    codebook: torch.Tensor,
) -> PrefixSlice:
    payload = PrefixSlice(geometry, depth, planes, codebook)
    object.__setattr__(payload, "_validation_seal", _PREFIX_VALIDATION_SEAL)
    object.__setattr__(payload, "_validated_versions", _tensor_versions(planes, codebook))
    return payload


class _ExpertPrefixReader:
    """Retain authenticated planes for one projection and expert, never codebooks."""

    def __init__(
        self, source: Mapping[str, Any], spec: Mapping[str, Any], expert: int,
        *, geometry: PrefixGeometry | None = None,
    ) -> None:
        self._source = source
        self._spec = spec
        self._expert = expert
        self._geometry = geometry
        self._identity: tuple[Any, ...] | None = None
        self._host_planes: list[torch.Tensor] = []
        self._device_planes: dict[torch.device, tuple[Any, list[torch.Tensor]]] = {}

    def read(
        self, depth: int, *, device: Any = None,
        sha256_device: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> PrefixSlice:
        source, spec, expert = self._source, self._spec, self._expert
        direct = getattr(source, "stream_backend", None) == "gds"
        target = torch.device(device) if device is not None else None
        get_device = getattr(source, "get_slices_to_device", None)
        if direct:
            if target is None or not callable(get_device) or not callable(sha256_device):
                raise RuntimeError("GDS prefixes require device range reads and a CUDA SHA-256 verifier.")
            if target.type != "cuda":
                raise ValueError("GDS prefixes require a CUDA target device.")
        if target is not None and target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        geometry = self._geometry
        if geometry is None:
            geometry = validate_prefix_spec(spec, source)
            self._geometry = geometry
        if type(expert) is not int or not 0 <= expert < geometry.experts:
            raise IndexError("Prefix expert index is out of range.")
        if type(depth) is not int or not 1 <= depth <= 8:
            raise ValueError("Prefix depth must be between 1 and 8.")
        fields = {
            kind: tuple((name, digests[expert]) for name, digests in zip(spec["names"][kind], spec["sha256"][kind]))
            for kind in ("planes", "books")
        }
        identity = (geometry, fields["planes"], fields["books"])
        if self._identity is not None and self._identity != identity:
            self._host_planes.clear()
            self._device_planes.clear()
        self._identity = identity
        get_slice = getattr(source, "get_slice", None)

        def fetch(kind: str, index: int) -> torch.Tensor:
            expected = ((geometry.plane_bytes,) if kind == "planes" else (geometry.groups, 1 << depth))
            expected_dtype = torch.uint8 if kind == "planes" else torch.float32
            try:
                if direct:
                    batch = get_device(fields[kind][index][0], (expert,), device=target)
                    if (not isinstance(batch, torch.Tensor) or batch.device != target or batch.dtype != expected_dtype
                            or tuple(batch.shape) != (1, *expected) or not batch.is_contiguous()):
                        raise ValueError(f"Prefix {kind} field has an invalid CUDA layout.")
                    value = batch[0].detach()
                    digest = sha256_device(value.view(torch.uint8).reshape(-1))
                    if (not isinstance(digest, torch.Tensor) or digest.device != target or digest.dtype != torch.uint8
                            or tuple(digest.shape) != (32,) or not digest.is_contiguous()):
                        raise ValueError("CUDA SHA-256 verifier must return 32 contiguous digest bytes on the target device.")
                    if bytes(digest.cpu().tolist()).hex() != fields[kind][index][1]:
                        raise ValueError(f"Prefix {kind} field is corrupt or mismatched.")
                else:
                    name = fields[kind][index][0]
                    value = get_slice(name, expert) if callable(get_slice) else source[name][expert]
                    value = torch.as_tensor(value).detach().cpu().contiguous()
                    if (tuple(value.shape) != expected or value.dtype != expected_dtype
                            or _sha(value) != fields[kind][index][1]):
                        raise ValueError(f"Prefix {kind} field is short, corrupt, or mismatched.")
                    value = value.clone()
                if kind == "planes" and geometry.elements % 8 and int(value[-1]) >> (geometry.elements % 8):
                    raise ValueError("Prefix plane has nonzero padding bits.")
                if kind == "books" and not bool(torch.isfinite(value).all()):
                    raise ValueError("Prefix codebook must be finite.")
                return value
            except Exception:
                invalidate = getattr(source, "invalidate_cache", None)
                if callable(invalidate):
                    invalidate()
                raise

        if direct:
            entry = self._device_planes.get(target)
            if entry is None or entry[0] is not sha256_device:
                self._device_planes.pop(target, None)
                cached: list[torch.Tensor] = []
            else:
                cached = entry[1]
        else:
            cached = self._host_planes
        new_planes = [fetch("planes", index) for index in range(len(cached), depth)]
        codebook = fetch("books", depth - 1)
        cached.extend(new_planes)
        if direct:
            self._device_planes[target] = (sha256_device, cached)
            return _make_validated_prefix_slice(geometry, depth, tuple(cached[:depth]), codebook)
        if target is None or target.type == "cpu":
            return _make_validated_prefix_slice(geometry, depth, tuple(cached[:depth]), codebook)
        entry = self._device_planes.get(target)
        device_planes = [] if entry is None else entry[1]
        device_planes.extend(plane.to(device=target) for plane in cached[len(device_planes):depth])
        self._device_planes[target] = (None, device_planes)
        return _make_validated_prefix_slice(geometry, depth, tuple(device_planes[:depth]), codebook.to(device=target))


def read_prefix(source: Mapping[str, Any], spec: Mapping[str, Any], expert: int, depth: int) -> PrefixSlice:
    """Read and authenticate only the requested prefix, in logical row order."""
    if getattr(source, "stream_backend", None) == "gds":
        raise RuntimeError("GDS prefixes require an authenticated CUDA device read.")
    return _ExpertPrefixReader(source, spec, expert).read(depth)


def read_prefix_device(
    source: Mapping[str, Any], spec: Mapping[str, Any], expert: int, depth: int, *,
    device: Any, sha256_device: Callable[[torch.Tensor], torch.Tensor],
) -> PrefixSlice:
    """Authenticate direct GDS ranges using a trusted device SHA-256 provider.

    The verifier takes contiguous CUDA bytes and returns the 32 digest bytes on
    the same device, in SHA-256 byte order. It must not copy payload bytes to
    the host. Only its digest and scalar validation results are read by Python.
    """
    if getattr(source, "stream_backend", None) != "gds":
        raise ValueError("Direct device prefix reads require the GDS backend.")
    return _ExpertPrefixReader(source, spec, expert).read(depth, device=device, sha256_device=sha256_device)


def decode_prefix(payload: PrefixSlice, *, device: Any = "cpu", dtype: Any = torch.float32) -> torch.Tensor:
    """Decode one independently authenticated prefix; no absent plane is zero-filled."""
    geometry, depth = payload.geometry, payload.depth
    if type(depth) is not int or not 1 <= depth <= 8 or len(payload.planes) != depth:
        raise ValueError("A prefix must contain precisely its requested planes.")
    for plane in payload.planes:
        if not isinstance(plane, torch.Tensor) or plane.dtype != torch.uint8 or tuple(plane.shape) != (geometry.plane_bytes,):
            raise ValueError("Invalid prefix plane shape or dtype.")
        if geometry.elements % 8 and int(plane[-1]) >> (geometry.elements % 8):
            raise ValueError("Prefix plane has nonzero padding bits.")
    if (not isinstance(payload.codebook, torch.Tensor) or tuple(payload.codebook.shape) != (geometry.groups, 1 << depth)
            or payload.codebook.dtype != torch.float32 or not bool(torch.isfinite(payload.codebook).all())):
        raise ValueError("Invalid prefix codebook shape, dtype, or values.")
    indices = torch.zeros(geometry.elements, dtype=torch.int64, device=device)
    shifts = torch.arange(8, dtype=torch.int64, device=device)
    for plane in payload.planes:
        bits = ((plane.to(device=device, dtype=torch.int64)[:, None] >> shifts) & 1).reshape(-1)[:geometry.elements]
        indices = (indices << 1) | bits
    book = payload.codebook.to(device=device)
    result = torch.gather(book, 1, indices.reshape(geometry.groups, geometry.group_size))
    return result.reshape(geometry.rows, geometry.columns).to(dtype=dtype)


def precision_for_route(weight: float, step: int, steps: int, *, min_depth: int = 1, max_depth: int = 8) -> int:
    """Monotone heuristic: later steps increase the weight's refinement score."""
    if not math.isfinite(float(weight)) or not 0.0 <= float(weight) <= 1.0:
        raise ValueError("Routing weight must be finite and in [0, 1].")
    if type(step) is not int or type(steps) is not int or steps < 1 or not 0 <= step < steps:
        raise ValueError("Invalid denoising step or step count.")
    if type(min_depth) is not int or type(max_depth) is not int or not 1 <= min_depth <= max_depth <= 8:
        raise ValueError("Invalid prefix depth bounds.")
    progress = 0.0 if steps == 1 else step / (steps - 1)
    score = float(weight) * (0.5 + 0.5 * progress)
    return min_depth + int(math.floor(score * (max_depth - min_depth)))


def clone_prefix_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return the immutable-format manifest data for checkpoint persistence."""
    return copy.deepcopy(dict(spec))


_STEP: ContextVar[tuple[int, int] | None] = ContextVar("mirai_bitplane_step", default=None)


@contextmanager
def bitplane_denoising_step(step: int, steps: int) -> Iterator[None]:
    precision_for_route(0.0, step, steps)
    token = _STEP.set((step, steps))
    try:
        yield
    finally:
        _STEP.reset(token)


def active_bitplane_step() -> tuple[int, int]:
    value = _STEP.get()
    if value is None:
        raise RuntimeError("Bitplane execution requires an explicit denoising step scope.")
    return value


class PagedBitplanePhysicalWeightProvider:
    """Use the packed-state tensor source as the sole file and cache owner."""

    name = PAGED_BITPLANE_PROVIDER_NAME
    ragged_intermediate_widths = False

    def __init__(self, context: PhysicalWeightProviderContext) -> None:
        spec = context.spec
        if spec.get("name") != self.name or spec.get("schema_version") != PREFIX_SCHEMA_VERSION:
            raise ValueError("Invalid paged bitplane provider version.")
        if not _is_sha256_fingerprint(spec.get("source_fingerprint")):
            raise ValueError("Paged bitplane source fingerprint is required.")
        projections = spec.get("projections")
        if not isinstance(projections, Mapping) or set(projections) != {"w1", "w2", "w3"}:
            raise ValueError("Paged bitplane provider requires w1, w2, and w3 projections.")
        self.num_experts = int(context.num_experts)
        self._spec = copy.deepcopy(dict(spec))
        self._source = context.tensors
        self._shapes = {str(k): tuple(int(v) for v in shape) for k, shape in context.shapes.items()}
        if set(self._shapes) != {"w1", "w2", "w3"} or len(self._shapes["w1"]) != 3:
            raise ValueError("Paged bitplane requires canonical gated-expert shapes.")
        experts, intermediate, hidden = self._shapes["w1"]
        if self._shapes["w3"] != (experts, intermediate, hidden) or self._shapes["w2"] != (experts, hidden, intermediate):
            raise ValueError("Paged bitplane gated-expert dimensions do not match.")
        self._geometries = {}
        for key in ("w1", "w2", "w3"):
            geometry = validate_prefix_spec(projections[key], self._source)
            if self._shapes.get(key) != (geometry.experts, geometry.rows, geometry.columns) or geometry.experts != self.num_experts:
                raise ValueError(f"Paged bitplane projection {key!r} does not match the expert topology.")
            self._geometries[key] = geometry

    def expert_weight_shape(self, key: str) -> tuple[int, ...]:
        return self._shapes[str(key)]

    @property
    def requires_device_read(self) -> bool:
        return getattr(self._source, "stream_backend", None) == "gds"

    def projection_geometry(self, key: str) -> PrefixGeometry:
        return self._geometries[str(key)]

    def _reader(self, key: str, expert: int) -> _ExpertPrefixReader:
        key = str(key)
        return _ExpertPrefixReader(self._source, self._spec["projections"][key], expert, geometry=self._geometries[key])

    def read(
        self, key: str, expert: int, depth: int, *, device: Any = None,
        sha256_device: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> PrefixSlice:
        if self.requires_device_read:
            if device is None or not callable(sha256_device):
                raise RuntimeError("GDS prefixes require a CUDA target and device SHA-256 verifier.")
        return self._reader(key, expert).read(depth, device=device, sha256_device=sha256_device)

    def materialize_expert(self, key: str, expert_index: int, *, dtype: Any, device: Any) -> Any:
        raise RuntimeError("Paged bitplane weights require a route-specific precision request.")

    def packed_tensor_names(self) -> frozenset[str]:
        return frozenset(
            name for spec in self._spec["projections"].values()
            for kind in ("planes", "books") for name in spec["names"][kind]
        )

    def manifest_spec(self) -> Mapping[str, Any]:
        return copy.deepcopy(self._spec)

    def packed_tensors(self) -> Mapping[str, Any]:
        return {name: self._source[name] for name in self.packed_tensor_names()}


@register_physical_weight_provider(PAGED_BITPLANE_PROVIDER_NAME)
def _build_paged_bitplane_provider(context: PhysicalWeightProviderContext) -> PagedBitplanePhysicalWeightProvider:
    return PagedBitplanePhysicalWeightProvider(context)


def _is_sha256_fingerprint(value: Any) -> bool:
    return (isinstance(value, str) and value.startswith("sha256:") and len(value) == 71
            and all(c in "0123456789abcdef" for c in value[7:]))


def transform_packed_state_paged_bitplane(
    tensors: Mapping[str, Any], manifest: Mapping[str, Any], *, group_size: int,
    source_fingerprint: str, iterations: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert native packed grouped experts into versioned prefix fields."""
    from mirai.core.models.compressed_weights.artifact_source import load_grouped_expert_source

    if type(group_size) is not int or type(iterations) is not int or not 1 <= iterations <= 64:
        raise ValueError("Paged bitplane group size and bounded iterations must be integers.")
    if manifest.get("format") != "mirai.compressed_weights.packed_state" or int(manifest.get("schema_version", 0)) not in {1, 2, 3, 4, 5, 6}:
        raise ValueError("Paged bitplane conversion requires a supported native packed state.")
    if not _is_sha256_fingerprint(source_fingerprint):
        raise ValueError("Paged bitplane conversion requires a SHA-256 source fingerprint.")
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping) or not modules:
        raise ValueError("Packed-state modules are required.")
    output = dict(tensors)
    result = copy.deepcopy(dict(manifest))
    old_names: set[str] = set()
    changed = False
    for module_name, raw in result["modules"].items():
        if not isinstance(raw, dict):
            raise ValueError("Packed-state modules must be objects.")
        if raw.get("kind") != "grouped_experts":
            if str(raw.get("quant_format", "int8")) != "int8":
                raise ValueError("Non-expert packed modules must use INT8 for paged bitplane runtime.")
            continue
        if "physical_weight_provider" in raw:
            raise ValueError("Cannot convert an already transformed physical expert provider.")
        if ("logical_to_physical" in raw or "expert_deletion" in raw
                or int(raw.get("logical_num_experts", raw.get("num_experts", 0))) != int(raw.get("num_experts", 0))):
            raise ValueError("Paged bitplane conversion does not support expert deletion or logical aliases.")
        shapes, source_names = raw.get("shapes"), raw.get("tensors")
        if not isinstance(shapes, Mapping) or not isinstance(source_names, Mapping):
            raise ValueError("Packed grouped expert source is incomplete.")
        for key in ("w1", "w2", "w3"):
            shape = shapes.get(key)
            if not isinstance(shape, (tuple, list)) or len(shape) != 3:
                raise ValueError("Invalid grouped expert source shape.")
            geometry = PrefixGeometry(*(int(v) for v in shape), int(group_size))
            if geometry.experts * geometry.elements * 4 > _MAX_DENSE_BUILD_BYTES:
                raise ValueError("Prefix construction exceeds the dense working-set limit.")
        source = load_grouped_expert_source(raw, tensors)
        projections: dict[str, Any] = {}
        for key in ("w1", "w2", "w3"):
            dense = torch.stack([
                source._dequantize_expert(key, expert, dtype=torch.float32, device=torch.device("cpu"))
                for expert in range(int(raw["num_experts"]))
            ])
            projection_spec, fields = pack_prefix_weights(
                dense, group_size=group_size, prefix=f"{module_name}.paged_bitplane.{key}", iterations=iterations,
            )
            if set(fields) & set(output):
                raise ValueError("Paged bitplane tensor names collide with the source artifact.")
            output.update(fields)
            projections[key] = projection_spec
        old_names.update(str(value) for value in source_names.values())
        rotations = raw.get("rotations")
        if isinstance(rotations, Mapping):
            old_names.update(str(value) for value in rotations.values())
        raw["physical_weight_provider"] = {
            "name": PAGED_BITPLANE_PROVIDER_NAME, "schema_version": PREFIX_SCHEMA_VERSION,
            "source_fingerprint": source_fingerprint, "projections": projections,
        }
        raw["tensors"] = {}
        raw["quant_format"] = "int8"
        for key in ("rotations", "nvfp4_scale_rule", "nf4_meta", "microscaling_meta", "blockwise_fp8_meta", "gguf_meta", "w4a8_metadata"):
            raw.pop(key, None)
        changed = True
    if not changed:
        raise ValueError("Packed state contains no grouped experts.")
    referenced: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            for child in value.values():
                collect(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                collect(child)
        elif isinstance(value, str) and value in output:
            referenced.add(value)

    collect(result)
    for name in old_names - referenced:
        output.pop(name, None)
    result["schema_version"] = max(4, int(result["schema_version"]))
    result["quant_formats"] = sorted({str(raw.get("quant_format", "int8")) for raw in result["modules"].values()})
    return output, result
