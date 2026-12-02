"""Packed SHq expert weights with optional calibrated Prism rotation.

Original-basis materialization remains available for physical-weight consumers;
the opt-in activation path decodes the stored transformed-basis weights directly.

Sources: https://arxiv.org/abs/2611.02966 and https://arxiv.org/abs/2609.32429
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from mirai.core.models.compressed_weights.quantization.shq_prism_int8mx import (
    PrismRotation,
    SHQArtifact,
    prism_rotate,
    shq_dequantize,
    shq_quantize,
)
from mirai.core.moe.storage.physical_weights import (
    PhysicalWeightProviderContext,
    register_physical_weight_provider,
)


SHQ_PRISM_PROVIDER_NAME = "shq_prism"
SHQ_PRISM_SCHEMA_VERSION = 1
SHQ_PRISM_ACTIVATION_SCHEMA_VERSION = 2
_PROJECTIONS = ("w1", "w2", "w3")


def _fingerprint(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:])
    )


@dataclass(frozen=True)
class PrismCalibration:
    """Rotation evidence bound to a source artifact and a calibration file."""

    source_fingerprint: str
    calibration_fingerprint: str
    rotations: Mapping[str, Mapping[str, PrismRotation]]


def _metadata(tensors: Mapping[str, Any], name: str) -> tuple[tuple[int, ...], str]:
    read = getattr(tensors, "tensor_shape_dtype", None)
    if callable(read):
        shape, dtype = read(name)
        return tuple(shape), str(dtype)
    value = tensors[name]
    if not isinstance(value, torch.Tensor) or value.requires_grad:
        raise ValueError(f"SHq tensor {name!r} must be a frozen tensor.")
    return tuple(value.shape), str(value.dtype)


class SHQPrismPhysicalWeightProvider:
    """Reconstruct one immutable expert matrix from versioned packed tensors."""

    name = SHQ_PRISM_PROVIDER_NAME

    def __init__(self, context: PhysicalWeightProviderContext) -> None:
        spec = context.spec
        version = spec.get("schema_version")
        fields = {"name", "schema_version", "bits", "projections", "source_fingerprint", "calibration_fingerprint"}
        if version == SHQ_PRISM_ACTIVATION_SCHEMA_VERSION:
            fields.add("activation_quantization")
        if (set(spec) != fields or spec.get("name") != self.name or type(version) is not int
                or version not in {SHQ_PRISM_SCHEMA_VERSION, SHQ_PRISM_ACTIVATION_SCHEMA_VERSION}
                or (version == SHQ_PRISM_ACTIVATION_SCHEMA_VERSION
                    and spec.get("activation_quantization") != "affine_int4")):
            raise ValueError("Unsupported SHq/Prism provider descriptor.")
        self._activation_int4 = version == SHQ_PRISM_ACTIVATION_SCHEMA_VERSION
        if (not _fingerprint(spec["source_fingerprint"])
                or (spec["calibration_fingerprint"] is not None and not _fingerprint(spec["calibration_fingerprint"]))):
            raise ValueError("Invalid SHq/Prism provider lineage.")
        bits = spec["bits"]
        if type(bits) is not int or not 2 <= bits <= 6:
            raise ValueError("SHq bit width must be an integer from 2 through 6.")
        self.bits = bits
        self.num_experts = int(context.num_experts)
        if not 0 < self.num_experts <= 65536:
            raise ValueError("SHq/Prism requires a bounded positive expert count.")
        self._spec = copy.deepcopy(dict(spec))
        self._tensors = context.tensors
        self._shapes = {str(key): tuple(int(v) for v in shape) for key, shape in context.shapes.items()}
        if (set(self._shapes) != set(_PROJECTIONS)
                or any(len(shape) != 3 or shape[0] != self.num_experts or min(shape) < 1
                       for shape in self._shapes.values())):
            raise ValueError("SHq/Prism projection shapes are invalid.")
        w1, w2, w3 = (self._shapes[key] for key in _PROJECTIONS)
        if w1 != w3 or w1[1:] != (w2[2], w2[1]):
            raise ValueError("SHq/Prism projections do not match gated MLP topology.")
        projections = spec["projections"]
        if not isinstance(projections, Mapping) or set(projections) != set(_PROJECTIONS):
            raise ValueError("SHq/Prism requires exactly three projection descriptors.")
        self._projections: dict[str, Mapping[str, Any]] = {}
        names: set[str] = set()
        for key in _PROJECTIONS:
            raw = projections[key]
            if not isinstance(raw, Mapping) or set(raw) != {"indices", "scales", "lut", "multipliers", "rotation"}:
                raise ValueError(f"Invalid SHq/Prism projection descriptor {key!r}.")
            rows, columns = self._shapes[key][1:]
            blocks = (columns + 15) // 16
            expected = {
                "indices": ((self.num_experts, rows, blocks, 2 * bits), {"torch.uint8", "U8"}),
                "scales": ((self.num_experts, rows, blocks), {"torch.uint8", "U8"}),
                "lut": ((1 << bits,), {"torch.uint8", "U8"}),
                "multipliers": ((self.num_experts,), {"torch.float64", "F64"}),
            }
            rotation = raw["rotation"]
            if rotation is not None:
                if (not isinstance(rotation, Mapping) or set(rotation) != {"w", "y", "group_size"}
                        or type(rotation["group_size"]) is not int):
                    raise ValueError("Invalid Prism rotation descriptor.")
                group = rotation["group_size"]
                if group < 1 or group & (group - 1) or columns % group:
                    raise ValueError("Prism group size must be a power of two dividing input width.")
                for field in ("w", "y"):
                    name = rotation[field]
                    if not isinstance(name, str) or not name or name in names or name not in context.tensors:
                        raise ValueError("Prism factor tensor names must be distinct and present.")
                    shape, dtype = _metadata(context.tensors, name)
                    if (len(shape) != 2 or shape[0] != columns or shape[1] > columns // group
                            or dtype not in {"torch.float32", "torch.float64", "F32", "F64"}):
                        raise ValueError("Prism factor shape or dtype is invalid.")
                    names.add(name)
                w, y = (context.tensors[rotation[field]] for field in ("w", "y"))
                PrismRotation(w, y, group).validate()
            for field, (shape, dtypes) in expected.items():
                name = raw[field]
                if not isinstance(name, str) or not name or name in names or name not in context.tensors:
                    raise ValueError("SHq tensor names must be distinct and present.")
                actual_shape, dtype = _metadata(context.tensors, name)
                if actual_shape != shape or dtype not in dtypes:
                    raise ValueError(f"SHq tensor {name!r} has an invalid shape or dtype.")
                names.add(name)
            self._projections[key] = self._spec["projections"][key]
        self._names = frozenset(names)
        rotated = [self._projections[key]["rotation"] is not None for key in _PROJECTIONS]
        if (any(rotated) != (spec["calibration_fingerprint"] is not None)) or (any(rotated) and not all(rotated)):
            raise ValueError("SHq/Prism rotation and calibration lineage mismatch.")
        if self.activation_int4 and not all(rotated):
            raise ValueError("Prism activation INT4 requires calibrated rotations for every projection.")

    @property
    def activation_int4(self) -> bool:
        return self._activation_int4

    def expert_weight_shape(self, key: str) -> tuple[int, ...]:
        return self._shapes[str(key)]

    def packed_tensor_names(self) -> frozenset[str]:
        return self._names

    def packed_tensors(self) -> Mapping[str, Any]:
        return {name: self._tensors[name] for name in self._names}

    def manifest_spec(self) -> Mapping[str, Any]:
        return copy.deepcopy(self._spec)

    def weight_guard(self, key: str) -> tuple[tuple[int, int, int], ...]:
        """Capture resident packed tensor identities and mutation versions."""
        raw = self._projections[str(key)]
        names = [raw[field] for field in ("indices", "scales", "lut", "multipliers")]
        if raw["rotation"] is not None:
            names.extend(raw["rotation"][field] for field in ("w", "y"))
        cached = getattr(self._tensors, "cached_tensor", None)
        if not callable(cached) and callable(getattr(self._tensors, "get_slice", None)):
            raise RuntimeError("SHq/Prism training requires preloaded packed tensors.")
        values = [cached(name) if callable(cached) else self._tensors[name] for name in names]
        if any(not isinstance(value, torch.Tensor) or value.requires_grad for value in values):
            raise RuntimeError("SHq/Prism training requires frozen preloaded packed tensors.")
        if any(value.is_inference() for value in values):
            raise RuntimeError("SHq/Prism training requires versioned non-inference packed tensors.")
        return tuple((id(value), value.data_ptr(), value._version) for value in values)

    def _slice(self, name: str, expert: int) -> torch.Tensor:
        get_slice = getattr(self._tensors, "get_slice", None)
        return get_slice(name, expert) if callable(get_slice) else self._tensors[name][expert]

    def prism_rotation(self, key: str, *, device: Any) -> PrismRotation:
        rotation = self._projections[str(key)]["rotation"]
        if rotation is None:
            raise ValueError("Prism activation INT4 requires a calibrated rotation.")
        return PrismRotation(
            self._tensors[rotation["w"]].to(device=device),
            self._tensors[rotation["y"]].to(device=device), rotation["group_size"],
        )

    def _materialize_expert(self, key: str, expert_index: int, *, dtype: Any, device: Any,
                            original_basis: bool) -> torch.Tensor:
        key = str(key)
        if key not in self._projections:
            raise KeyError(f"Unknown SHq/Prism projection {key!r}.")
        expert = int(expert_index)
        if expert < 0 or expert >= self.num_experts:
            raise IndexError("SHq/Prism expert index is out of range.")
        if dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValueError("SHq/Prism materialization requires a floating output dtype.")
        raw = self._projections[key]
        with torch.no_grad():
            payload = SHQArtifact(
                self._slice(raw["indices"], expert).to(device=device),
                self._slice(raw["scales"], expert).to(device=device),
                self._tensors[raw["lut"]].to(device=device),
                self._slice(raw["multipliers"], expert).to(device=device),
                self._shapes[key][1:], self.bits,
            )
            # Keep reconstruction in float64 until the requested output cast.
            weight = shq_dequantize(payload, dtype=torch.float64)
            if original_basis and raw["rotation"] is not None:
                weight = prism_rotate(weight, self.prism_rotation(key, device=device), inverse=True)
            return weight.to(dtype=dtype).detach()

    def materialize_expert(self, key: str, expert_index: int, *, dtype: Any, device: Any) -> torch.Tensor:
        return self._materialize_expert(key, expert_index, dtype=dtype, device=device, original_basis=True)

    def materialize_rotated_expert(self, key: str, expert_index: int, *, dtype: Any, device: Any) -> torch.Tensor:
        return self._materialize_expert(key, expert_index, dtype=dtype, device=device, original_basis=False)


@register_physical_weight_provider(SHQ_PRISM_PROVIDER_NAME)
def _build_shq_prism(context: PhysicalWeightProviderContext) -> SHQPrismPhysicalWeightProvider:
    return SHQPrismPhysicalWeightProvider(context)


def transform_packed_state_shq_prism(
    tensors: Mapping[str, Any], manifest: Mapping[str, Any], *, source_fingerprint: str,
    bits: int = 4, alpha: float = 1.75, offset: float = -0.1875, placement: float = 1.0,
    calibration: PrismCalibration | None = None, activation_int4: bool = False, max_artifact_bytes: int,
    max_projection_elements: int, allow_noncompressing: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Quantize one expert projection at a time without mutating the source."""
    from mirai.core.models.compressed_weights.artifact_source import load_grouped_expert_source

    if manifest.get("format") != "mirai.compressed_weights.packed_state" or manifest.get("schema_version") not in {1, 2, 3}:
        raise ValueError("SHq/Prism requires a schema-v1/v2/v3 packed source.")
    if not _fingerprint(source_fingerprint):
        raise ValueError("SHq/Prism requires a lowercase SHA-256 source fingerprint.")
    if type(activation_int4) is not bool or (activation_int4 and calibration is None):
        raise ValueError("Prism activation INT4 requires explicit calibrated rotations.")
    if (type(bits) is not int or not 2 <= bits <= 6 or not math.isfinite(alpha)
            or not 0 < alpha <= 20 or not math.isfinite(offset) or offset > 0
            or not any(math.isclose(placement, 2 ** (i / 4), rel_tol=1e-7) for i in range(4))):
        raise ValueError("Invalid SHq grid parameters.")
    if (type(max_artifact_bytes) is not int or max_artifact_bytes < 1
            or type(max_projection_elements) is not int or max_projection_elements < 1):
        raise ValueError("SHq/Prism requires positive integer artifact and projection bounds.")
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping):
        raise ValueError("SHq/Prism source requires a modules map.")
    grouped = {str(name): spec for name, spec in modules.items()
               if isinstance(spec, Mapping) and spec.get("kind") == "grouped_experts"}
    if not grouped:
        raise ValueError("SHq/Prism requires grouped expert modules.")
    if calibration is not None:
        if (not isinstance(calibration, PrismCalibration)
                or calibration.source_fingerprint != source_fingerprint
                or not _fingerprint(calibration.calibration_fingerprint)
                or set(calibration.rotations) != set(grouped)):
            raise ValueError("Prism calibration lineage or module coverage mismatch.")

    owned: set[str] = set()
    for spec in modules.values():
        if (not isinstance(spec, Mapping) or spec.get("kind") not in {"linear", "grouped_experts"}
                or (spec.get("quant_format") or "int8") != "int8"):
            raise ValueError("SHq/Prism requires an entirely INT8 packed source.")
        tensor_map = spec.get("tensors", {}) if isinstance(spec, Mapping) else None
        if not isinstance(tensor_map, Mapping):
            raise ValueError("Packed source tensor maps must be objects.")
        values = list(tensor_map.values())
        if (any(not isinstance(value, str) or not value or value not in tensors for value in values)
                or len(set(values)) != len(values) or owned.intersection(values)):
            raise ValueError("SHq/Prism requires present, unshared source tensors.")
        owned.update(values)
    residual = manifest.get("residual_tensors", {})
    if not isinstance(residual, Mapping) or owned.intersection(residual.values()):
        raise ValueError("SHq/Prism cannot transform tensors shared with residual state.")

    expected_bytes = 0
    module_bytes: dict[str, int] = {}
    for name, spec in grouped.items():
        experts = spec.get("num_experts")
        shapes = spec.get("shapes")
        if (spec.get("quant_format", "int8") != "int8" or "physical_weight_provider" in spec
                or "logical_to_physical" in spec or spec.get("rotations") or spec.get("expert_deletion")
                or type(experts) is not int or not 0 < experts <= 65536
                or int(spec.get("logical_num_experts", experts)) != experts
                or not isinstance(shapes, Mapping) or set(shapes) != set(_PROJECTIONS)):
            raise ValueError("SHq/Prism requires ordinary unaliased INT8 packed experts.")
        parsed = {}
        for key in _PROJECTIONS:
            shape = shapes[key]
            if (not isinstance(shape, (tuple, list)) or len(shape) != 3
                    or any(type(value) is not int or value < 1 for value in shape) or shape[0] != experts):
                raise ValueError(f"Invalid SHq/Prism projection shape for {name}.{key}.")
            parsed[key] = tuple(shape)
        if parsed["w1"] != parsed["w3"] or parsed["w1"][1:] != (parsed["w2"][2], parsed["w2"][1]):
            raise ValueError("SHq/Prism source does not match gated MLP topology.")
        rotations = calibration.rotations[name] if calibration is not None else None
        if rotations is not None and (not isinstance(rotations, Mapping) or set(rotations) != set(_PROJECTIONS)):
            raise ValueError("Prism calibration must cover every projection.")
        current_bytes = 0
        for key, (_, rows, columns) in parsed.items():
            if rows * columns > max_projection_elements:
                raise MemoryError("SHq/Prism projection exceeds the configured element bound.")
            blocks = (columns + 15) // 16
            current_bytes += experts * rows * blocks * (2 * bits + 1) + (1 << bits) + experts * 8
            if rotations is not None:
                rotation = rotations[key]
                if not isinstance(rotation, PrismRotation) or type(rotation.group_size) is not int:
                    raise ValueError("Prism calibration must contain typed rotations.")
                rotation.validate()
                if rotation.w.shape[0] != columns or rotation.w.device.type != "cpu" or rotation.w.dtype not in {torch.float32, torch.float64}:
                    raise ValueError("Prism factors must be CPU float32/float64 and match input width.")
                current_bytes += (rotation.w.numel() + rotation.y.numel()) * rotation.w.element_size()
        source_bytes = sum(tensors[value].numel() * tensors[value].element_size() for value in spec["tensors"].values())
        if not allow_noncompressing and current_bytes >= source_bytes:
            raise ValueError(f"SHq/Prism output for {name!r} is not smaller than its source.")
        expected_bytes += current_bytes
        module_bytes[name] = current_bytes
    if expected_bytes > max_artifact_bytes:
        raise MemoryError("SHq/Prism payload exceeds the configured byte bound.")

    result = dict(tensors)
    output = copy.deepcopy(dict(manifest))
    output["schema_version"] = 4
    for spec in output["modules"].values():
        spec["quant_format"] = "int8"
    reports = {}
    for name, spec in grouped.items():
        source = load_grouped_expert_source(spec, tensors)
        source_keys = set(spec["tensors"].values())
        source_bytes = sum(tensors[value].numel() * tensors[value].element_size() for value in source_keys)
        projected = {}
        for key in _PROJECTIONS:
            experts, rows, columns = spec["shapes"][key]
            blocks = (columns + 15) // 16
            prefix = f"{name + '.' if name else ''}shq_prism.{key}"
            field_names = {field: f"{prefix}.{field}" for field in ("indices", "scales", "lut", "multipliers")}
            rotation = calibration.rotations[name][key] if calibration is not None else None
            rotation_spec = None
            if rotation is not None:
                rotation_spec = {"w": f"{prefix}.rotation_w", "y": f"{prefix}.rotation_y", "group_size": rotation.group_size}
            all_new = list(field_names.values()) + ([] if rotation_spec is None else [rotation_spec["w"], rotation_spec["y"]])
            if any(field in result for field in all_new):
                raise ValueError("SHq/Prism output tensor collides with source tensors.")
            indices = torch.empty((experts, rows, blocks, 2 * bits), dtype=torch.uint8)
            scales = torch.empty((experts, rows, blocks), dtype=torch.uint8)
            multipliers = torch.empty((experts,), dtype=torch.float64)
            lut = None
            for expert in range(experts):
                with torch.no_grad():
                    dense = source._dequantize_expert(key, expert, dtype=torch.float32, device=torch.device("cpu"))
                    if rotation is not None:
                        dense = prism_rotate(dense, rotation)
                    artifact = shq_quantize(dense, bits=bits, alpha=alpha, offset=offset, placement=placement)
                    indices[expert].copy_(artifact.indices)
                    scales[expert].copy_(artifact.scales)
                    multipliers[expert].copy_(artifact.multiplier)
                    if lut is None:
                        lut = artifact.lut.clone()
                    elif not torch.equal(lut, artifact.lut):
                        raise ValueError("SHq experts produced inconsistent lookup tables.")
            result.update({field_names["indices"]: indices, field_names["scales"]: scales,
                           field_names["lut"]: lut, field_names["multipliers"]: multipliers})
            if rotation_spec is not None:
                result[rotation_spec["w"]] = rotation.w.detach().clone().contiguous()
                result[rotation_spec["y"]] = rotation.y.detach().clone().contiguous()
            projected[key] = {**field_names, "rotation": rotation_spec}
        for key in source_keys:
            del result[key]
        provider_spec = {"name": SHQ_PRISM_PROVIDER_NAME,
                         "schema_version": SHQ_PRISM_ACTIVATION_SCHEMA_VERSION if activation_int4 else SHQ_PRISM_SCHEMA_VERSION,
                         "bits": bits, "projections": projected, "source_fingerprint": source_fingerprint,
                         "calibration_fingerprint": None if calibration is None else calibration.calibration_fingerprint}
        if activation_int4:
            provider_spec["activation_quantization"] = "affine_int4"
        target = output["modules"][name]
        target["physical_weight_provider"] = provider_spec
        target["tensors"] = {value: value for value in SHQPrismPhysicalWeightProvider(
            PhysicalWeightProviderContext(name, spec["num_experts"], spec["shapes"], provider_spec, result)
        ).packed_tensor_names()}
        target["group_sizes"] = {}
        target["expert_weight_access"] = "active_dequant"
        target["expert_dequant_chunk_size"] = 1
        reports[name] = {"source_bytes": source_bytes, "packed_bytes": module_bytes[name]}
    output["physical_weight_providers"] = [SHQ_PRISM_PROVIDER_NAME]
    output["shq_prism_transform"] = {
        "format": "mirai.moe.shq_prism_transform", "schema_version": 2 if activation_int4 else 1,
        "source_fingerprint": source_fingerprint,
        "calibration_fingerprint": None if calibration is None else calibration.calibration_fingerprint,
        "bits": bits, "alpha": alpha, "offset": offset, "placement": placement,
    }
    if activation_int4:
        output["shq_prism_transform"]["activation_quantization"] = "affine_int4"
    return result, output, {"modules": reports, "packed_bytes": expected_bytes}


__all__ = ["PrismCalibration", "SHQPrismPhysicalWeightProvider", "SHQ_PRISM_PROVIDER_NAME",
           "transform_packed_state_shq_prism"]
