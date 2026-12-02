"""Offline preparation of shared NVFP4 weights for SharQ execution.

SharQ quantizes each 32-value weight block once and duplicates its scale for
the dense 16-value view: https://github.com/actypedef/SharQ/blob/main/kernels/src/shared_weight_nvfp4.cu
This reference converts an already quantized Mirai checkpoint, so its input is
the decoded checkpoint rather than the original BF16 weight.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from .microscaling_quant import (
    MicroscalingMeta,
    _decode_e4m3,
    _encode_e2m1,
    _encode_e4m3,
    _pack_nibbles,
    dequantize_microscaling,
)
from .sharq_fp4 import sharq_weight_scale_views
from .sm120_grouped_fp4 import GroupedFP4Payload

_PROJECTIONS = ("w1", "w2", "w3")
_MARKER = "sharq_shared_nvfp4"
_FORMAT = "mirai.moe.sharq_shared_nvfp4"
_ALGORITHM = "q32_rne"


@dataclass(frozen=True)
class SharQSharedWeightSpec:
    """Versioned lineage for a canonical payload with shared q32 scales."""

    source_fingerprint: str
    projection_fingerprints: Mapping[str, str]

    def manifest_spec(self) -> dict[str, Any]:
        if not _fingerprint(self.source_fingerprint):
            raise ValueError("SharQ source fingerprint must be a lowercase SHA-256 digest.")
        if (not isinstance(self.projection_fingerprints, Mapping)
                or set(self.projection_fingerprints) != set(_PROJECTIONS)
                or any(not _fingerprint(value) for value in self.projection_fingerprints.values())):
            raise ValueError("SharQ projection fingerprints must be lowercase SHA-256 digests.")
        return {"format": _FORMAT, "schema_version": 1,
                "algorithm": _ALGORITHM, "source_fingerprint": self.source_fingerprint,
                "projection_fingerprints": dict(self.projection_fingerprints)}

    @classmethod
    def from_manifest(cls, raw: Any) -> "SharQSharedWeightSpec":
        if (not isinstance(raw, Mapping)
                or set(raw) != {"format", "schema_version", "algorithm", "source_fingerprint", "projection_fingerprints"}
                or raw["format"] != _FORMAT or type(raw["schema_version"]) is not int
                or raw["schema_version"] != 1 or raw["algorithm"] != _ALGORITHM):
            raise ValueError("Invalid SharQ shared-weight descriptor.")
        spec = cls(raw["source_fingerprint"], raw["projection_fingerprints"])
        spec.manifest_spec()
        return spec


def _fingerprint(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None


def _projection_fingerprint(payload: GroupedFP4Payload) -> str:
    """Hash canonical bytes in bounded chunks, including tensor shapes/dtypes."""
    digest = hashlib.sha256()
    for label, value in (("codes", payload.codes), ("scales", payload.scales),
                         ("global_scales", payload.global_scales)):
        if not value.is_contiguous():
            raise ValueError("SharQ canonical payload tensors must be contiguous.")
        digest.update((label + ":" + str(value.dtype) + ":" + repr(tuple(value.shape)) + "\0").encode("ascii"))
        raw = value.detach().view(torch.uint8).reshape(-1)
        for start in range(0, raw.numel(), 1024 * 1024):
            digest.update(raw[start:start + 1024 * 1024].to(device="cpu").numpy().tobytes())
    return "sha256:" + digest.hexdigest()


def quantize_sharq_shared_weight(weight: torch.Tensor, *, max_elements: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MicroscalingMeta]:
    """Encode one CPU [N,K] matrix using a q32 scale and one FP4 body.

    Scales use E4M3 round-to-nearest-even, with the upstream minimum of 2^-9.
    The per-matrix FP32 multiplier follows Mirai's standard NVFP4 convention.
    Both logical scale views address the same canonical 16-channel scale bytes.
    """
    if type(max_elements) is not int or max_elements < 1:
        raise ValueError("SharQ conversion requires a positive element bound.")
    if (not isinstance(weight, torch.Tensor) or weight.device.type != "cpu"
            or weight.ndim != 2 or not weight.is_floating_point()
            or any(int(v) <= 0 for v in weight.shape) or int(weight.shape[1]) % 32):
        raise ValueError("SharQ conversion requires a CPU floating [N,K] matrix with K divisible by 32.")
    if weight.numel() > max_elements:
        raise MemoryError("SharQ projection exceeds the configured element bound.")
    values = weight.detach().to(dtype=torch.float32).reshape(-1, 32)
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("SharQ conversion requires finite weights.")
    global_scale = (values.abs().amax() / (448.0 * 6.0)).clamp(min=1e-30)
    maxima = values.abs().amax(dim=-1)
    local = ((maxima / 6.0) / global_scale).clamp(min=2.0 ** -9, max=448.0)
    scale32 = _encode_e4m3(local)
    decoded_scale = _decode_e4m3(scale32) * global_scale
    codes = _encode_e2m1(values / decoded_scale.unsqueeze(-1))
    packed = _pack_nibbles(codes).reshape(-1, 8)
    dense_scales = scale32.repeat_interleave(2)
    meta = MicroscalingMeta("nvfp4", 16, tuple(int(v) for v in weight.shape), 0)
    return packed, dense_scales, global_scale, meta


def validate_sharq_shared_manifest(manifest: Mapping[str, Any], *, expected_source_fingerprint: str | None = None) -> None:
    """Validate complete, consistent lineage when any grouped module declares it."""
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping):
        raise ValueError("SharQ shared-weight manifest requires a modules map.")
    if any(isinstance(spec, Mapping) and _MARKER in spec and spec.get("kind") != "grouped_experts"
           for spec in modules.values()):
        raise ValueError("SharQ shared-weight descriptors require grouped experts.")
    grouped = [spec for spec in modules.values()
               if isinstance(spec, Mapping) and spec.get("kind") == "grouped_experts"]
    marked = [spec for spec in grouped if _MARKER in spec]
    if not marked:
        if expected_source_fingerprint is not None:
            raise ValueError("SharQ shared-weight lineage is missing.")
        return
    if len(marked) != len(grouped):
        raise ValueError("SharQ shared-weight lineage must cover every grouped module.")
    descriptors = [SharQSharedWeightSpec.from_manifest(spec[_MARKER]) for spec in marked]
    if any(value.source_fingerprint != descriptors[0].source_fingerprint for value in descriptors[1:]):
        raise ValueError("SharQ shared-weight modules have mismatched lineage.")
    if expected_source_fingerprint is not None and descriptors[0].source_fingerprint != expected_source_fingerprint:
        raise ValueError("SharQ shared-weight source fingerprint mismatch.")
    owned: set[str] = set()
    for spec in marked:
        if (spec.get("quant_format") != "nvfp4" or spec.get("nvfp4_scale_rule", "standard") != "standard"
                or spec.get("logical_num_experts", spec.get("num_experts")) != spec.get("num_experts")
                or any(name in spec for name in ("physical_weight_provider", "logical_to_physical", "expert_deletion", "rotations"))):
            raise ValueError("SharQ shared weights require unaliased standard NVFP4 experts.")
        names = spec.get("tensors")
        if not isinstance(names, Mapping):
            raise ValueError("SharQ shared weights require tensor maps.")
        values = list(names.values())
        if (any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values) or owned.intersection(values)):
            raise ValueError("SharQ shared-weight tensors cannot be aliased.")
        owned.update(values)
    residual = manifest.get("residual_tensors", {})
    if (not isinstance(residual, Mapping)
            or any(not isinstance(value, str) or not value for value in residual.values())
            or owned.intersection(residual.values())):
        raise ValueError("SharQ shared-weight tensors cannot alias residual state.")


def validate_sharq_shared_module(spec: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> None:
    """Validate all three marked projections and their exact scale views."""
    from ..packed.packed_contract import _microscaling_meta_from_spec

    descriptor = SharQSharedWeightSpec.from_manifest(spec.get(_MARKER))
    shapes, names, metadata = spec.get("shapes"), spec.get("tensors"), spec.get("microscaling_meta")
    if not isinstance(shapes, Mapping) or not isinstance(names, Mapping) or not isinstance(metadata, Mapping):
        raise ValueError("SharQ shared weights require projection metadata and tensors.")
    experts = spec.get("num_experts")
    if type(experts) is not int or experts < 1:
        raise ValueError("SharQ shared weights require a positive expert count.")
    parsed = {}
    for key in _PROJECTIONS:
        shape = shapes.get(key)
        if (not isinstance(shape, (tuple, list)) or len(shape) != 3
                or any(type(value) is not int or value < 1 for value in shape)
                or shape[0] != experts or shape[2] % 32):
            raise ValueError("SharQ shared weights require row-aligned expert projections.")
        parsed[key] = tuple(shape)
        required = [names.get(f"{key}_mx{suffix}") for suffix in ("", "_scale", "_global")]
        if any(not isinstance(name, str) or name not in tensors for name in required) or len(set(required)) != 3:
            raise ValueError("SharQ shared projection tensors are missing or aliased.")
        meta = _microscaling_meta_from_spec({"microscaling_meta": metadata.get(key)})
        if meta.shape != tuple(shape[1:]) or meta.padding != 0:
            raise ValueError("SharQ shared projection metadata does not match its shape.")
        payload = GroupedFP4Payload(*(tensors[name] for name in required), meta)
        if payload.codes.shape[0] != experts:
            raise ValueError("SharQ shared payload does not match its expert count.")
        sharq_weight_scale_views(payload)
        if _projection_fingerprint(payload) != descriptor.projection_fingerprints[key]:
            raise ValueError("SharQ shared-weight projection fingerprint mismatch.")
    if parsed["w1"] != parsed["w3"] or parsed["w1"][1:] != (parsed["w2"][2], parsed["w2"][1]):
        raise ValueError("SharQ shared weights require gated MLP topology.")


def transform_packed_state_sharq(
    tensors: Mapping[str, torch.Tensor], manifest: Mapping[str, Any], *,
    source_fingerprint: str, max_artifact_bytes: int, max_projection_elements: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Requantize each expert independently without mutating the source mapping."""
    from ..packed.packed_contract import _microscaling_meta_from_spec

    if not _fingerprint(source_fingerprint):
        raise ValueError("SharQ source fingerprint must be a lowercase SHA-256 digest.")
    if (type(max_artifact_bytes) is not int or max_artifact_bytes < 1
            or type(max_projection_elements) is not int or max_projection_elements < 1):
        raise ValueError("SharQ conversion requires positive artifact and projection bounds.")
    if (manifest.get("format") != "mirai.compressed_weights.packed_state"
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] not in {2, 3, 4, 5, 6}):
        raise ValueError("SharQ conversion requires a supported packed source.")
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping):
        raise ValueError("SharQ conversion requires a modules map.")
    grouped = {name: spec for name, spec in modules.items()
               if isinstance(spec, Mapping) and spec.get("kind") == "grouped_experts"}
    if not grouped:
        raise ValueError("SharQ conversion requires grouped expert modules.")
    owned: set[str] = set()
    for spec in modules.values():
        if not isinstance(spec, Mapping) or not isinstance(spec.get("tensors"), Mapping):
            raise ValueError("Packed source modules require tensor maps.")
        names = list(spec["tensors"].values())
        if (any(not isinstance(name, str) or not name or name not in tensors for name in names)
                or len(set(names)) != len(names) or owned.intersection(names)):
            raise ValueError("SharQ source tensors must be present and unshared.")
        owned.update(names)
    residual = manifest.get("residual_tensors", {})
    if (not isinstance(residual, Mapping)
            or any(not isinstance(value, str) or value not in tensors for value in residual.values())
            or owned.intersection(residual.values())):
        raise ValueError("SharQ source tensors cannot be shared with residual state.")
    storage_owners: set[tuple[str, int]] = set()
    for name in owned | set(residual.values()):
        value = tensors[name]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError("SharQ conversion requires CPU source tensors.")
        if value.numel():
            storage = (str(value.device), value.untyped_storage().data_ptr())
            if storage in storage_owners:
                raise ValueError("SharQ source tensors cannot share storage.")
            storage_owners.add(storage)

    source_payloads: dict[tuple[str, str], GroupedFP4Payload] = {}
    output_bytes = 0
    for name, spec in grouped.items():
        if (_MARKER in spec or spec.get("quant_format") != "nvfp4"
                or spec.get("nvfp4_scale_rule", "standard") != "standard"
                or any(field in spec for field in ("physical_weight_provider", "logical_to_physical", "expert_deletion", "rotations"))):
            raise ValueError("SharQ conversion requires ordinary standard NVFP4 expert weights.")
        experts, shapes, names, metadata = spec.get("num_experts"), spec.get("shapes"), spec["tensors"], spec.get("microscaling_meta")
        if (type(experts) is not int or experts < 1
                or spec.get("logical_num_experts", experts) != experts
                or not isinstance(shapes, Mapping) or set(shapes) != set(_PROJECTIONS)
                or not isinstance(metadata, Mapping) or set(metadata) != set(_PROJECTIONS)):
            raise ValueError("SharQ conversion requires complete unaliased expert projections.")
        parsed = {}
        for key in _PROJECTIONS:
            shape = shapes[key]
            if (not isinstance(shape, (tuple, list)) or len(shape) != 3
                    or any(type(value) is not int or value < 1 for value in shape)
                    or shape[0] != experts or shape[2] % 32):
                raise ValueError("SharQ conversion requires row-aligned expert projections.")
            parsed[key] = tuple(shape)
            if shape[1] * shape[2] > max_projection_elements:
                raise MemoryError("SharQ projection exceeds the configured element bound.")
            keys = [names.get(f"{key}_mx{suffix}") for suffix in ("", "_scale", "_global")]
            if any(not isinstance(value, str) or value not in tensors for value in keys) or len(set(keys)) != 3:
                raise ValueError("SharQ source projection tensors are missing or aliased.")
            values = [tensors[value] for value in keys]
            if any(not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                   or value.requires_grad or not value.is_contiguous() for value in values):
                raise ValueError("SharQ conversion requires frozen contiguous CPU source tensors.")
            meta = _microscaling_meta_from_spec({"microscaling_meta": metadata[key]})
            if meta.shape != tuple(shape[1:]) or meta.padding != 0:
                raise ValueError("SharQ source metadata does not match its projection.")
            payload = GroupedFP4Payload(*values, meta)
            payload.validate()
            if payload.codes.shape[0] != experts or meta.format != "nvfp4":
                raise ValueError("SharQ source payload does not match its expert topology.")
            source_payloads[(name, key)] = payload
            output_bytes += sum(value.numel() * value.element_size() for value in values)
        if parsed["w1"] != parsed["w3"] or parsed["w1"][1:] != (parsed["w2"][2], parsed["w2"][1]):
            raise ValueError("SharQ source does not match gated MLP topology.")
    if output_bytes > max_artifact_bytes:
        raise MemoryError("SharQ output exceeds the configured packed-byte bound.")

    result = dict(tensors)
    output = copy.deepcopy(dict(manifest))
    for name, spec in grouped.items():
        names = spec["tensors"]
        fingerprints = {}
        for key in _PROJECTIONS:
            source = source_payloads[(name, key)]
            codes, scales, globals_ = (torch.empty_like(source.codes), torch.empty_like(source.scales),
                                       torch.empty_like(source.global_scales))
            for expert in range(int(source.codes.shape[0])):
                dense = dequantize_microscaling(source.codes[expert], source.scales[expert],
                                               source.global_scales[expert], source.meta,
                                               dtype=torch.float32, device=torch.device("cpu"))
                encoded, encoded_scales, global_scale, meta = quantize_sharq_shared_weight(
                    dense, max_elements=max_projection_elements,
                )
                if meta != source.meta:
                    raise ValueError("SharQ conversion changed canonical projection metadata.")
                codes[expert].copy_(encoded)
                scales[expert].copy_(encoded_scales)
                globals_[expert].copy_(global_scale)
            result[names[f"{key}_mx"]] = codes
            result[names[f"{key}_mx_scale"]] = scales
            result[names[f"{key}_mx_global"]] = globals_
            fingerprints[key] = _projection_fingerprint(GroupedFP4Payload(codes, scales, globals_, source.meta))
        output["modules"][name][_MARKER] = SharQSharedWeightSpec(source_fingerprint, fingerprints).manifest_spec()
        validate_sharq_shared_module(output["modules"][name], result)
    validate_sharq_shared_manifest(output, expected_source_fingerprint=source_fingerprint)
    return result, output, {"modules": len(grouped), "packed_bytes": output_bytes}


__all__ = ["SharQSharedWeightSpec", "quantize_sharq_shared_weight", "transform_packed_state_sharq",
           "validate_sharq_shared_manifest", "validate_sharq_shared_module"]
