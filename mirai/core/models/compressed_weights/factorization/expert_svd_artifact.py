"""Offline bounded conversion of packed experts to per-expert SVD factors."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping

import torch

from mirai.core.models.compressed_weights.artifact_source import load_grouped_expert_source
from mirai.core.models.compressed_weights.factorization.expert_svd import EXPERT_SVD_PROVIDER_NAME


def factorize_packed_state_expert_svd(
    tensors: Mapping[str, Any], manifest: Mapping[str, Any], *,
    ranks: Mapping[str, Mapping[str, list[int]]], source_fingerprint: str,
    factor_dtype: str = "bfloat16", max_factor_bytes: int,
    allow_noncompressing: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Factor one expert matrix at a time; the input and result coexist in host memory."""
    if manifest.get("format") != "mirai.compressed_weights.packed_state" or manifest.get("schema_version") not in {1, 2, 3}:
        raise ValueError("Expert SVD requires a schema-v1/v2/v3 packed source.")
    if (not isinstance(source_fingerprint, str) or not source_fingerprint.startswith("sha256:")
            or len(source_fingerprint) != 71
            or any(c not in "0123456789abcdef" for c in source_fingerprint[7:])):
        raise ValueError("Expert SVD requires a lowercase SHA-256 source fingerprint.")
    dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if factor_dtype not in dtypes or type(max_factor_bytes) is not int or max_factor_bytes < 1:
        raise ValueError("Expert SVD requires a supported dtype and positive factor byte bound.")
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping):
        raise ValueError("Expert SVD source requires a modules map.")
    grouped = {str(name): spec for name, spec in modules.items()
               if isinstance(spec, Mapping) and spec.get("kind") == "grouped_experts"}
    if not isinstance(ranks, Mapping) or not grouped or set(grouped) != set(ranks):
        raise ValueError("Expert SVD rank map must exactly cover grouped modules.")
    owned_names: set[str] = set()
    for spec in modules.values():
        names = spec.get("tensors", {}) if isinstance(spec, Mapping) else {}
        if not isinstance(names, Mapping):
            raise ValueError("Packed source tensor maps must be objects.")
        values = list(names.values())
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError("Packed source tensor names must be non-empty strings.")
        if len(set(values)) != len(values) or owned_names.intersection(values):
            raise ValueError("Expert SVD cannot transform shared source tensors.")
        owned_names.update(values)
    residual = manifest.get("residual_tensors", {})
    if not isinstance(residual, Mapping) or owned_names.intersection(residual.values()):
        raise ValueError("Expert SVD cannot transform tensors shared with residual state.")
    element_size = torch.empty((), dtype=dtypes[factor_dtype]).element_size()
    expected_bytes = 0
    for name, spec in grouped.items():
        if (str(spec.get("quant_format", "int8")) != "int8"
                or "physical_weight_provider" in spec or "logical_to_physical" in spec
                or spec.get("rotations") or spec.get("expert_deletion")
                or int(spec.get("logical_num_experts", spec.get("num_experts", 0))) != int(spec.get("num_experts", 0))):
            raise ValueError("Expert SVD requires unaliased ordinary packed experts.")
        shapes = spec.get("shapes")
        if not isinstance(shapes, Mapping) or set(shapes) != {"w1", "w2", "w3"} or set(ranks[name]) != set(shapes):
            raise ValueError("Expert SVD ranks and source shapes must cover every projection.")
        for key, shape in shapes.items():
            values = ranks[name][key]
            if (not isinstance(shape, (tuple, list)) or len(shape) != 3 or min(shape) < 1
                    or shape[0] != spec.get("num_experts") or not isinstance(values, list)
                    or len(values) != shape[0] or any(type(r) is not int or r < 1 or r > min(shape[1:]) for r in values)):
                raise ValueError(f"Invalid expert SVD rank layout for {name}.{key}.")
            expected_bytes += sum(values) * (shape[1] + shape[2]) * element_size
    if expected_bytes > max_factor_bytes:
        raise MemoryError("Expert SVD factor payload exceeds the configured byte bound.")

    result = dict(tensors)
    output = copy.deepcopy(dict(manifest))
    output["schema_version"] = 4
    reports = {}
    for name, source_spec in grouped.items():
        target = output["modules"][name]
        tensor_names = source_spec.get("tensors")
        if not isinstance(tensor_names, Mapping) or not set(tensor_names.values()).issubset(result):
            raise ValueError("Expert SVD source tensors are incomplete.")
        source_keys = set(tensor_names.values())
        source_bytes = sum(result[k].numel() * result[k].element_size() for k in source_keys)
        expert_source = load_grouped_expert_source(source_spec, result)
        projections, new_names, errors = {}, {}, {}
        factor_bytes = 0
        for key in ("w1", "w2", "w3"):
            projection_errors = []
            _, rows, columns = source_spec["shapes"][key]
            rank_total = sum(ranks[name][key])
            us = torch.empty(rows * rank_total, dtype=dtypes[factor_dtype])
            vts = torch.empty(columns * rank_total, dtype=dtypes[factor_dtype])
            u_offset = vt_offset = 0
            for expert, rank in enumerate(ranks[name][key]):
                dense = expert_source._dequantize_expert(key, expert, dtype=torch.float32, device=torch.device("cpu"))
                if not bool(torch.isfinite(dense).all()):
                    raise ValueError("Expert SVD source contains non-finite weights.")
                u, singular, vt = torch.linalg.svd(dense, full_matrices=False)
                left = (u[:, :rank] * singular[:rank]).to(dtypes[factor_dtype]).contiguous()
                right = vt[:rank].to(dtypes[factor_dtype]).contiguous()
                denominator = float(torch.linalg.vector_norm(dense))
                error = float(torch.linalg.vector_norm(dense - left.float() @ right.float())) / max(denominator, 1e-30)
                if not math.isfinite(error):
                    raise ValueError("Expert SVD reconstruction error is not finite.")
                projection_errors.append(error)
                us[u_offset:u_offset + left.numel()].copy_(left.reshape(-1))
                vts[vt_offset:vt_offset + right.numel()].copy_(right.reshape(-1))
                u_offset += left.numel()
                vt_offset += right.numel()
            u_name, vt_name = f"{name}.{key}_svd_u", f"{name}.{key}_svd_vt"
            if u_name in result or vt_name in result:
                raise ValueError("Expert SVD output tensor collides with source tensors.")
            result[u_name], result[vt_name] = us, vts
            factor_bytes += sum(result[n].numel() * result[n].element_size() for n in (u_name, vt_name))
            projections[key] = {"u": u_name, "vt": vt_name, "ranks": list(ranks[name][key])}
            new_names.update({f"{key}_svd_u": u_name, f"{key}_svd_vt": vt_name})
            errors[key] = projection_errors
        if not allow_noncompressing and factor_bytes >= source_bytes:
            raise ValueError(f"Expert SVD factors for {name!r} are not smaller than packed source weights.")
        for key in source_keys:
            del result[key]
        target["tensors"] = new_names
        target["expert_weight_access"] = "active_dequant"
        target["expert_dequant_chunk_size"] = 1
        target["physical_weight_provider"] = {"name": EXPERT_SVD_PROVIDER_NAME, "schema_version": 1,
                                               "projections": projections}
        reports[name] = {"source_bytes": source_bytes, "factor_bytes": factor_bytes, "relative_error": errors}
    output["physical_weight_providers"] = [EXPERT_SVD_PROVIDER_NAME]
    output["expert_svd_source_fingerprint"] = source_fingerprint
    return result, output, {"modules": reports, "factor_bytes": expected_bytes}


__all__ = ["factorize_packed_state_expert_svd"]
