"""Causal cross-step expert predictor artifacts and bounded fitting."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import torch
import torch.nn.functional as F

_MAX_FILE = 256 * 1024 * 1024
_MAX_ROWS = 8192
_MAX_COEFFICIENTS = 4_000_000


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def predictor_lineage(pipeline: Any, layers: tuple[Any, ...], device: torch.device,
                      scope: dict[str, Any]) -> dict[str, Any]:
    """Bind the predictor to actual model, adapter, sampler, and physical cache topology."""
    from mirai.core.models.bsa_selectors import west_adapter_signature
    from mirai.core.models.attention_backends import attention_backend_status
    from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertRun
    from mirai.core.moe.routing.esea_schedule import fingerprint_model
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    required = {"task", "frames", "height", "width", "steps", "scheduler", "cfg_scale", "dtype"}
    if not isinstance(scope, dict) or set(scope) != required or not layers:
        raise ValueError("Cross-step predictor sampling scope is incomplete.")
    modules = dict(pipeline.transformer.named_modules())
    topology = []
    for layer in layers:
        router = modules[layer.name.removesuffix(".experts") + ".router"]
        availability = layer.owner.expert_cache_availability(device)
        layout = availability.layout
        topology.append({
            "layer": layer.name, "namespace": layout.namespace, "projections": list(layout.projections),
            "mapping": list(layout.logical_to_physical),
            "shapes": [list(layer.owner.expert_weight_shape(p)) for p in layout.projections],
            "num_experts": int(router.num_experts), "top_k": int(router.top_k),
            "n_group": int(router.n_group or 1), "topk_group": int(router.topk_group or 1),
            "score_func": str(router.score_func), "normalize": bool(router.norm_topk_prob),
            "route_scale": float(router.route_scale),
            "capacity": int(router.cache_aware_joint_aux.capacity),
        })
    cache = pipeline._expert_device_cache
    policy = pipeline._moe_optimization_policy
    execution_keys = ("expert_weight_access", "expert_dequant_chunk_size", "kernel_backend", "moe_dispatch",
                      "moe_dispatch_preprocess", "moe_dispatch_counting_sort", "moe_gemm_backend",
                      "moe_gemm_backend_forward", "moe_batched_dequant", "moe_pair_dequant",
                      "moe_batched_gather", "moe_fused_gated_mlp", "moe_activation_backend")
    execution = {key: getattr(policy, key) for key in execution_keys}
    execution["prefetch_projection_limit"] = TemporalExpertRun.PREFETCH_LIMIT
    execution["attention"] = {name: str(module.backend) for name, module in modules.items()
                              if isinstance(module, LingBotVideoAttention)}
    execution["varlen_auto_candidates"] = {
        candidate: bool(attention_backend_status(candidate, device=device, varlen=True).available)
        for candidate in ("flash4", "flash3")
    }
    execution["torch"] = str(torch.__version__)
    execution["cuda"] = str(torch.version.cuda)
    execution["sdpa"] = [bool(torch.backends.cuda.flash_sdp_enabled()),
                         bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                         bool(torch.backends.cuda.math_sdp_enabled())]
    return {"model_sha256": fingerprint_model(pipeline.transformer),
            "adapter_sha256": west_adapter_signature(pipeline.transformer),
            "scope": dict(scope), "cache": {"policy": cache.admission_policy,
            "capacity_bytes": int(cache.snapshot()["capacity_bytes"]), "layers": topology},
            "execution": execution, "device": {"name": torch.cuda.get_device_name(device),
                       "capability": list(torch.cuda.get_device_capability(device))},
            "pairing": "same-branch-next-step-video-predecessor-to-successor-mean/v1"}


def _read(path: str | Path) -> tuple[dict[str, Any], str]:
    with Path(path).open("rb") as stream:
        raw = stream.read(_MAX_FILE + 1)
    if len(raw) > _MAX_FILE:
        raise ValueError("Cross-step predictor input exceeds the file size bound.")
    digest = hashlib.sha256(raw).hexdigest()
    value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise ValueError("Cross-step predictor input must be a mapping.")
    return value, digest


def save_exclusive(path: str | Path, payload: dict[str, Any]) -> None:
    """Publish a complete artifact without replacing an existing file."""
    target = Path(path)
    staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with staging.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if staging.stat().st_size > _MAX_FILE:
            raise ValueError("Cross-step predictor output exceeds the file size bound.")
        os.link(staging, target)
    finally:
        if staging.exists():
            staging.unlink()


def _validate_lineage(lineage: Any) -> None:
    if (not isinstance(lineage, dict)
            or set(lineage) != {"model_sha256", "adapter_sha256", "scope", "cache", "execution", "device", "pairing"}
            or not _sha(lineage["model_sha256"]) or not _sha(lineage["adapter_sha256"])
            or not all(isinstance(lineage[key], dict) and lineage[key] for key in ("scope", "cache", "execution", "device"))
            or type(lineage["scope"].get("steps")) is not int or lineage["scope"]["steps"] < 2
            or lineage["pairing"] != "same-branch-next-step-video-predecessor-to-successor-mean/v1"):
        raise ValueError("Invalid cross-step predictor lineage.")
    _digest(lineage)


def validate_trace(trace: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (set(trace) != {"format", "version", "lineage", "trajectories", "features", "targets",
                       "trajectory", "step", "branch", "layout_sha256"}
            or trace["format"] != "mirai.learned_expert_prefetch.trace" or trace["version"] != 1):
        raise ValueError("Invalid cross-step trace schema.")
    _validate_lineage(trace["lineage"])
    trajectories = trace["trajectories"]
    if (not isinstance(trajectories, list) or not 2 <= len(trajectories) <= 1024
            or any(not isinstance(row, dict) or set(row) != {"split", "prompt_sha256", "request_sha256"}
                   or row["split"] not in {"train", "held_out"}
                   or not _sha(row["prompt_sha256"]) or not _sha(row["request_sha256"])
                   for row in trajectories)):
        raise ValueError("Invalid cross-step trace trajectories.")
    train_prompts = {row["prompt_sha256"] for row in trajectories if row["split"] == "train"}
    held_prompts = {row["prompt_sha256"] for row in trajectories if row["split"] == "held_out"}
    if not train_prompts or not held_prompts or train_prompts & held_prompts:
        raise ValueError("Cross-step trace prompts must be disjoint across splits.")
    x, y = trace["features"], trace["targets"]
    if (not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor)
            or x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]
            or not 2 <= x.shape[0] <= _MAX_ROWS or not 1 <= x.shape[1] <= 16384
            or not 1 <= y.shape[1] <= 4096 or not x.is_floating_point() or not y.is_floating_point()
            or x.shape[1] * y.shape[1] > _MAX_COEFFICIENTS
            or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all())
            or bool((y < 0).any()) or not bool(torch.allclose(y.sum(-1), torch.ones(x.shape[0]), atol=1e-4))):
        raise ValueError("Invalid cross-step trace features or targets.")
    count = x.shape[0]
    ids, steps, branches, layouts = (trace[key] for key in ("trajectory", "step", "branch", "layout_sha256"))
    if (any(not isinstance(v, list) or len(v) != count for v in (ids, steps, branches, layouts))
            or any(type(v) is not int or not 0 <= v < len(trajectories) for v in ids)
            or any(type(v) is not int or not 1 <= v < trace["lineage"]["scope"]["steps"] for v in steps)
            or any(v not in {"cond", "uncond"} for v in branches) or any(not _sha(v) for v in layouts)
            or len(set(zip(ids, steps, branches))) != count):
        raise ValueError("Invalid cross-step trace pair identities.")
    train_mask = torch.tensor([trajectories[index]["split"] == "train" for index in ids], dtype=torch.bool)
    if not bool(train_mask.any()) or not bool((~train_mask).any()):
        raise ValueError("Cross-step trace needs observed pairs in both splits.")
    return x.float(), y.float(), train_mask


def fit_predictor(trace_path: str | Path, output_path: str | Path, *,
                  steps: int = 100, learning_rate: float = 0.01) -> dict[str, float]:
    if (type(steps) is not int or not 1 <= steps <= 10000 or type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate) or not 0 < learning_rate <= 1):
        raise ValueError("Invalid cross-step predictor fit settings.")
    if Path(trace_path).resolve() == Path(output_path).resolve():
        raise ValueError("Cross-step predictor cannot replace its trace.")
    if Path(output_path).exists():
        raise FileExistsError(f"Cross-step predictor already exists: {output_path}.")
    trace, trace_sha = _read(trace_path)
    x, y, mask = validate_trace(trace)
    train_x, train_y = x[mask], y[mask]
    mean = train_x.mean(0)
    scale = train_x.std(0, unbiased=False).clamp_min(1e-4)
    normalized = (train_x - mean) / scale
    weight = torch.zeros((y.shape[1], x.shape[1]), requires_grad=True)
    bias = torch.zeros(y.shape[1], requires_grad=True)
    optimizer = torch.optim.Adam((weight, bias), lr=float(learning_rate))
    for _ in range(steps):
        optimizer.zero_grad()
        loss = -(train_y * F.log_softmax(F.linear(normalized, weight, bias), dim=-1)).sum(-1).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Cross-step predictor fit diverged.")
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_weight = (weight / scale).detach().contiguous()
        final_bias = (bias - final_weight @ mean).detach().contiguous()
        held_y = y[~mask]
        held_loss = -(held_y * F.log_softmax(F.linear(x[~mask], final_weight, final_bias), -1)).sum(-1).mean()
        prior = train_y.mean(0).clamp_min(1e-20)
        prior = prior / prior.sum()
        prior_loss = -(held_y * prior.log()).sum(-1).mean()
        if not all(bool(torch.isfinite(t).all()) for t in (final_weight, final_bias, held_loss, prior_loss)):
            raise ValueError("Cross-step predictor fit produced non-finite results.")
    training = {"trace_sha256": trace_sha, "train_rows": int(mask.sum()), "held_out_rows": int((~mask).sum()),
                "train_prompts_sha256": _digest(sorted({r["prompt_sha256"] for r in trace["trajectories"]
                                                        if r["split"] == "train"})),
                "held_out_prompts_sha256": _digest(sorted({r["prompt_sha256"] for r in trace["trajectories"]
                                                           if r["split"] == "held_out"})),
                "steps": steps, "learning_rate": float(learning_rate),
                "held_out_loss": float(held_loss), "held_out_prior_loss": float(prior_loss)}
    payload = {"format": "mirai.learned_expert_prefetch.predictor", "version": 1,
               "lineage": trace["lineage"], "training": training,
               "weight": final_weight, "bias": final_bias}
    save_exclusive(output_path, payload)
    return {"held_out_loss": float(held_loss), "held_out_prior_loss": float(prior_loss)}


def load_predictor(path: str | Path, *, lineage: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    artifact, _ = _read(path)
    if (set(artifact) != {"format", "version", "lineage", "training", "weight", "bias"}
            or artifact["format"] != "mirai.learned_expert_prefetch.predictor" or artifact["version"] != 1):
        raise ValueError("Invalid cross-step predictor schema.")
    _validate_lineage(artifact["lineage"])
    if _digest(artifact["lineage"]) != _digest(lineage):
        raise ValueError("Cross-step predictor model, adapter, sampling or cache lineage does not match.")
    training = artifact["training"]
    if (not isinstance(training, dict) or set(training) != {"trace_sha256", "train_rows", "held_out_rows",
            "train_prompts_sha256", "held_out_prompts_sha256", "steps", "learning_rate",
            "held_out_loss", "held_out_prior_loss"}
            or any(not _sha(training[k]) for k in ("trace_sha256", "train_prompts_sha256", "held_out_prompts_sha256"))
            or any(type(training[k]) is not int or training[k] < 1 for k in ("train_rows", "held_out_rows", "steps"))
            or any(type(training[k]) not in (int, float) or not math.isfinite(training[k])
                   for k in ("learning_rate", "held_out_loss", "held_out_prior_loss"))
            or training["learning_rate"] <= 0):
        raise ValueError("Cross-step predictor has invalid training provenance.")
    weight, bias = artifact["weight"], artifact["bias"]
    if (not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor)
            or weight.ndim != 2 or bias.shape != (weight.shape[0],)
            or not 1 <= weight.shape[0] <= 4096 or not 1 <= weight.shape[1] <= 16384
            or weight.numel() > _MAX_COEFFICIENTS
            or not weight.is_floating_point() or not bias.is_floating_point()
            or not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(bias).all())):
        raise ValueError("Cross-step predictor tensors are invalid.")
    return weight.to(device=device, dtype=torch.float32), bias.to(device=device, dtype=torch.float32)


def should_suppress_dense_lookahead(
    active_expert_ids: torch.Tensor,
    num_experts: int,
    *,
    max_active_expert_ratio: float = 0.35,
) -> bool:
    """Return True when active-expert density exceeds the sparse lookahead budget."""
    if num_experts < 1:
        raise ValueError("num_experts must be a positive integer.")
    if not 0.0 < float(max_active_expert_ratio) <= 1.0:
        raise ValueError("max_active_expert_ratio must be in (0, 1].")
    if active_expert_ids.numel() == 0:
        return False
    unique_active = int(torch.unique(active_expert_ids).numel())
    return (unique_active / float(num_experts)) > float(max_active_expert_ratio)
