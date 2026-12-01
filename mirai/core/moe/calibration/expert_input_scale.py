"""Routing-consistent, post-router expert input scales.

The calibration objective follows the routing-consistent correction in
https://arxiv.org/abs/2610.30779. The scale acts on routed-expert inputs after
the family router has made its decision; it does not modify normalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from mirai.core.moe.calibration.precision import TensorPrecisionPlan

FINGERPRINT_WORKSPACE_BYTES = 4 * 1024 * 1024


class ExpertInputScale(nn.Module):
    """Frozen per-channel multiplier, applied only to routed expert tokens."""

    def __init__(self, value: torch.Tensor | Sequence[float]) -> None:
        super().__init__()
        scale = torch.as_tensor(value, dtype=torch.float32).detach().clone()
        if scale.ndim != 1 or not scale.numel() or not bool(torch.isfinite(scale).all()):
            raise ValueError("Expert input scale must be a nonempty finite vector.")
        if bool((scale <= 0).any()):
            raise ValueError("Expert input scale must be strictly positive.")
        self.register_buffer("scale", scale, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[-1] != self.scale.numel():
            raise ValueError("Expert input scale width does not match tokens.")
        return tokens * self.scale.to(device=tokens.device, dtype=tokens.dtype)


@dataclass(frozen=True)
class ExpertInputScaleTarget:
    """Family-owned source, routing signature, scale seam and replay factory."""

    name: str
    host: Any
    weights: Mapping[str, torch.Tensor]
    router_tensors: Mapping[str, torch.Tensor]
    topology: Mapping[str, Any]
    begin_replay: Callable[[Mapping[str, tuple[str, ...]]], Callable[[], None]]
    replay_bytes: Callable[[], int]

    def validate(self) -> "ExpertInputScaleTarget":
        if not self.name or set(self.weights) != {"w1", "w2", "w3"}:
            raise ValueError("Expert input scale target has an invalid source inventory.")
        if "router" not in self.router_tensors or not callable(self.begin_replay) or not callable(self.replay_bytes):
            raise ValueError("Expert input scale target requires router lineage and replay.")
        if not callable(getattr(self.host, "set_expert_input_scale", None)):
            raise TypeError("Expert input scale target has no family-owned scale seam.")
        shapes = {key: tuple(value.shape) for key, value in self.weights.items()}
        if any(len(shape) != 3 for shape in shapes.values()) or shapes["w1"][2] != shapes["w3"][2]:
            raise ValueError("Expert input scale target has incompatible source shapes.")
        if any(not value.is_floating_point() or value.device.type == "meta" for value in self.weights.values()):
            raise ValueError("Expert input scale requires materialized floating source weights.")
        return self

    @property
    def width(self) -> int:
        return int(self.weights["w1"].shape[-1])


def _digest_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def precision_plan_fingerprint(plan: TensorPrecisionPlan) -> str:
    return _digest_json(plan.validate().to_dict())


def _tensor_fingerprint(tensors: Mapping[str, torch.Tensor]) -> str:
    """Match router_tensor_fingerprint while limiting the host-side copy."""
    if not tensors:
        raise ValueError("Expert input scale fingerprint requires source tensors.")
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        if not isinstance(tensor, torch.Tensor) or not tensor.numel() or not tensor.is_contiguous():
            raise ValueError("Expert input scale source tensors must be contiguous and nonempty.")
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(int(dim) for dim in tensor.shape)).encode("ascii"))
        digest.update(b"\0")
        for chunk in tensor.detach().view(-1).split(1 << 16):
            value = chunk.to(device="cpu").contiguous()
            if not bool(torch.isfinite(value.float()).all()):
                raise ValueError("Expert input scale source tensors must be finite.")
            digest.update(memoryview(value.view(torch.uint8).numpy()))
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def target_fingerprints(targets: Mapping[str, ExpertInputScaleTarget]) -> tuple[str, str, str]:
    if not targets:
        raise ValueError("Expert input scale requires at least one target.")
    sources: dict[str, Any] = {}
    plan_sources: dict[str, Any] = {}
    topology: dict[str, Any] = {}
    for name, target in sorted(targets.items()):
        target.validate()
        if name != target.name:
            raise ValueError("Expert input scale target names do not match.")
        for projection, weight in target.weights.items():
            sources[f"{name}.{projection}"] = weight
            plan_sources[f"{name}.{projection}"] = weight
        for suffix, value in target.router_tensors.items():
            sources[f"{name}.{suffix}"] = value
        topology[name] = {"shapes": {key: list(value.shape) for key, value in sorted(target.weights.items())}, "routing": dict(target.topology)}
    return _tensor_fingerprint(sources), _tensor_fingerprint(plan_sources), _digest_json(topology)


@dataclass(frozen=True)
class ExpertInputScaleArtifact:
    plan_fingerprint: str
    source_fingerprint: str
    topology_fingerprint: str
    dataset_snapshot_id: str
    model_snapshot_id: str
    config_snapshot_id: str
    scales: Mapping[str, tuple[float, ...]]
    baseline_mse: float
    fitted_mse: float

    def validate(self) -> "ExpertInputScaleArtifact":
        for value in (self.plan_fingerprint, self.source_fingerprint, self.topology_fingerprint):
            if not value.startswith("sha256:") or len(value) != 71:
                raise ValueError("Expert input scale artifact requires SHA-256 lineage.")
        if not all(str(value).strip() for value in (self.dataset_snapshot_id, self.model_snapshot_id, self.config_snapshot_id)):
            raise ValueError("Expert input scale artifact requires snapshot lineage.")
        if not self.scales or any(not name or not values or any(not math.isfinite(float(value)) or float(value) <= 0 for value in values) for name, values in self.scales.items()):
            raise ValueError("Expert input scale artifact has invalid scale values.")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in (self.baseline_mse, self.fitted_mse)):
            raise ValueError("Expert input scale artifact has invalid MSE values.")
        if self.fitted_mse > self.baseline_mse + 1e-12:
            raise ValueError("Expert input scale artifact regresses held-out prediction MSE.")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"schema": "mirai.expert_input_scale", "schema_version": 1,
                "plan_fingerprint": self.plan_fingerprint, "source_fingerprint": self.source_fingerprint,
                "topology_fingerprint": self.topology_fingerprint, "dataset_snapshot_id": self.dataset_snapshot_id,
                "model_snapshot_id": self.model_snapshot_id, "config_snapshot_id": self.config_snapshot_id,
                "scales": {name: list(values) for name, values in sorted(self.scales.items())},
                "baseline_mse": self.baseline_mse, "fitted_mse": self.fitted_mse}

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        serialized = json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n"
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            if overwrite:
                os.replace(temporary, output)
            else:
                os.link(temporary, output)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return output

    @classmethod
    def load(cls, path: str | Path) -> "ExpertInputScaleArtifact":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != "mirai.expert_input_scale" or payload.get("schema_version") != 1:
            raise ValueError("Unsupported expert input scale artifact schema.")
        scales = payload.get("scales")
        if not isinstance(scales, dict):
            raise ValueError("Expert input scale artifact has no scale inventory.")
        return cls(plan_fingerprint=str(payload.get("plan_fingerprint", "")), source_fingerprint=str(payload.get("source_fingerprint", "")),
                   topology_fingerprint=str(payload.get("topology_fingerprint", "")), dataset_snapshot_id=str(payload.get("dataset_snapshot_id", "")),
                   model_snapshot_id=str(payload.get("model_snapshot_id", "")), config_snapshot_id=str(payload.get("config_snapshot_id", "")),
                   scales={str(name): tuple(float(value) for value in values) for name, values in scales.items()},
                   baseline_mse=float(payload.get("baseline_mse", -1)), fitted_mse=float(payload.get("fitted_mse", -1))).validate()


def validate_scale_lineage(artifact: ExpertInputScaleArtifact, plan: TensorPrecisionPlan, targets: Mapping[str, ExpertInputScaleTarget]) -> None:
    artifact.validate()
    plan.validate()
    if not any(item.quant_format in {"gguf_iq1", "gguf_iq2", "gguf_iq3"} for item in plan.assignments):
        raise ValueError("Expert input scales require a sub-4-bit expert allocation.")
    source, plan_source, topology = target_fingerprints(targets)
    plan_router_source = _tensor_fingerprint({**{f"{name}.{projection}": value for name, target in targets.items() for projection, value in target.weights.items()}, **{f"{name}.router": target.router_tensors["router"] for name, target in targets.items()}})
    if plan.source_weight_fingerprint not in {plan_source, plan_router_source}:
        raise ValueError("Precision plan source fingerprint does not match the model.")
    if artifact.plan_fingerprint != precision_plan_fingerprint(plan) or artifact.source_fingerprint != source or artifact.topology_fingerprint != topology:
        raise ValueError("Expert input scale plan, source or topology lineage does not match.")
    if set(artifact.scales) != set(targets) or set(plan.module_names()) != set(targets):
        raise ValueError("Expert input scale target inventory does not match the plan.")
    for name, target in targets.items():
        formats = plan.formats_for_module(name)
        if len(artifact.scales[name]) != target.width or any(len(values) != target.weights["w1"].shape[0] for values in formats.values()):
            raise ValueError("Expert input scale target dimensions do not match.")
