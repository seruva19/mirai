"""Offline activation-aware NVFP4 calibration for PACT frozen projections.

Scale search and quantized-activation Hessians follow https://arxiv.org/abs/2610.25048;
sequential inverse-Hessian error compensation follows https://arxiv.org/abs/2210.17323.
Only packed codes, metadata and fingerprints survive calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import torch

from .microscaling_quant import (
    MicroscalingMeta, _decode_e2m1, _decode_e4m3, _encode_e2m1, _encode_e4m3, _pack_nibbles,
)
from ..execution.pact_nvfp4_lora import (
    DEFAULT_PACT_RECIPE, PactRecipe, PactTensor, PactWeightLayouts, pack_pact_tensor,
)


_SCALE_FACTORS = (1.5, 1.25, 1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70)


def _digest_tensor(value: torch.Tensor) -> str:
    source = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(f"{source.dtype}:{tuple(source.shape)}:".encode("ascii"))
    digest.update(source.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _payload_digest(payload: PactTensor) -> str:
    digest = hashlib.sha256()
    digest.update(f"{payload.meta!r}:{payload.recipe!r}".encode("ascii"))
    for tensor in payload.tensors():
        digest.update(_digest_tensor(tensor).encode("ascii"))
    return digest.hexdigest()


def _is_digest(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


@dataclass(frozen=True)
class PactCalibrationArtifact:
    """Versioned packed result; source samples and Hessians are never persisted."""

    version: int
    source_digest: str
    calibration_digest: str
    sample_count: int
    damping_fraction: float
    payload: PactTensor
    payload_digest: str

    def validate(self, *, expected_source_digest: str, expected_calibration_digest: str) -> None:
        if self.version != 1:
            raise ValueError("unsupported PACT calibration artifact version")
        if not all(_is_digest(x) for x in (self.source_digest, self.calibration_digest, self.payload_digest)):
            raise ValueError("invalid PACT calibration fingerprint")
        if self.source_digest != expected_source_digest or self.calibration_digest != expected_calibration_digest:
            raise ValueError("PACT calibration artifact lineage mismatch")
        if self.sample_count <= 0 or not math.isfinite(self.damping_fraction) or self.damping_fraction <= 0:
            raise ValueError("invalid PACT calibration settings")
        self.payload.validate()
        if len(self.payload.meta.shape) != 2 or bool((self.payload.scales & 0x80).any().item()):
            raise ValueError("invalid PACT calibrated weight shape or block scales")
        if _payload_digest(self.payload) != self.payload_digest:
            raise ValueError("PACT calibration payload fingerprint mismatch")

    def layouts(self, *, expected_source_digest: str, expected_calibration_digest: str) -> PactWeightLayouts:
        self.validate(expected_source_digest=expected_source_digest,
                      expected_calibration_digest=expected_calibration_digest)
        return PactWeightLayouts.from_forward(self.payload)

    def to_state(self) -> dict[str, object]:
        self.validate(expected_source_digest=self.source_digest,
                      expected_calibration_digest=self.calibration_digest)
        return {"version": self.version, "source_digest": self.source_digest,
                "calibration_digest": self.calibration_digest, "sample_count": self.sample_count,
                "damping_fraction": self.damping_fraction, "shape": self.payload.meta.shape,
                "scale_rule": self.payload.recipe.scale_rule, "codes": self.payload.codes,
                "scales": self.payload.scales, "global_scale": self.payload.global_scale,
                "payload_digest": self.payload_digest}

    @classmethod
    def from_state(cls, state: dict[str, object], *, expected_source_digest: str,
                   expected_calibration_digest: str) -> PactCalibrationArtifact:
        keys = {"version", "source_digest", "calibration_digest", "sample_count", "damping_fraction",
                "shape", "scale_rule", "codes", "scales", "global_scale", "payload_digest"}
        if not isinstance(state, dict) or set(state) != keys:
            raise ValueError("invalid PACT calibration artifact fields")
        shape = state["shape"]
        if (type(state["version"]) is not int or type(state["sample_count"]) is not int
                or not isinstance(state["damping_fraction"], (int, float))
                or isinstance(state["damping_fraction"], bool)
                or not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(type(dim) is not int or dim <= 0 or dim % 16 for dim in shape)
                or any(not isinstance(state[key], str) for key in
                       ("source_digest", "calibration_digest", "payload_digest", "scale_rule"))
                or any(not isinstance(state[key], torch.Tensor) for key in ("codes", "scales", "global_scale"))):
            raise ValueError("invalid PACT calibration artifact field types")
        payload = PactTensor(state["codes"], state["scales"], state["global_scale"],
                             MicroscalingMeta("nvfp4", 16, tuple(shape), 0), PactRecipe(state["scale_rule"]))
        artifact = cls(state["version"], state["source_digest"], state["calibration_digest"],
                       state["sample_count"], float(state["damping_fraction"]), payload, state["payload_digest"])
        artifact.validate(expected_source_digest=expected_source_digest,
                          expected_calibration_digest=expected_calibration_digest)
        return artifact


def pact_calibration_fingerprint(value: torch.Tensor) -> str:
    """Fingerprint a source matrix or calibration tensor for artifact matching."""
    return _digest_tensor(value)


def install_pact_gptq_experts(owner: object, key: str, artifacts: tuple[PactCalibrationArtifact, ...], *,
                               source_digests: tuple[str, ...], calibration_digests: tuple[str, ...],
                               device: torch.device) -> None:
    """Install a fully validated per-expert artifact set through the packed owner."""
    from ..execution.experts import CompressedGroupedExperts

    if not isinstance(owner, CompressedGroupedExperts) or owner._quant_format != "nvfp4":
        raise ValueError("PACT calibration requires an NVFP4 compressed expert owner")
    if (len(artifacts) != owner.num_experts or len(source_digests) != owner.num_experts
            or len(calibration_digests) != owner.num_experts or not artifacts):
        raise ValueError("PACT calibration needs one lineage-bound artifact per expert")
    for artifact, source, calibration in zip(artifacts, source_digests, calibration_digests):
        if not isinstance(artifact, PactCalibrationArtifact):
            raise TypeError("PACT calibrated expert must be a typed artifact")
        artifact.validate(expected_source_digest=source, expected_calibration_digest=calibration)
    first = artifacts[0].payload
    if (key not in owner.expert_mlp_spec.tensor_names
            or any(item.payload.meta != first.meta or item.payload.recipe != first.recipe for item in artifacts)
            or first.recipe.scale_rule != owner._nvfp4_scale_rule):
        raise ValueError("PACT calibrated experts disagree with the target projection or recipe")
    shape = (owner.num_experts, *first.meta.shape)
    previous_shape = owner._microscaling_shapes.get(key)
    if previous_shape is not None and previous_shape != shape:
        raise ValueError("PACT calibrated expert shape does not match the target projection")
    target = torch.device(device)
    owner.load_microscaling_packed_weight(
        key, packed=torch.stack([item.payload.codes for item in artifacts]).to(target),
        scales=torch.stack([item.payload.scales for item in artifacts]).to(target),
        global_scales=torch.stack([item.payload.global_scale for item in artifacts]).to(target),
        shape=shape, meta=first.meta,
    )


@torch.no_grad()
@torch.autocast(device_type="cpu", enabled=False)
def calibrate_pact_gptq(weight: torch.Tensor, activations: torch.Tensor, *,
                        damping_fraction: float = 0.01,
                        recipe: PactRecipe = DEFAULT_PACT_RECIPE) -> PactCalibrationArtifact:
    """Fit exact emitted E2M1 codes and E4M3 scales using reconstructed inputs.

    Runs offline on CPU with a bounded Hessian. Source and sample tensors must be
    finite and have aligned reduction dimensions; all-zero input is rejected.
    """
    if (weight.device.type != "cpu" or activations.device.type != "cpu"
            or weight.ndim != 2 or activations.ndim != 2 or not weight.is_floating_point()
            or not activations.is_floating_point() or weight.requires_grad
            or not weight.numel() or not activations.numel() or weight.shape[1] != activations.shape[1]
            or weight.shape[0] % 16 or weight.shape[1] % 16 or weight.shape[1] > 4096
            or activations.shape[0] > 16384 or not math.isfinite(damping_fraction) or damping_fraction <= 0):
        raise ValueError("PACT GPTQ needs frozen CPU matrices, aligned dimensions, bounded samples and positive finite damping")
    if not bool(torch.isfinite(weight).all().item()) or not bool(torch.isfinite(activations).all().item()):
        raise ValueError("PACT GPTQ inputs must be finite")
    source_digest = _digest_tensor(weight)
    calibration_digest = _digest_tensor(activations)
    quantized_x = pack_pact_tensor(activations, recipe)
    x_hat = quantized_x.decode(dtype=torch.float32, device=activations.device)
    hessian = (2.0 / activations.shape[0]) * (x_hat.t() @ x_hat)
    diagonal_mean = hessian.diagonal().mean()
    if not bool(torch.isfinite(hessian).all().item()) or not bool((diagonal_mean > 0).item()):
        raise ValueError("PACT GPTQ calibration must have finite nonzero input energy")
    hessian.diagonal().add_(diagonal_mean * float(damping_fraction))
    try:
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
        upper = torch.linalg.cholesky(inverse, upper=True)
    except RuntimeError as exc:
        raise ValueError("PACT GPTQ damped Hessian is not positive definite") from exc
    work = weight.detach().float().clone()
    n, k = work.shape
    global_scale = (work.abs().amax() / (448.0 * 6.0)).clamp_min(1e-30)
    factors = torch.tensor(_SCALE_FACTORS, dtype=torch.float32)
    all_codes = torch.empty((n, k), dtype=torch.uint8)
    all_scales = torch.empty((n, k // 16), dtype=torch.uint8)
    for start in range(0, k, 16):
        group = work[:, start:start + 16]
        maxima = group.abs().amax(dim=1, keepdim=True)
        if recipe.scale_rule == "tile16":
            maxima = maxima.reshape(-1, 16).amax(1, keepdim=True).repeat_interleave(16, dim=0)
        candidates = _encode_e4m3(maxima * factors / (6.0 * global_scale))
        decoded = _decode_e4m3(candidates) * global_scale
        safe = decoded.clamp_min(1e-30)
        proposed = _encode_e2m1(group.unsqueeze(1) / safe.unsqueeze(-1))
        reconstructed = _decode_e2m1(proposed) * decoded.unsqueeze(-1)
        errors = (reconstructed - group.unsqueeze(1)).square().sum(dim=-1)
        if recipe.scale_rule == "tile16":
            choice = errors.unflatten(0, (-1, 16)).sum(1).argmin(1).repeat_interleave(16)
        else:
            choice = errors.argmin(dim=1)
        scale_codes = candidates.gather(1, choice.unsqueeze(1)).squeeze(1)
        scale = _decode_e4m3(scale_codes) * global_scale
        all_scales[:, start // 16] = scale_codes
        for column in range(start, start + 16):
            code = _encode_e2m1(work[:, column] / scale.clamp_min(1e-30))
            all_codes[:, column] = code
            reconstruction = _decode_e2m1(code) * scale
            error = (work[:, column] - reconstruction) / upper[column, column]
            work[:, column:] -= error.unsqueeze(1) * upper[column, column:].unsqueeze(0)
    payload = PactTensor(_pack_nibbles(all_codes.reshape(-1, 16)), all_scales.reshape(-1),
                         global_scale, MicroscalingMeta("nvfp4", 16, (n, k), 0), recipe)
    payload.validate()
    return PactCalibrationArtifact(1, source_digest, calibration_digest, int(activations.shape[0]),
                                   float(damping_fraction), payload, _payload_digest(payload))
