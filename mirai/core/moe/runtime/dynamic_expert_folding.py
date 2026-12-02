"""Request-scoped expert pruning and calibrated scalar-projector references.

Scalar output projection is motivated by https://arxiv.org/abs/2608.24938.
Video warmup pruning is an adaptation of request-specific expert selection
(https://arxiv.org/abs/2611.36547), not the paper's calibrated predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import Future
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCacheKey


@dataclass(frozen=True)
class ResidencyObservation:
    """One measured cost sample for a physical expert projection."""

    key: ExpertDeviceCacheKey
    bytes: int
    accesses: int
    resident_seconds: float
    cpu_seconds: float | None = None
    transfer_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.bytes) is not int or self.bytes <= 0 or type(self.accesses) is not int or self.accesses < 0:
            raise ValueError("Residency observations need positive bytes and nonnegative access counts.")
        costs = (self.resident_seconds, self.cpu_seconds, self.transfer_seconds)
        if (self.cpu_seconds is None and self.transfer_seconds is None) or any(
            value is not None and (not math.isfinite(value) or value < 0) for value in costs
        ):
            raise ValueError("Residency observations require finite measured path costs.")


@dataclass(frozen=True)
class ResidencySavings:
    key: ExpertDeviceCacheKey
    bytes: int
    saved_seconds: float
    avoided_transfer_bytes: int
    already_staged: bool

    @property
    def seconds_per_byte(self) -> float:
        return self.saved_seconds / self.bytes


def rank_residency_savings(
    observations: tuple[ResidencyObservation, ...], *, staged: frozenset[ExpertDeviceCacheKey] = frozenset(),
) -> tuple[ResidencySavings, ...]:
    """Rank measured cheaper-miss-path savings per byte with stable physical-key ties.

    Multiple samples aggregate into one physical entry, including when a staged
    copy already exists. Motivated by https://arxiv.org/abs/2611.31869.
    """
    totals: dict[ExpertDeviceCacheKey, tuple[int, float, int]] = {}
    for row in observations:
        previous = totals.get(row.key, (row.bytes, 0.0, 0))
        if previous[0] != row.bytes:
            raise ValueError("A physical cache key cannot have inconsistent byte sizes.")
        paths = []
        if row.cpu_seconds is not None:
            paths.append((row.cpu_seconds, False))
        if row.transfer_seconds is not None:
            paths.append((row.transfer_seconds + row.resident_seconds, True))
        miss_seconds, transfers = min(paths, key=lambda item: (item[0], item[1]))
        saved = row.accesses * max(0.0, miss_seconds - row.resident_seconds)
        avoided = row.accesses * row.bytes if transfers else 0
        totals[row.key] = (row.bytes, previous[1] + saved, previous[2] + avoided)
    ranked = [ResidencySavings(key, size, seconds, avoided, key in staged)
              for key, (size, seconds, avoided) in totals.items()]
    return tuple(sorted(ranked, key=lambda row: (-row.seconds_per_byte, row.key)))


@dataclass(frozen=True)
class ExpertMissResult:
    value: Any
    approximate: bool
    exact_pending: bool


@dataclass(frozen=True)
class ExactExpertCompletion:
    request: str
    generation: int
    value: Any


@dataclass(frozen=True)
class AsyncExpertWork:
    request: str
    generation: int
    future: Future[ExactExpertCompletion]


def resolve_expert_miss(
    *, request: str, generation: int, exact: Callable[[], Any],
    work: AsyncExpertWork | None = None,
    surrogate: Callable[[], Any] | None = None, allow_approximation: bool = False,
) -> ExpertMissResult:
    """Use a ready exact result or an explicit surrogate while exact work runs.

    This reference does not launch work or install a model-specific surrogate.
    Canceled, failed or mismatched work falls back to the exact callable.
    SPICE describes surrogate-assisted heterogeneous execution at
    https://arxiv.org/abs/2608.21240. Edge0 instead uses a trained pre-router
    and recovery adapter (https://arxiv.org/abs/2609.18063).
    """
    if not isinstance(request, str) or not request or type(generation) is not int or generation < 0:
        raise ValueError("Expert miss requires a request identity and nonnegative generation.")
    future = work.future if work is not None and (work.request, work.generation) == (request, generation) else None
    if future is not None and future.done() and not future.cancelled():
        try:
            completion = future.result()
        except Exception:
            completion = None
        if (isinstance(completion, ExactExpertCompletion) and completion.request == request
                and completion.generation == generation):
            return ExpertMissResult(completion.value, approximate=False, exact_pending=False)
    if (future is not None and not future.done() and allow_approximation
            and surrogate is not None):
        return ExpertMissResult(surrogate(), approximate=True, exact_pending=True)
    return ExpertMissResult(exact(), approximate=False, exact_pending=future is not None and not future.done())


def model_state_fingerprint(module: torch.nn.Module) -> str:
    """Hash the complete loaded tensor state in bounded host chunks."""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if not isinstance(value, torch.Tensor) or value.device.type == "meta" or not value.is_contiguous():
            raise ValueError("Pruning evidence requires contiguous materialized model tensors.")
        digest.update((name + "\0" + str(value.dtype) + "\0" + str(tuple(value.shape)) + "\0").encode())
        raw = value.detach().reshape(-1).view(torch.uint8)
        for start in range(0, raw.numel(), 16 * 1024 * 1024):
            digest.update(raw[start:start + 16 * 1024 * 1024].to("cpu").numpy().tobytes())
    return "sha256:" + digest.hexdigest()


def warmup_candidate_fingerprint(baseline: str) -> str:
    return "sha256:" + hashlib.sha256(("mirai.video_warmup_pruning.v1\0" + baseline).encode()).hexdigest()


def require_warmup_pruning_evidence(module: torch.nn.Module) -> None:
    """Gate deployment on paired held-out observations for this exact state."""
    from mirai.core.features import load_routing_topology_evidence

    path = Path(__file__).resolve().parents[4] / "agent/evidence/dynamic_expert_folding_and_tier_cache.json"
    if not path.is_file():
        raise RuntimeError("Video warmup pruning requires registered paired held-out quality evidence.")
    evidence = load_routing_topology_evidence(path)
    if evidence.feature != "dynamic_expert_folding_and_tier_cache" or evidence.mean_quality_delta < 0:
        raise ValueError("Video warmup pruning evidence is invalid or shows a quality regression.")
    baseline = model_state_fingerprint(module)
    if (evidence.baseline_artifact_fingerprint != baseline
            or evidence.candidate_artifact_fingerprint != warmup_candidate_fingerprint(baseline)):
        raise ValueError("Video warmup pruning evidence does not match the loaded model and policy.")


def module_version_signature(module: torch.nn.Module) -> tuple[tuple[str, int, int], ...]:
    """Detect normal tensor replacement and in-place updates during a generation."""
    tensors = list(module.named_parameters()) + list(module.named_buffers())
    return tuple((name, id(value), value._version) for name, value in tensors)


@dataclass(frozen=True)
class ProjectorLineage:
    weight_fingerprint: str
    adapter_fingerprint: str
    calibration_fingerprint: str
    layer: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.weight_fingerprint, self.adapter_fingerprint,
            self.calibration_fingerprint, self.layer,
        )):
            raise ValueError("Projector lineage requires nonempty fingerprints and layer.")


@dataclass(frozen=True)
class ScalarProjectorArtifact:
    """Per-source/target scalar and squared-error calibration, schema v1."""

    lineage: ProjectorLineage
    scales: tuple[tuple[float, ...], ...]
    errors: tuple[tuple[float, ...], ...]
    samples: int

    def __post_init__(self) -> None:
        size = len(self.scales)
        if type(self.samples) is not int or self.samples < 1 or size < 1 or len(self.errors) != size:
            raise ValueError("Projector artifact requires samples and square matrices.")
        if any(len(row) != size for row in (*self.scales, *self.errors)):
            raise ValueError("Projector artifact matrices must be square and agree.")
        if any(not math.isfinite(float(value)) for row in self.scales for value in row):
            raise ValueError("Projector scales must be finite.")
        if any(not math.isfinite(float(value)) or float(value) < 0 for row in self.errors for value in row):
            raise ValueError("Projector errors must be finite and nonnegative.")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "lineage": vars(self.lineage),
            "scales": [list(row) for row in self.scales],
            "errors": [list(row) for row in self.errors],
            "samples": self.samples,
        }

    @classmethod
    def from_mapping(cls, payload: dict[str, Any], *, expected: ProjectorLineage) -> ScalarProjectorArtifact:
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported projector artifact schema.")
        lineage = ProjectorLineage(**payload["lineage"])
        if lineage != expected:
            raise ValueError("Projector artifact lineage mismatch.")
        return cls(lineage, tuple(tuple(map(float, row)) for row in payload["scales"]),
                   tuple(tuple(map(float, row)) for row in payload["errors"]), payload["samples"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_mapping(), sort_keys=True, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, expected: ProjectorLineage) -> ScalarProjectorArtifact:
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")), expected=expected)


def calibrate_scalar_projectors(
    outputs: torch.Tensor, *, lineage: ProjectorLineage, max_experts: int,
) -> ScalarProjectorArtifact:
    """Fit target-output scalars on common inputs, with an explicit expert bound.

    ``outputs`` is [expert, sample, channel]. The resulting row is the source
    and the column is the retained target. Zero-energy targets are rejected.
    """
    if outputs.ndim != 3 or not outputs.is_floating_point() or outputs.shape[1] < 1 or outputs.shape[2] < 1:
        raise ValueError("Calibration requires floating [expert, sample, channel] outputs.")
    experts = int(outputs.shape[0])
    if type(max_experts) is not int or max_experts < 1 or not 1 <= experts <= max_experts:
        raise ValueError("Calibration exceeds its explicit expert bound.")
    values = outputs.detach().to(device="cpu", dtype=torch.float64).reshape(experts, -1)
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Calibration outputs must be finite.")
    products = values @ values.T
    energy = torch.diagonal(products)
    if bool((energy <= 0).any()):
        raise ValueError("Scalar-projector targets must have nonzero energy.")
    scales = products / energy.unsqueeze(0)
    errors = (energy.unsqueeze(1) - 2 * scales * products + scales.square() * energy.unsqueeze(0))
    errors = (errors / values.shape[1]).clamp_min(0)
    return ScalarProjectorArtifact(
        lineage, tuple(tuple(row) for row in scales.tolist()),
        tuple(tuple(row) for row in errors.tolist()), int(outputs.shape[1]),
    )


def fold_routes_reference(
    scores: torch.Tensor, indices: torch.Tensor, retained: tuple[int, ...],
    artifact: ScalarProjectorArtifact,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace excluded route slots by the best calibrated retained output.

    Duplicate targets remain separate slots and their weighted outputs add.
    The fully retained path returns the original tensors unchanged.
    """
    size = len(artifact.scales)
    if (indices.ndim != 2 or scores.shape != indices.shape or indices.device != scores.device
            or indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Folding requires matching token-major integer routes and scores.")
    if not retained or tuple(sorted(set(retained))) != retained or any(i < 0 or i >= size for i in retained):
        raise ValueError("Retained experts must be sorted, unique and in range.")
    if indices.numel() and bool(((indices < 0) | (indices >= size)).any()):
        raise ValueError("Folding received an out-of-range expert.")
    if len(retained) == size:
        return scores, indices
    destination, factor = [], []
    for source in range(size):
        target = source if source in retained else min(retained, key=lambda x: (artifact.errors[source][x], x))
        destination.append(target)
        factor.append(1.0 if source == target else artifact.scales[source][target])
    if not scores.is_floating_point() or any(abs(value) > torch.finfo(scores.dtype).max for value in factor):
        raise ValueError("Projector scales are not representable in the route-score dtype.")
    target_table = torch.tensor(destination, device=indices.device, dtype=indices.dtype)
    scale_table = torch.tensor(factor, device=scores.device, dtype=scores.dtype)
    if not bool(torch.isfinite(scale_table).all()):
        raise ValueError("Projector scales are not representable in the route-score dtype.")
    lookup = indices.long()
    folded_scores = scores * scale_table[lookup]
    if not bool(torch.isfinite(folded_scores).all()):
        raise ValueError("Scalar folding produced non-finite route scores.")
    return folded_scores, target_table[lookup]


def _sha256_fingerprint(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 71 and value.startswith("sha256:")
            and all(char in "0123456789abcdef" for char in value[7:]))


@dataclass(frozen=True)
class ScalarFoldingLayer:
    """One layer's retained experts and calibration for a fixed native layout."""

    layout: dict[str, Any]
    retained: tuple[int, ...]
    projector: ScalarProjectorArtifact

    def __post_init__(self) -> None:
        count = len(self.projector.scales)
        if (not isinstance(self.layout, dict) or self.layout.get("num_experts") != count
                or not self.retained or any(type(value) is not int for value in self.retained)
                or tuple(sorted(set(self.retained))) != self.retained
                or any(value < 0 or value >= count for value in self.retained)):
            raise ValueError("Invalid scalar-folding layer layout or retained expert IDs.")

    def to_mapping(self) -> dict[str, Any]:
        return {"layout": self.layout, "retained": list(self.retained), "projector": self.projector.to_mapping()}


@dataclass(frozen=True)
class ScalarFoldingBundle:
    """Complete layer map bound to model tensors, adapter state and calibration."""

    baseline_fingerprint: str
    adapter_fingerprint: str
    calibration_fingerprint: str
    layers: dict[str, ScalarFoldingLayer]

    def __post_init__(self) -> None:
        if (not all(_sha256_fingerprint(value) for value in (
                self.baseline_fingerprint, self.adapter_fingerprint, self.calibration_fingerprint))
                or not isinstance(self.layers, dict) or not self.layers):
            raise ValueError("Scalar folding requires model, adapter and calibration SHA-256 lineage and layers.")
        for name, layer in self.layers.items():
            expected = ProjectorLineage(self.baseline_fingerprint, self.adapter_fingerprint,
                                        self.calibration_fingerprint, name)
            if not isinstance(name, str) or not name or not isinstance(layer, ScalarFoldingLayer):
                raise ValueError("Invalid scalar-folding layer entry.")
            if layer.projector.lineage != expected:
                raise ValueError("Scalar-folding projector lineage mismatch.")

    def to_mapping(self) -> dict[str, Any]:
        return {"schema_version": 1, "baseline_fingerprint": self.baseline_fingerprint,
                "adapter_fingerprint": self.adapter_fingerprint,
                "calibration_fingerprint": self.calibration_fingerprint,
                "layers": {name: layer.to_mapping() for name, layer in sorted(self.layers.items())}}

    def fingerprint(self) -> str:
        encoded = json.dumps(self.to_mapping(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_mapping(), sort_keys=True, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, baseline: str, adapter: str,
             layout: dict[str, dict[str, Any]]) -> ScalarFoldingBundle:
        counts = [row.get("num_experts") for row in layout.values()]
        if (not counts or len(counts) > 256 or any(type(n) is not int or not 1 <= n <= 512 for n in counts)
                or sum(n * n for n in counts) > 8_000_000):
            raise ValueError("Scalar-folding runtime layout exceeds the artifact bounds.")
        max_bytes = min(512 * 1024 * 1024, 1024 * 1024 + 64 * sum(n * n for n in counts))
        source = Path(path)
        if source.stat().st_size > max_bytes:
            raise ValueError("Scalar-folding bundle exceeds the layout-dependent size bound.")
        with source.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("Scalar-folding bundle exceeds the layout-dependent size bound.")

        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Scalar-folding bundle contains duplicate keys.")
                result[key] = value
            return result

        payload = json.loads(raw, object_pairs_hook=unique_object)
        if (not isinstance(payload, dict) or set(payload) != {"schema_version", "baseline_fingerprint",
                "adapter_fingerprint", "calibration_fingerprint", "layers"}
                or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
                or payload["baseline_fingerprint"] != baseline or payload["adapter_fingerprint"] != adapter
                or not _sha256_fingerprint(payload["calibration_fingerprint"])
                or not isinstance(payload["layers"], dict) or set(payload["layers"]) != set(layout)):
            raise ValueError("Scalar-folding bundle schema, lineage or layer coverage mismatch.")
        layers = {}
        for name, row in payload["layers"].items():
            if (not isinstance(row, dict) or set(row) != {"layout", "retained", "projector"}
                    or json.dumps(row["layout"], sort_keys=True) != json.dumps(layout[name], sort_keys=True)
                    or not isinstance(row["retained"], list)
                    or not isinstance(row["projector"], dict)):
                raise ValueError("Scalar-folding layer layout or schema mismatch.")
            projector_row = row["projector"]
            count = layout[name]["num_experts"]
            if (set(projector_row) != {"schema_version", "lineage", "scales", "errors", "samples"}
                    or any(not isinstance(projector_row.get(key), list) or len(projector_row[key]) != count
                           or any(not isinstance(values, list) or len(values) != count
                                  or any(type(value) not in (int, float) for value in values)
                                  for values in projector_row[key]) for key in ("scales", "errors"))):
                raise ValueError("Scalar-folding projector dimensions or values are invalid.")
            expected = ProjectorLineage(baseline, adapter, payload["calibration_fingerprint"], name)
            try:
                projector = ScalarProjectorArtifact.from_mapping(projector_row, expected=expected)
                layers[name] = ScalarFoldingLayer(row["layout"], tuple(row["retained"]), projector)
            except (KeyError, TypeError, OverflowError) as exc:
                raise ValueError("Invalid scalar-folding projector artifact.") from exc
        return cls(baseline, adapter, payload["calibration_fingerprint"], layers)


def scalar_folding_candidate_fingerprint(bundle: ScalarFoldingBundle) -> str:
    """Bind evidence to the exact bundle and deterministic minimum-error policy."""
    payload = "mirai.scalar_expert_folding.min_error.v1\0" + bundle.fingerprint()
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def scalar_folding_baseline_fingerprint(bundle: ScalarFoldingBundle) -> str:
    payload = ("mirai.scalar_expert_folding.baseline.v1\0" + bundle.baseline_fingerprint
               + "\0" + bundle.adapter_fingerprint)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def require_scalar_folding_evidence(bundle: ScalarFoldingBundle) -> None:
    from mirai.core.features import load_routing_topology_evidence

    path = Path(__file__).resolve().parents[4] / "agent/evidence/scalar_expert_folding.json"
    if not path.is_file():
        raise RuntimeError("Scalar folding requires registered paired held-out quality evidence.")
    evidence = load_routing_topology_evidence(path)
    if (evidence.feature != "scalar_expert_folding" or evidence.mean_quality_delta < 0
            or not _sha256_fingerprint(evidence.held_out_split_fingerprint)
            or evidence.held_out_split_fingerprint == bundle.calibration_fingerprint
            or evidence.baseline_artifact_fingerprint != scalar_folding_baseline_fingerprint(bundle)
            or evidence.candidate_artifact_fingerprint != scalar_folding_candidate_fingerprint(bundle)):
        raise ValueError("Scalar-folding evidence does not match the model and bundle or shows a quality regression.")


class VideoWarmupPruner:
    """Accumulate two complete visits per branch/layer, then keep half by count."""

    def __init__(self) -> None:
        self._states: dict[tuple[str, str], tuple[int, torch.Tensor]] = {}

    def state_dict(self, *, prompt_fingerprint: str, weight_fingerprint: str,
                   adapter_fingerprint: str) -> dict[str, Any]:
        lineage = (prompt_fingerprint, weight_fingerprint, adapter_fingerprint)
        if any(not isinstance(value, str) or not value.strip() for value in lineage):
            raise ValueError("Warmup state requires prompt, weight and adapter fingerprints.")
        return {
            "schema_version": 1,
            "prompt_fingerprint": prompt_fingerprint,
            "weight_fingerprint": weight_fingerprint,
            "adapter_fingerprint": adapter_fingerprint,
            "states": [
                {"layer": layer, "branch": branch, "step": step, "counts": counts.cpu().tolist()}
                for (layer, branch), (step, counts) in sorted(self._states.items())
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], *, prompt_fingerprint: str,
                        weight_fingerprint: str, adapter_fingerprint: str,
                        device: torch.device, max_layers: int, max_experts: int) -> VideoWarmupPruner:
        expected = (prompt_fingerprint, weight_fingerprint, adapter_fingerprint)
        if any(not isinstance(value, str) or not value.strip() for value in expected):
            raise ValueError("Warmup state requires prompt, weight and adapter fingerprints.")
        if state.get("schema_version") != 1 or tuple(state.get(key) for key in (
            "prompt_fingerprint", "weight_fingerprint", "adapter_fingerprint"
        )) != expected:
            raise ValueError("Warmup state lineage or schema mismatch.")
        rows = state.get("states")
        if (type(max_layers) is not int or max_layers < 1 or type(max_experts) is not int or max_experts < 1
                or not isinstance(rows, list) or len(rows) > 2 * max_layers):
            raise ValueError("Warmup state exceeds its explicit bounds.")
        instance = cls()
        for row in rows:
            layer, branch, step, counts = row["layer"], row["branch"], row["step"], row["counts"]
            key = (layer, branch)
            if (not isinstance(layer, str) or not layer or branch not in {"cond", "uncond"}
                    or type(step) is not int or step < 0 or key in instance._states
                    or not isinstance(counts, list) or not 1 <= len(counts) <= max_experts
                    or any(type(value) is not int or not 0 <= value < 2**63 for value in counts)):
                raise ValueError("Invalid warmup state entry.")
            instance._states[key] = (step, torch.tensor(counts, dtype=torch.int64, device=device))
        if len({layer for layer, _branch in instance._states}) > max_layers:
            raise ValueError("Warmup state exceeds its layer bound.")
        return instance

    def observe(self, layer: str, branch: str, step: int, indices: torch.Tensor,
                num_experts: int) -> torch.Tensor | None:
        if not layer or branch not in {"cond", "uncond"} or type(step) is not int or step < 0:
            raise ValueError("Invalid warmup route lineage or step.")
        if (indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64)
                or type(num_experts) is not int or num_experts < 1):
            raise ValueError("Warmup requires token-major integer routes and an expert count.")
        key = (layer, branch)
        previous = self._states.get(key)
        if (previous is None and step != 0) or (previous is not None and step != previous[0] + 1):
            raise ValueError("Warmup requires one ordered route visit per step.")
        counts = torch.zeros(num_experts, dtype=torch.int64, device=indices.device) if previous is None else previous[1]
        if counts.numel() != num_experts or counts.device != indices.device:
            raise ValueError("Warmup expert layout changed within a generation.")
        if step < 2:
            flat = indices.reshape(-1).long()
            counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=counts.dtype))
        self._states[key] = (step, counts)
        if step < 2:
            return None
        # Stable descending sort gives lower expert indices precedence on ties.
        order = torch.argsort(counts, descending=True, stable=True)
        mask = torch.zeros(num_experts, dtype=torch.bool, device=indices.device)
        mask[order[:max(1, (num_experts + 1) // 2)]] = True
        return mask


def run_pruned_reference(owner: Any, tokens: torch.Tensor, scores: torch.Tensor,
                         indices: torch.Tensor, retained: torch.Tensor) -> torch.Tensor:
    """Execute retained route rows through the owner's existing packed cache."""
    output = torch.zeros_like(tokens, dtype=torch.float32)
    for expert in range(int(owner.num_experts)):
        assignments = torch.nonzero((indices == expert) & retained[expert], as_tuple=False)
        if assignments.numel() == 0:
            continue
        token_indices, route_slots = assignments[:, 0], assignments[:, 1]
        selected = tokens.index_select(0, token_indices).unsqueeze(0)
        expert_ids = torch.tensor([expert], device=tokens.device, dtype=torch.long)
        values = owner._run_expert_chunk(selected, [expert], expert_ids, device=tokens.device)[0]
        weights = scores[token_indices, route_slots].float().unsqueeze(1)
        output.index_add_(0, token_indices, values.float() * weights)
    return output.to(tokens.dtype)
