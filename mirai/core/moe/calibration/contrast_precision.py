"""Joint expert distortion and coupled, byte-constrained precision search.

Contrast calibration follows the power/Jeffreys-divergence construction of
https://arxiv.org/abs/2610.20353. The two-stage search follows
https://arxiv.org/abs/2608.30564.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Callable, Mapping, Sequence

from mirai.core.moe.calibration.precision import _FORMAT_BITS
from mirai.core.moe.calibration.precision import TensorPrecisionAssignment
from mirai.core.moe.calibration.precision import TensorPrecisionPlan

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


PROJECTIONS = ("w1", "w2", "w3")


@dataclass(frozen=True)
class RouteCancellationAudit:
    """FP32 comparison of router logits, scores and selected expert indices."""

    reference_logits: object
    transformed_logits: object
    reference_scores: object
    transformed_scores: object
    reference_indices: object
    transformed_indices: object
    max_logit_error: float
    max_score_error: float
    indices_equal: bool


def audit_adaln_router_cancellation(
    normalized: object, modulation_scale: object, modulation_shift: object,
    router_weight: object, channel_scale: object, *, top_k: int,
    score_function: str = "softmax", correction_bias: object | None = None,
) -> RouteCancellationAudit:
    """Check whether inverse router columns cancel a pre-AdaLN scale in FP32.

    This tests the same input on both paths. A dynamic additive modulation is
    not scaled by changing only the RMSNorm weight, so cancellation is not
    generally valid. The selected indices include router choice bias.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("Router cancellation auditing requires torch.")
    norm = torch.as_tensor(normalized).detach().to(device="cpu", dtype=torch.float32)
    scale = torch.as_tensor(channel_scale).detach().to(device="cpu", dtype=torch.float32)
    gain = torch.as_tensor(modulation_scale).detach().to(device="cpu", dtype=torch.float32)
    shift = torch.as_tensor(modulation_shift).detach().to(device="cpu", dtype=torch.float32)
    weight = torch.as_tensor(router_weight).detach().to(device="cpu", dtype=torch.float32)
    if norm.ndim < 2 or not norm.numel() or weight.ndim != 2 or scale.ndim != 1:
        raise ValueError("Router cancellation requires nonempty tokens, matrix and channel scale.")
    if norm.shape[-1] != scale.numel() or weight.shape[-1] != scale.numel():
        raise ValueError("Router cancellation channel dimensions do not match.")
    if int(top_k) <= 0 or int(top_k) > weight.shape[0]:
        raise ValueError("Router cancellation top_k is out of range.")
    if any(not bool(torch.isfinite(value).all().item()) for value in (norm, scale, gain, shift, weight)) or bool((scale <= 0).any().item()):
        raise ValueError("Router cancellation inputs must be finite and channel scales positive.")
    reference = F.linear(norm * gain + shift, weight)
    transformed = F.linear(norm * scale * gain + shift, weight / scale.unsqueeze(0))
    if score_function == "softmax":
        reference_scores = reference.softmax(dim=-1)
        transformed_scores = transformed.softmax(dim=-1)
    elif score_function == "sigmoid":
        reference_scores = reference.sigmoid()
        transformed_scores = transformed.sigmoid()
    else:
        raise ValueError("Router score function must be softmax or sigmoid.")
    bias = torch.zeros(weight.shape[0], dtype=torch.float32) if correction_bias is None else torch.as_tensor(correction_bias).detach().to(device="cpu", dtype=torch.float32)
    if bias.shape != (weight.shape[0],) or not bool(torch.isfinite(bias).all().item()):
        raise ValueError("Router correction bias must be a finite expert vector.")
    reference_indices = (reference_scores + bias).topk(int(top_k), dim=-1, sorted=False).indices
    transformed_indices = (transformed_scores + bias).topk(int(top_k), dim=-1, sorted=False).indices
    return RouteCancellationAudit(
        reference, transformed, reference_scores, transformed_scores,
        reference_indices, transformed_indices,
        float((reference - transformed).abs().max().item()),
        float((reference_scores - transformed_scores).abs().max().item()),
        bool(torch.equal(reference_indices, transformed_indices)),
    )


class RoutedExpertSamples:
    """Keep the first bounded routed inputs per expert and count all routes."""

    def __init__(self, *, num_experts: int, input_dim: int, rows_per_expert: int) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("Expert precision calibration requires torch.")
        if min(num_experts, input_dim, rows_per_expert) <= 0:
            raise ValueError("Routed sample dimensions and limit must be positive.")
        self.num_experts = int(num_experts)
        self.input_dim = int(input_dim)
        self.rows_per_expert = int(rows_per_expert)
        self.counts = [0] * self.num_experts
        self._rows: list[list[object]] = [[] for _ in range(self.num_experts)]
        self._saved = [0] * self.num_experts
        self.recording = True

    @property
    def max_bytes(self) -> int:
        return self.num_experts * self.input_dim * self.rows_per_expert * 4

    def record(self, expert_id: int, projections: str | tuple[str, ...], inputs: object) -> None:
        if not self.recording:
            return
        names = (projections,) if isinstance(projections, str) else tuple(projections)
        if "w1" not in names:
            return
        index = int(expert_id)
        if index < 0 or index >= self.num_experts:
            raise IndexError("Routed sample expert index is out of range.")
        value = torch.as_tensor(inputs).detach()
        if value.ndim < 2 or value.shape[-1] != self.input_dim:
            raise ValueError("Routed sample input dimension is inconsistent.")
        flat = value.reshape(-1, self.input_dim)
        if not bool(torch.isfinite(flat).all().item()):
            raise ValueError("Routed samples must be finite.")
        self.counts[index] += int(flat.shape[0])
        take = min(self.rows_per_expert - self._saved[index], int(flat.shape[0]))
        if take > 0:
            self._rows[index].append(flat[:take].to(device="cpu", dtype=torch.float32).clone())
            self._saved[index] += take

    def inputs(self, expert_id: int) -> object:
        index = int(expert_id)
        if index < 0 or index >= self.num_experts:
            raise IndexError("Routed sample expert index is out of range.")
        if not self._rows[index]:
            raise ValueError(
                f"No calibration inputs were routed to expert {index}; "
                "increase calibration steps or use a better-covered calibration set."
            )
        return torch.cat(self._rows[index], dim=0)


def reference_expert_output(inputs: object, weights: Mapping[str, object], spec: object) -> object:
    """Execute a declared gated MLP on CPU for joint error measurement."""
    if not getattr(spec, "uses_gated_product", False):
        raise ValueError("Joint calibration requires a gated provider MLP or reference callback.")
    try:
        gate = spec.tensor_for_role("gate")
        up = spec.tensor_for_role("up")
        down = spec.tensor_for_role("down")
    except (AttributeError, KeyError) as exc:
        raise ValueError("Provider expert MLP roles are incomplete.") from exc
    if {gate, up, down} != set(PROJECTIONS):
        raise ValueError("Provider expert MLP roles do not match precision projections.")
    primary = F.linear(inputs, weights[gate])
    activation = getattr(spec, "activation", "")
    if activation == "silu":
        primary = F.silu(primary)
    elif activation == "gelu":
        primary = F.gelu(primary)
    elif activation == "relu":
        primary = F.relu(primary)
    elif activation != "identity":
        raise ValueError("Provider expert activation requires a reference callback.")
    return F.linear(primary * F.linear(inputs, weights[up]), weights[down])


def target_projection_workspace_bytes(target: object, numel: int, quant_format: str) -> int:
    from mirai.core.models.compressed_weights.quantization.sensitivity import projection_pack_workspace_bytes

    if target.reconstruct_projection is None:
        return projection_pack_workspace_bytes(numel, quant_format)
    estimate = getattr(target, "reconstruct_workspace_bytes", None)
    if not callable(estimate):
        raise ValueError("Custom projection reconstruction must declare a workspace estimate.")
    result = int(estimate(numel, quant_format))
    if result <= 0:
        raise ValueError("Projection reconstruction workspace estimate must be positive.")
    return result


def measure_joint_candidates(
    target: object, samples: RoutedExpertSamples, *, formats: Sequence[str],
    execution_spec: object, max_workspace_bytes: int,
    unobserved_fallback_format: str | None = None,
) -> dict[int, tuple[JointPrecisionCandidate, ...]]:
    """Measure every candidate triple against the nonlinear CPU expert output."""
    from mirai.core.models.compressed_weights.quantization.sensitivity import (
        reconstruct_projection_format,
    )

    candidate_formats = tuple(dict.fromkeys(str(value).strip().lower() for value in formats))
    if not candidate_formats or max_workspace_bytes <= 0:
        raise ValueError("Joint measurement requires candidate formats and a workspace bound.")
    fallback_fmt = (
        None
        if unobserved_fallback_format is None
        else str(unobserved_fallback_format).strip().lower()
    )
    if fallback_fmt is not None and fallback_fmt not in candidate_formats:
        raise ValueError(f"Unobserved fallback format '{fallback_fmt}' is not in candidate formats.")
    callback = getattr(target, "joint_expert_reference", None)
    if callback is None:
        if execution_spec is None:
            raise ValueError("Provider has no joint expert reference or execution specification.")
        callback = lambda inputs, weights: reference_expert_output(inputs, weights, execution_spec)
    result: dict[int, tuple[JointPrecisionCandidate, ...]] = {}
    for expert_id in range(samples.num_experts):
        source = {key: torch.as_tensor(target.weights[key]).detach()[expert_id] for key in PROJECTIONS}
        if int(samples.counts[expert_id]) == 0 and fallback_fmt is not None:
            fallback_sizes: dict[str, int] = {}
            with torch.no_grad():
                for projection in PROJECTIONS:
                    packing_source = (
                        source[projection].to(device="cpu")
                        if target.reconstruct_projection is None
                        else source[projection]
                    )
                    _restored, stored = reconstruct_projection_format(
                        packing_source,
                        quant_format=fallback_fmt,
                        projection=projection,
                        reconstruct_projection=target.reconstruct_projection,
                    )
                    fallback_sizes[projection] = int(stored)
            result[expert_id] = (
                JointPrecisionCandidate(
                    target.name,
                    expert_id,
                    (fallback_fmt, fallback_fmt, fallback_fmt),
                    tuple(fallback_sizes[key] for key in PROJECTIONS),
                    0.0,
                ).validate(),
            )
            continue
        inputs = samples.inputs(expert_id)
        workspace = sum(int(value.numel()) * 4 * (len(candidate_formats) + 1) for value in source.values())
        workspace += int(inputs.numel()) * 4
        workspace += max(
            target_projection_workspace_bytes(target, value.numel(), fmt)
            for value in source.values() for fmt in candidate_formats
        )
        if workspace > max_workspace_bytes:
            raise ValueError("Joint expert measurement exceeds the workspace bound.")
        original = {key: value.to(device="cpu", dtype=torch.float32) for key, value in source.items()}
        with torch.no_grad():
            baseline = torch.as_tensor(callback(inputs, original)).detach().float()
            if not baseline.numel() or not bool(torch.isfinite(baseline).all().item()):
                raise ValueError("Expert reference produced invalid baseline output.")
            decoded: dict[str, dict[str, object]] = {}
            sizes: dict[str, dict[str, int]] = {}
            for projection in PROJECTIONS:
                decoded[projection] = {}
                sizes[projection] = {}
                for quant_format in candidate_formats:
                    packing_source = (
                        source[projection].to(device="cpu")
                        if target.reconstruct_projection is None
                        else source[projection]
                    )
                    restored, stored = reconstruct_projection_format(
                        packing_source, quant_format=quant_format, projection=projection,
                        reconstruct_projection=target.reconstruct_projection,
                    )
                    decoded[projection][quant_format] = restored.to(device="cpu", dtype=torch.float32)
                    sizes[projection][quant_format] = stored
            choices = []
            for configuration in product(candidate_formats, repeat=3):
                reconstructed = {key: decoded[key][fmt] for key, fmt in zip(PROJECTIONS, configuration, strict=True)}
                candidate = torch.as_tensor(callback(inputs, reconstructed)).detach().float()
                if candidate.shape != baseline.shape or not bool(torch.isfinite(candidate).all().item()):
                    raise ValueError("Expert reference produced invalid candidate output.")
                distortion = float((candidate - baseline).square().mean().item())
                choices.append(JointPrecisionCandidate(
                    target.name, expert_id, configuration,
                    tuple(sizes[key][fmt] for key, fmt in zip(PROJECTIONS, configuration, strict=True)),
                    distortion,
                ).validate())
        result[expert_id] = tuple(choices)
    return result


@dataclass(frozen=True)
class JointPrecisionCandidate:
    """One expert's jointly evaluated gate, down and up representations."""

    module_name: str
    expert_id: int
    formats: tuple[str, str, str]
    projection_bytes: tuple[int, int, int]
    distortion: float

    @property
    def stored_bytes(self) -> int:
        return sum(self.projection_bytes)

    def validate(self) -> JointPrecisionCandidate:
        if (
            not self.module_name
            or self.expert_id < 0
            or len(self.formats) != 3
            or len(self.projection_bytes) != 3
            or any(not item for item in self.formats)
            or any(item <= 0 for item in self.projection_bytes)
            or not math.isfinite(self.distortion)
            or self.distortion < 0
        ):
            raise ValueError("Invalid joint precision candidate.")
        return self


@dataclass(frozen=True)
class BlockPrecisionCandidate:
    """A complete expert allocation on one block's byte/distortion frontier."""

    module_name: str
    experts: tuple[JointPrecisionCandidate, ...]
    stored_bytes: int
    distortion: float


def contrast_calibrated_weights(
    sensitivities: Sequence[float], *, target: float = 1.0,
) -> tuple[tuple[float, ...], float]:
    """Normalize nonnegative sensitivities with a fitted Jeffreys contrast.

    For positive support, q is proportional to sensitivity**(2*exponent).
    The exponent is fitted to J(q, uniform) = target. Equal values have no
    identifiable contrast and receive equal weight; zero values stay zero.
    """
    values = tuple(float(value) for value in sensitivities)
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Sensitivities must be a non-empty, non-negative finite sequence.")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Contrast target must be finite and positive.")
    positive = [math.log(value) for value in values if value > 0]
    if not positive:
        return tuple(1.0 for _ in values), 0.0
    if len(positive) == 1 or max(positive) == min(positive):
        scale = len(values) / len(positive)
        return tuple(scale if value > 0 else 0.0 for value in values), 0.0

    def divergence(exponent: float) -> float:
        logits = [2.0 * exponent * value for value in positive]
        shift = max(logits)
        exp_logits = [math.exp(value - shift) for value in logits]
        logsum = shift + math.log(sum(exp_logits))
        logs = [value - logsum for value in logits]
        uniform = 1.0 / len(logs)
        return sum((math.exp(v) - uniform) * (v + math.log(len(logs))) for v in logs)

    low, high = 0.0, 1.0
    while divergence(high) < target and high < 1e12:
        high *= 2.0
    if divergence(high) < target:
        raise ValueError("Contrast target cannot be reached numerically.")
    for _ in range(80):
        mid = (low + high) / 2.0
        if divergence(mid) < target:
            low = mid
        else:
            high = mid
    exponent = (low + high) / 2.0
    maximum = max(positive)
    raw = [math.exp(exponent * (math.log(value) - maximum)) if value > 0 else 0.0 for value in values]
    factor = len(values) / sum(raw)
    return tuple(value * factor for value in raw), exponent


def frequency_sensitivity_agreement(
    frequencies: Sequence[int | float], sensitivities: Sequence[float],
) -> dict[str, float | int | bool | None]:
    """Report tie-aware Kendall agreement; an undefined ranking is explicit."""
    if len(frequencies) != len(sensitivities) or not frequencies:
        raise ValueError("Frequency and sensitivity rankings must have equal nonzero length.")
    left = tuple(float(value) for value in frequencies)
    right = tuple(float(value) for value in sensitivities)
    if any(not math.isfinite(v) or v < 0 for v in (*left, *right)):
        raise ValueError("Frequency and sensitivity values must be finite and non-negative.")
    concordant = discordant = ties_left = ties_right = 0
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            a, b = left[i] - left[j], right[i] - right[j]
            if a == 0 and b == 0:
                continue
            if a == 0:
                ties_left += 1
            elif b == 0:
                ties_right += 1
            elif a * b > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    denominator = math.sqrt((total + ties_left) * (total + ties_right))
    tau = (concordant - discordant) / denominator if denominator else None
    return {
        "kendall_tau_b": tau,
        "comparable_pairs": total,
        "low_agreement": tau is not None and tau < 0.25,
    }


def block_pareto_frontier(
    candidates: Mapping[int, Sequence[JointPrecisionCandidate]],
    weights: Mapping[int, float],
    *,
    budget_bytes: int,
    max_states: int = 4096,
    max_workspace_bytes: int | None = None,
) -> tuple[BlockPrecisionCandidate, ...]:
    """Exactly prune dominated partial states, or fail at the state bound."""
    if not candidates or sorted(candidates) != list(range(len(candidates))):
        raise ValueError("Block candidates must cover contiguous expert IDs.")
    if set(candidates) != set(weights) or budget_bytes <= 0 or max_states <= 0:
        raise ValueError("Block weights, budget or frontier bound are invalid.")
    states: list[tuple[int, float, tuple[JointPrecisionCandidate, ...]]] = [(0, 0.0, ())]
    name = ""
    for expert_id in sorted(candidates):
        weight = float(weights[expert_id])
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Expert contrast weights must be finite and non-negative.")
        choices = sorted((item.validate() for item in candidates[expert_id]), key=lambda item: (item.stored_bytes, item.distortion, item.formats))
        if not choices or any(item.expert_id != expert_id for item in choices):
            raise ValueError("Expert candidates are empty or misidentified.")
        name = name or choices[0].module_name
        if any(item.module_name != name for item in choices):
            raise ValueError("A block frontier cannot combine different modules.")
        if len(states) * len(choices) > max_states * 1024:
            raise ValueError("Block frontier expansion exceeds its bounded workspace.")
        if max_workspace_bytes is not None and len(states) * len(choices) * (128 + 8 * len(candidates)) > max_workspace_bytes:
            raise ValueError("Block frontier expansion exceeds the workspace byte bound.")
        expanded = [
            (used + item.stored_bytes, error + weight * item.distortion, selected + (item,))
            for used, error, selected in states
            for item in choices
            if used + item.stored_bytes <= budget_bytes
        ]
        if not expanded:
            raise ValueError("Byte budget cannot fit the block candidates.")
        expanded.sort(key=lambda row: (row[0], row[1], tuple(item.formats for item in row[2])))
        states = []
        best_error = math.inf
        for row in expanded:
            if row[1] < best_error:
                states.append(row)
                best_error = row[1]
        if len(states) > max_states:
            raise ValueError("Block Pareto frontier exceeds max_states; increase the bound.")
    return tuple(BlockPrecisionCandidate(name, rows, used, error) for used, error, rows in states)


def coupled_model_search(
    frontiers: Sequence[Sequence[BlockPrecisionCandidate]],
    *,
    budget_bytes: int,
    score_model: Callable[[tuple[BlockPrecisionCandidate, ...]], float],
    beam_width: int = 16,
    max_model_evaluations: int = 512,
) -> tuple[tuple[BlockPrecisionCandidate, ...], float]:
    """Bounded deterministic beam search scored on assembled model outputs."""
    choices = tuple(tuple(items) for items in frontiers)
    if not choices or any(not items for items in choices) or budget_bytes <= 0 or beam_width <= 0 or max_model_evaluations <= 0:
        raise ValueError("Coupled search requires nonempty frontiers and positive bounds.")
    if len({items[0].module_name for items in choices}) != len(choices):
        raise ValueError("Coupled search block names must be unique.")
    if any(any(item.module_name != items[0].module_name for item in items) for items in choices):
        raise ValueError("A frontier cannot contain multiple blocks.")
    minimum = tuple(min(items, key=lambda item: (item.stored_bytes, item.distortion)) for items in choices)
    if sum(item.stored_bytes for item in minimum) > budget_bytes:
        raise ValueError("Minimum model representation exceeds the byte budget.")
    beam: list[tuple[BlockPrecisionCandidate, ...]] = [()]
    final_scores: list[tuple[float, int, tuple[int, ...], tuple[BlockPrecisionCandidate, ...]]] = []
    evaluations = 0
    for index, options in enumerate(choices):
        ranked = []
        for prefix in beam:
            for option_index, option in enumerate(options):
                selected = prefix + (option,)
                assembled = selected + minimum[index + 1:]
                used = sum(item.stored_bytes for item in assembled)
                if used > budget_bytes:
                    continue
                if evaluations >= max_model_evaluations:
                    raise ValueError("Coupled search exceeds max_model_evaluations; increase the bound.")
                score = float(score_model(assembled))
                evaluations += 1
                if not math.isfinite(score) or score < 0:
                    raise ValueError("Model scorer returned an invalid distortion.")
                key = tuple(choices[i].index(item) for i, item in enumerate(selected))
                ranked.append((score, used, key, selected))
        if not ranked:
            raise ValueError("No feasible model allocation remains.")
        ranked.sort(key=lambda row: (row[0], row[1], row[2]))
        final_scores = ranked[:beam_width]
        beam = [row[3] for row in final_scores]
    return final_scores[0][3], final_scores[0][0]


def exhaustive_model_search_reference(
    frontiers: Sequence[Sequence[BlockPrecisionCandidate]],
    *,
    budget_bytes: int,
    score_model: Callable[[tuple[BlockPrecisionCandidate, ...]], float],
    max_combinations: int = 100000,
) -> tuple[tuple[BlockPrecisionCandidate, ...], float]:
    """Deterministic exhaustive reference for small, bounded CPU fixtures."""
    choices = tuple(tuple(items) for items in frontiers)
    if not choices or any(not items for items in choices) or math.prod(map(len, choices)) > max_combinations:
        raise ValueError("Reference search exceeds its combination bound or has no candidates.")
    best = None
    for indices in product(*(range(len(items)) for items in choices)):
        selected = tuple(choices[i][index] for i, index in enumerate(indices))
        used = sum(item.stored_bytes for item in selected)
        if used > budget_bytes:
            continue
        score = float(score_model(selected))
        if not math.isfinite(score) or score < 0:
            raise ValueError("Model scorer returned an invalid distortion.")
        candidate = (score, used, indices, selected)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    if best is None:
        raise ValueError("No feasible model allocation exists.")
    return best[3], best[0]


def _numeric_expert_map(values, *, name):
    if isinstance(values, Mapping):
        rows = {int(key): float(value) for key, value in values.items()}
    else:
        rows = {index: float(value) for index, value in enumerate(values)}
    if any(key < 0 for key in rows) or any(
        not math.isfinite(value) or value < 0.0 for value in rows.values()
    ):
        raise ValueError(f"{name} must contain finite non-negative values keyed by expert.")
    return rows


def _integer_expert_map(values, *, name):
    raw = values.values() if isinstance(values, Mapping) else values
    if any(int(value) != float(value) for value in raw):
        raise ValueError(f"{name} must contain integer counts.")
    if isinstance(values, Mapping):
        rows = {int(key): int(value) for key, value in values.items()}
    else:
        rows = {index: int(value) for index, value in enumerate(values)}
    if any(key < 0 for key in rows) or any(value < 0 for value in rows.values()):
        raise ValueError(f"{name} must contain non-negative counts keyed by expert.")
    return rows


def audit_rare_expert_ptq_degradation(
    quant_error,
    token_count,
    *,
    gate_weighted_quant_error=None,
    clip_count=None,
    selected_formats=None,
    rare_token_threshold=None,
    max_entries=256,
):
    """Audit whether selected-format quantization error concentrates on rare experts.

    ``token_count == 0`` is explicitly ``"unobserved"`` evidence, never zero
    error. Unobserved rows are excluded from correlations and error ratios.
    Without an explicit rare threshold, the median positive token count is the
    deterministic rare/common boundary.
    """
    errors = _numeric_expert_map(quant_error, name="quant_error")
    tokens = _integer_expert_map(token_count, name="token_count")
    if not tokens:
        raise ValueError("Rare-expert PTQ audit requires at least one expert count.")
    expert_ids = sorted(set(tokens) | set(errors))
    weighted = (
        _numeric_expert_map(gate_weighted_quant_error, name="gate_weighted_quant_error")
        if gate_weighted_quant_error is not None else {}
    )
    clips = _integer_expert_map(clip_count, name="clip_count") if clip_count is not None else {}
    formats = {}
    if selected_formats is not None:
        if isinstance(selected_formats, Mapping):
            formats = {int(key): value for key, value in selected_formats.items()}
        else:
            formats = {index: value for index, value in enumerate(selected_formats)}
    positive = sorted(count for count in tokens.values() if count > 0)
    if rare_token_threshold is None:
        threshold = float(positive[len(positive) // 2]) if positive else 0.0
    else:
        threshold = float(rare_token_threshold)
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("rare_token_threshold must be finite and non-negative.")

    entries = []
    observed_errors = []
    observed_counts = []
    rare_errors = []
    common_errors = []
    observed = unobserved = rare_count = 0
    for expert_id in expert_ids:
        count = int(tokens.get(expert_id, 0))
        error = errors.get(expert_id)
        if count > 0:
            if error is None:
                raise ValueError(f"Observed expert {expert_id} has no selected-plan quantization error.")
            observed += 1
            observed_errors.append(float(error))
            observed_counts.append(count)
            is_rare = count < threshold
            if is_rare:
                rare_count += 1
                rare_errors.append(float(error))
                status = "rare"
            else:
                common_errors.append(float(error))
                status = "observed"
        else:
            is_rare = False
            status = "unobserved"
            unobserved += 1
        entries.append({
            "expert_id": expert_id,
            "status": status,
            "token_count": count,
            "clip_count": clips.get(expert_id),
            "quant_error": float(error) if count > 0 and error is not None else None,
            "gate_weighted_quant_error": float(weighted[expert_id]) if count > 0 and expert_id in weighted else None,
            "selected_format": formats.get(expert_id),
            "rare": bool(is_rare),
        })
    tau = None
    comparable_pairs = 0
    if len(observed_errors) >= 2:
        agreement = frequency_sensitivity_agreement(observed_counts, observed_errors)
        tau = agreement["kendall_tau_b"]
        comparable_pairs = int(agreement["comparable_pairs"])
    rare_mean = sum(rare_errors) / len(rare_errors) if rare_errors else None
    common_mean = sum(common_errors) / len(common_errors) if common_errors else None
    ratio = None
    if rare_mean is not None and common_mean is not None and common_mean > 0.0:
        ratio = rare_mean / common_mean
    bound = max(0, int(max_entries))
    bounded = entries[:bound]
    return {
        "observed_experts": observed,
        "unobserved_experts": unobserved,
        "rare_expert_count": rare_count,
        "rare_token_threshold": threshold,
        "rare_to_common_error_ratio": ratio,
        "spearman_or_kendall_tau": tau,
        "kendall_comparable_pairs": comparable_pairs,
        "fallback_promoted_experts": [],
        "experts": bounded,
        "expert_entries_truncated": len(entries) - len(bounded),
    }


def _flatten_module_token_counts(token_counts, *, module_name="module"):
    if not isinstance(token_counts, Mapping):
        return {(str(module_name), index): int(value) for index, value in enumerate(token_counts)}
    flattened = {}
    nested = bool(token_counts) and all(isinstance(value, Mapping) for value in token_counts.values())
    if nested:
        for module, rows in token_counts.items():
            for expert_id, count in rows.items():
                flattened[(str(module), int(expert_id))] = int(count)
    else:
        for key, count in token_counts.items():
            if isinstance(key, tuple) and len(key) == 2:
                flattened[(str(key[0]), int(key[1]))] = int(count)
            else:
                flattened[(str(module_name), int(key))] = int(count)
    if any(count < 0 for count in flattened.values()):
        raise ValueError("Calibration token counts must be non-negative.")
    return flattened


def highest_precision_candidate_format(candidate_formats, *, stored_bytes=None):
    """Select highest precision by bits, then stored bytes, then input order."""
    formats = tuple(str(value).strip().lower() for value in candidate_formats)
    if not formats or any(value not in _FORMAT_BITS for value in formats):
        raise ValueError("candidate_formats must contain supported precision formats.")
    byte_costs = dict(stored_bytes or {})
    def rank(item):
        index, quant_format = item
        return (float(_FORMAT_BITS[quant_format]), int(byte_costs.get(quant_format, 0)), -index)
    return max(enumerate(formats), key=rank)[1]


def apply_min_calibration_coverage_fallback(
    token_counts,
    *,
    min_calibration_tokens,
    candidate_formats,
    minimum_expert_formats=None,
    stored_bytes=None,
    module_name="module",
):
    """Promote experts below the observed-token floor to highest precision.

    The strict ``<`` comparison includes zero-coverage experts. Returned floors
    are keyed ``(module_name, expert_id)`` for tensor-precision allocation, and
    every changed expert is recorded deterministically.
    """
    threshold = int(min_calibration_tokens)
    if threshold < 0:
        raise ValueError("min_calibration_tokens must be non-negative.")
    counts = _flatten_module_token_counts(token_counts, module_name=module_name)
    floors = {
        (str(module), int(expert)): str(quant_format).strip().lower()
        for (module, expert), quant_format in (minimum_expert_formats or {}).items()
    }
    highest = highest_precision_candidate_format(candidate_formats, stored_bytes=stored_bytes)
    promoted = []
    if threshold > 0:
        for key in sorted(counts, key=lambda item: (item[0], item[1])):
            count = counts[key]
            if count >= threshold:
                continue
            previous = floors.get(key)
            if previous == highest:
                continue
            floors[key] = highest
            promoted.append({
                "module_name": key[0],
                "expert_id": key[1],
                "token_count": int(count),
                "previous_format": previous,
                "fallback_format": highest,
            })
    return {
        "minimum_expert_formats": floors,
        "fallback_promoted_experts": promoted,
        "highest_precision_format": highest,
    }


def precision_plan_from_blocks(
    blocks: Sequence[BlockPrecisionCandidate], *, budget_bytes: int,
    dataset_snapshot_id: str, model_snapshot_id: str, config_snapshot_id: str,
    source_weight_fingerprint: str, weights: Mapping[tuple[str, int], float],
) -> TensorPrecisionPlan:
    assignments = []
    for block in blocks:
        for expert in block.experts:
            weighted = expert.distortion * weights[(block.module_name, expert.expert_id)]
            for projection, quant_format, size in zip(PROJECTIONS, expert.formats, expert.projection_bytes, strict=True):
                assignments.append(TensorPrecisionAssignment(
                    block.module_name, expert.expert_id, projection, quant_format,
                    size, weighted / 3.0,
                ))
    return TensorPrecisionPlan(
        schema_version=2, assignments=tuple(assignments),
        estimated_bytes=sum(item.stored_bytes for item in assignments),
        weighted_error=sum(item.weighted_error for item in assignments),
        budget_bytes=budget_bytes, dataset_snapshot_id=dataset_snapshot_id,
        model_snapshot_id=model_snapshot_id, config_snapshot_id=config_snapshot_id,
        source_weight_fingerprint=source_weight_fingerprint,
    ).validate()
