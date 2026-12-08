"""MoE routing-health diagnostics (single owner).

Streaming, detached, default-off diagnostics that extend the shipped
routing-stability surface (entropy / utilization-CV / top1-monopoly /
KL-vs-step0 / unique-experts) with three collapse/homogenization alarms drawn
from the visual-DiT sparse-MoE routing-diagnosis study (arXiv:2605.19378):

    moe_expert_output_cossim       expert-response homogenization ("global soft
                                   saturation": experts collapse to cossim ~1)
    moe_max_deadlock_duration      longest consecutive single-expert deadlock run
    moe_deadlocked_layer_count     layers currently in a single-expert deadlock
                                   ("selective deadlock", U-shaped in depth)
    moe_*_depth_q{1..4}            the same deadlock counters by depth quartile
    moe_router_underflow_fraction  bf16 sub-ULP router-update truncation alarm

Everything here is gated behind ``model.params.moe_routing_health`` (default
``False``). When disabled, the diagnostics do not run or change outputs and
gradients. Inputs are detached router state or gradients; the diagnostics do not
extend the loss graph.

Estimator definitions (see CONFIG_REFERENCE.md for the documented fields):

* ``moe_expert_output_cossim`` is a *proxy*. Exact per-token pairwise cosine
  between expert OUTPUTS is not available: the sparse top-k dispatch only
  materializes each token's own top-k expert outputs, so the all-pairs
  "same tokens through every expert" quantity would require re-running experts.
  Instead we sample ``K`` token slots per step and, per MoE layer, take each
  expert's response column (its detached router affinity across those tokens),
  mean-center it, and average the pairwise cosine similarity between expert
  columns. Homogenized experts respond identically to the same tokens, driving
  the mean-centered cosine toward 1 — the same collapse signature the paper
  reports in output space, observed one step upstream in router-response space.

* ``moe_router_underflow_fraction`` is telemetry only. It reports router weights
  whose intended bf16 update is truncated to zero.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from statistics import median
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


# A layer is "deadlocked" for a step when its top-1 expert claims at least this
# fraction of the routed tokens (routing collapsed onto one dominant expert).
DEADLOCK_MONOPOLY_THRESHOLD = 0.90
# bf16 keeps 7 explicit mantissa bits; ULP at a normal value 2**e is 2**(e-7).
_BF16_MANTISSA_BITS = 7
# Default token-slot sample budget for the cossim estimator.
DEFAULT_COSSIM_SAMPLE_SLOTS = 256
# Quartiles keep the diagnostic model-agnostic while making the shallow/deep
# concentration reported by the source study directly observable.
DEADLOCK_DEPTH_BANDS = ("q1", "q2", "q3", "q4")


def expert_output_cossim(
    score_columns: list[Any],
    *,
    sample_slots: int = DEFAULT_COSSIM_SAMPLE_SLOTS,
    generator: Any = None,
) -> float | None:
    """Mean-centered cosine homogenization proxy over per-layer response columns.

    ``score_columns`` is a list of detached ``[tokens, num_experts]`` router
    score tensors (one per MoE layer). Returns the layer-mean of the average
    pairwise mean-centered cosine similarity between expert columns, estimated
    over at most ``sample_slots`` sampled token rows. ``None`` when nothing is
    measurable (no layer with >= 2 experts and >= 2 tokens).
    """
    if torch is None:
        return None
    per_layer: list[float] = []
    for scores in score_columns:
        if scores is None or not torch.is_tensor(scores):
            continue
        matrix = scores.detach().float()
        if matrix.ndim != 2:
            matrix = matrix.reshape(-1, matrix.shape[-1])
        tokens, num_experts = matrix.shape
        if tokens < 2 or num_experts < 2:
            continue
        if tokens > int(sample_slots) > 0:
            idx = torch.randperm(tokens, generator=generator, device=matrix.device)[
                : int(sample_slots)
            ]
            matrix = matrix.index_select(0, idx)
        # Columns = per-expert response over the sampled tokens. Mean-center so
        # the metric measures shared response *shape*, not the shared positive
        # offset every softmax column carries (which would inflate cosine).
        columns = matrix.t()  # [num_experts, sampled_tokens]
        columns = columns - columns.mean(dim=1, keepdim=True)
        norms = columns.norm(dim=1)
        keep = norms > 1e-12
        if int(keep.sum().item()) < 2:
            continue
        columns = columns[keep]
        norms = norms[keep]
        unit = columns / norms.unsqueeze(1)
        sim = unit @ unit.t()
        kept = int(unit.shape[0])
        # Mean over the strict upper triangle (unique unordered expert pairs).
        pair_sum = float((sim.sum() - sim.diagonal().sum()).item()) / 2.0
        pair_count = kept * (kept - 1) / 2.0
        if pair_count > 0.0:
            per_layer.append(pair_sum / pair_count)
    if not per_layer:
        return None
    return float(sum(per_layer) / len(per_layer))


class DeadlockTracker:
    """Cross-step per-layer single-expert deadlock-duration state.

    Mirrors how ``moe_routing_kl_vs_step0`` keeps a small piece of cross-step
    state on the pipeline: one persistent counter per MoE layer. Each call to
    :meth:`update` advances the counter for every layer whose top-1 monopoly is
    at/above :data:`DEADLOCK_MONOPOLY_THRESHOLD` and resets the rest.
    """

    def __init__(self, threshold: float = DEADLOCK_MONOPOLY_THRESHOLD) -> None:
        self._threshold = float(threshold)
        self._streaks: dict[str, int] = {}

    def update(
        self,
        monopoly_by_layer: dict[str, float],
        *,
        layer_order: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, float]:
        """Advance streaks and return global and depth-quartile counters.

        ``monopoly_by_layer`` maps a stable layer key to its top-1 monopoly
        (max per-expert assignment fraction) for this step. ``layer_order`` is
        the complete shallow-to-deep router order; it may include layers without
        an observation this step. When omitted, mapping insertion order defines
        depth. Empty input returns an empty dict (nothing measurable this step;
        state is untouched).
        """
        if not monopoly_by_layer:
            return {}
        ordered_layers = tuple(
            str(layer)
            for layer in (
                layer_order
                if layer_order is not None
                else monopoly_by_layer.keys()
            )
        )
        if not ordered_layers:
            raise ValueError("layer_order must contain at least one layer")
        if len(set(ordered_layers)) != len(ordered_layers):
            raise ValueError("layer_order must contain unique layer keys")
        layer_positions = {
            layer: position for position, layer in enumerate(ordered_layers)
        }
        missing = set(monopoly_by_layer).difference(layer_positions)
        if missing:
            raise ValueError(
                "layer_order is missing observed layers: "
                + ", ".join(sorted(str(layer) for layer in missing))
            )

        deadlocked = 0
        deadlocked_by_band = [0] * len(DEADLOCK_DEPTH_BANDS)
        for layer, monopoly in monopoly_by_layer.items():
            if float(monopoly) >= self._threshold:
                self._streaks[layer] = self._streaks.get(layer, 0) + 1
                deadlocked += 1
                band = min(
                    len(DEADLOCK_DEPTH_BANDS) - 1,
                    layer_positions[layer]
                    * len(DEADLOCK_DEPTH_BANDS)
                    // len(ordered_layers),
                )
                deadlocked_by_band[band] += 1
            else:
                self._streaks[layer] = 0
        max_duration = max(self._streaks.values()) if self._streaks else 0
        max_duration_by_band = [0] * len(DEADLOCK_DEPTH_BANDS)
        for layer in ordered_layers:
            band = min(
                len(DEADLOCK_DEPTH_BANDS) - 1,
                layer_positions[layer]
                * len(DEADLOCK_DEPTH_BANDS)
                // len(ordered_layers),
            )
            max_duration_by_band[band] = max(
                max_duration_by_band[band],
                self._streaks.get(layer, 0),
            )

        metrics = {
            "moe_max_deadlock_duration": float(max_duration),
            "moe_deadlocked_layer_count": float(deadlocked),
        }
        for index, band in enumerate(DEADLOCK_DEPTH_BANDS):
            metrics[f"moe_deadlocked_layer_count_depth_{band}"] = float(
                deadlocked_by_band[index]
            )
            metrics[f"moe_max_deadlock_duration_depth_{band}"] = float(
                max_duration_by_band[index]
            )
        return metrics


def _bf16_ulp(magnitude: Any) -> Any:
    """bf16 unit-in-the-last-place at each (already non-negative) magnitude."""
    safe = magnitude.clamp_min(torch.finfo(torch.bfloat16).tiny)
    exponent = safe.log2().floor()
    return torch.exp2(exponent - _BF16_MANTISSA_BITS)


def _fp32_ulp(magnitude: Any) -> Any:
    """fp32 unit-in-the-last-place at each (already non-negative) magnitude."""
    safe = magnitude.clamp_min(torch.finfo(torch.float32).tiny)
    exponent = safe.log2().floor()
    # fp32 keeps 23 explicit mantissa bits.
    return torch.exp2(exponent - 23)


def router_underflow_fraction(
    named_params: list[tuple[str, Any]],
    *,
    lr: float,
    fp32_master_names: Any = frozenset(),
) -> float | None:
    """Fraction of router weights whose intended update truncates to zero.

    For every router parameter with a gradient, the intended update is
    ``u = lr * grad`` (elementwise). Round-to-nearest storage drops ``u`` when
    ``|u| < 0.5 * ULP(|w|)``, i.e. below half a unit-in-the-last-place at the
    weight's magnitude. Returns that truncated fraction over all router gradient
    elements.

    The metric evaluates the update against the *effective* storage: bf16 by
    default, but fp32 for any parameter whose qualified name is in
    ``fp32_master_names`` (the opt-in ``router_fp32_master`` promotes exactly
    those to an fp32 master, so the intended update no longer truncates and the
    reported fraction drops to ~0).

    Graceful contract:
      * no router parameters at all           -> ``None`` (metric absent)
      * router present but all grads zero/None -> ``0.0`` (the recommended
        ``train_router=False`` default: nothing intended, nothing truncated)
    """
    if torch is None:
        return None
    master_names = set(fp32_master_names or ())
    total = 0
    underflow = 0
    saw_router = False
    lr_abs = abs(float(lr))
    for name, param in named_params:
        if "router" not in str(name).lower():
            continue
        saw_router = True
        grad = getattr(param, "_mirai_cpu_grad", None)
        if grad is None:
            grad = getattr(param, "grad", None)
        if grad is None:
            continue
        weight = param.detach().float()
        update = grad.detach().float().abs() * lr_abs
        ulp = (
            _fp32_ulp(weight.abs())
            if str(name) in master_names
            else _bf16_ulp(weight.abs())
        )
        # Only updates that are actually attempted (non-zero) can be truncated.
        attempted = update > 0.0
        truncated = attempted & (update < 0.5 * ulp)
        total += int(update.numel())
        underflow += int(truncated.sum().item())
    if not saw_router:
        return None
    if total == 0:
        return 0.0
    return float(underflow) / float(total)


def _finite_nonnegative_values(value: Any) -> list[float]:
    """Flatten scalar, tensor, or nested sequence input into valid norm values."""
    if value is None:
        return []
    if torch is not None and torch.is_tensor(value):
        flat = value.detach().reshape(-1).double().cpu()
        valid = torch.isfinite(flat) & (flat >= 0.0)
        return [float(item) for item in flat[valid].tolist()]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return [number] if math.isfinite(number) and number >= 0.0 else []
    if isinstance(value, (list, tuple)):
        result: list[float] = []
        for item in value:
            result.extend(_finite_nonnegative_values(item))
        return result
    return []


def _expert_norm_rows(layer_values: Any, num_experts: int | None) -> list[list[float]]:
    """Normalize one layer as a list of per-expert output-norm observations."""
    experts = int(num_experts) if num_experts is not None else 0
    if isinstance(layer_values, Mapping):
        if experts <= 0:
            experts = max((int(key) for key in layer_values), default=-1) + 1
        rows = [[] for _ in range(experts)]
        for key, values in layer_values.items():
            expert_id = int(key)
            if 0 <= expert_id < experts:
                rows[expert_id].extend(_finite_nonnegative_values(values))
        return rows
    if torch is None:
        return []
    try:
        tensor = torch.as_tensor(layer_values).detach().double().cpu()
    except (TypeError, ValueError):
        return []
    if tensor.ndim == 0:
        return [_finite_nonnegative_values(tensor)]
    if tensor.ndim == 1:
        if experts > 0 and int(tensor.numel()) == experts:
            return [[float(value)] if math.isfinite(float(value)) and float(value) >= 0.0 else [] for value in tensor.tolist()]
        return [_finite_nonnegative_values(tensor)]
    if experts <= 0:
        experts = int(tensor.shape[0])
    if int(tensor.shape[0]) == experts:
        matrix = tensor.reshape(experts, -1)
    elif int(tensor.shape[-1]) == experts:
        matrix = tensor.reshape(-1, experts).transpose(0, 1).contiguous()
    else:
        return []
    return [_finite_nonnegative_values(matrix[index]) for index in range(experts)]


def expert_output_norm_ratios(
    layer_expert_output_norms: Any,
    *,
    num_experts: int | None = None,
) -> dict[str, float]:
    """Compute executed-expert output-norm ratio canaries.

    The canonical input is a mapping ``layer -> expert -> observations`` (or a
    single ``expert -> observations`` mapping). Per expert, observations are
    averaged; ratios compare those means with the median observed expert mean.
    A zero median is replaced by the smallest normal fp32 value so telemetry is
    large but finite. Empty input returns neutral finite zeros.
    """
    zero = {
        "moe_expert_output_norm_max_over_median": 0.0,
        "moe_expert_output_norm_min_over_median": 0.0,
        "moe_expert_output_norm_coverage": 0.0,
    }
    if layer_expert_output_norms is None:
        return zero
    if isinstance(layer_expert_output_norms, Mapping):
        values = list(layer_expert_output_norms.values())
        layers = values if values and all(isinstance(item, Mapping) for item in values) else [layer_expert_output_norms]
    elif isinstance(layer_expert_output_norms, (list, tuple)) and layer_expert_output_norms and all(isinstance(item, Mapping) for item in layer_expert_output_norms):
        layers = list(layer_expert_output_norms)
    else:
        layers = [layer_expert_output_norms]
    max_ratios: list[float] = []
    min_ratios: list[float] = []
    coverages: list[float] = []
    floor = 1.1754943508222875e-38
    for layer in layers:
        rows = _expert_norm_rows(layer, num_experts)
        width = int(num_experts) if num_experts is not None else len(rows)
        if width <= 0:
            continue
        means = [sum(values) / len(values) for values in rows if values]
        coverages.append(float(len(means)) / float(width))
        if not means:
            continue
        denominator = max(float(median(means)), floor)
        max_ratios.append(float(max(means)) / denominator)
        min_ratios.append(float(min(means)) / denominator)
    return {
        "moe_expert_output_norm_max_over_median": sum(max_ratios) / len(max_ratios) if max_ratios else 0.0,
        "moe_expert_output_norm_min_over_median": sum(min_ratios) / len(min_ratios) if min_ratios else 0.0,
        "moe_expert_output_norm_coverage": sum(coverages) / len(coverages) if coverages else 0.0,
    }


def combine_weight_scale_metrics(combine_weights: Any) -> dict[str, float]:
    """Mean token-wise L2 norm and sum of realized routed combine weights."""
    if torch is None:
        raise RuntimeError("Combine-weight canaries require torch.")
    weights = torch.as_tensor(combine_weights).detach().float()
    if int(weights.numel()) == 0:
        return {"moe_combine_weight_l2_norm": 0.0, "moe_combine_weight_sum": 0.0}
    matrix = weights.reshape(-1, weights.shape[-1]) if weights.ndim > 1 else weights.reshape(-1, 1)
    if not bool(torch.isfinite(matrix).all().item()):
        raise ValueError("Combine weights must be finite.")
    return {
        "moe_combine_weight_l2_norm": float(matrix.square().sum(dim=1).sqrt().mean().item()),
        "moe_combine_weight_sum": float(matrix.sum(dim=1).mean().item()),
    }


def max_tokens_per_expert(top_indices: Any, num_experts: int) -> int:
    """Peak dropless per-expert slot count, counted strictly in int64."""
    if torch is None:
        raise RuntimeError("Expert load canaries require torch.")
    experts = int(num_experts)
    if experts <= 0:
        raise ValueError("num_experts must be positive.")
    indices = torch.as_tensor(top_indices).detach().reshape(-1)
    if int(indices.numel()) == 0:
        return 0
    if indices.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("top_indices must use an integer dtype.")
    indices64 = indices.to(torch.int64)
    if bool((indices64 < 0).any().item()) or bool((indices64 >= experts).any().item()):
        raise ValueError("top_indices contain an expert id outside [0, num_experts).")
    return int(torch.bincount(indices64, minlength=experts).max().item())


def load_max_violation(counts: Any) -> float:
    """Return ``max(count) / mean(count) - 1`` using exact/wide accumulation.

    Integer inputs are interpreted as exact int64 counts and floating inputs are
    promoted to fp64 before reduction. Low-precision count tensors are never
    accumulated in bf16/fp16. Zero total load reports a neutral zero.
    """
    if torch is None:
        values = list(counts) if isinstance(counts, (list, tuple)) else [counts]
        if not values:
            return 0.0
        total = sum(float(item) for item in values)
        return 0.0 if total == 0.0 else max(0.0, max(float(item) for item in values) / (total / len(values)) - 1.0)
    tensor = torch.as_tensor(counts).detach().reshape(-1).cpu()
    if int(tensor.numel()) == 0:
        return 0.0
    values = tensor.to(torch.int64).to(torch.float64) if tensor.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) else tensor.to(torch.float64)
    if not bool(torch.isfinite(values).all().item()) or bool((values < 0).any().item()):
        raise ValueError("load counts must be finite and non-negative.")
    total = float(values.sum().item())
    if total == 0.0:
        return 0.0
    return max(0.0, float(values.max().item()) / (total / float(values.numel())) - 1.0)


def fp32_routing_flip_rate(
    active_logits: Any,
    fp32_logits: Any,
    *,
    top_k: int,
    bias: Any = None,
    sample_tokens: int = 256,
    tie_tolerance: float = 0.0,
) -> dict[str, float | int]:
    """Compare deterministic sampled top-k sets in active and fp32 precision.

    Boundary ties in either precision are reported through ``tie_fraction`` and
    excluded from the flip denominator. This avoids counting representation
    ordering at an exact tie as a true precision-induced flip. Sampling is a
    deterministic evenly spaced subset and never consumes model RNG state.
    """
    if torch is None:
        raise RuntimeError("FP32 routing canaries require torch.")
    active = torch.as_tensor(active_logits).detach().float()
    reference = torch.as_tensor(fp32_logits).detach().float()
    if active.shape != reference.shape or active.ndim < 1:
        raise ValueError("active and fp32 logits must have the same non-scalar shape.")
    active = active.reshape(-1, active.shape[-1])
    reference = reference.reshape(-1, reference.shape[-1])
    experts = int(active.shape[-1])
    k = int(top_k)
    if experts < 2 or not 1 <= k <= experts:
        raise ValueError("top_k must be in [1, num_experts].")
    if bias is not None:
        bias_tensor = torch.as_tensor(bias).detach().float().reshape(-1)
        if int(bias_tensor.numel()) != experts:
            raise ValueError("router bias must have one value per expert.")
        active = active + bias_tensor
        reference = reference + bias_tensor
    if not bool(torch.isfinite(active).all().item()) or not bool(torch.isfinite(reference).all().item()):
        raise ValueError("router logits must be finite.")
    rows = int(active.shape[0])
    if rows == 0:
        return {"moe_fp32_routing_flip_rate": 0.0, "tie_fraction": 0.0, "sampled_tokens": 0, "compared_tokens": 0}
    sample_count = min(rows, max(1, int(sample_tokens)))
    positions = torch.linspace(0, rows - 1, steps=sample_count, device=active.device).round().long().unique()
    active = active.index_select(0, positions)
    reference = reference.index_select(0, positions)
    tolerance = max(0.0, float(tie_tolerance))

    def boundary_ties(matrix: Any) -> Any:
        ordered, _ = torch.sort(matrix, dim=1, descending=True, stable=True)
        return (ordered[:, k - 1] - ordered[:, k]).abs() <= tolerance

    if k == experts:
        return {"moe_fp32_routing_flip_rate": 0.0, "tie_fraction": 0.0, "sampled_tokens": int(active.shape[0]), "compared_tokens": int(active.shape[0])}
    tie = boundary_ties(active) | boundary_ties(reference)
    active_ids = torch.topk(active, k=k, dim=1).indices
    reference_ids = torch.topk(reference, k=k, dim=1).indices
    same_set = (active_ids.unsqueeze(-1) == reference_ids.unsqueeze(-2)).any(dim=-1).all(dim=-1)
    changed = ~same_set
    comparable = ~tie
    compared = int(comparable.sum().item())
    flips = int((comparable & changed).sum().item())
    sampled = int(positions.numel())
    return {
        "moe_fp32_routing_flip_rate": float(flips) / float(compared) if compared else 0.0,
        "tie_fraction": float(int(tie.sum().item())) / float(sampled) if sampled else 0.0,
        "sampled_tokens": sampled,
        "compared_tokens": compared,
    }


def activation_outlier_tail_fraction(activations: Any, *, threshold: float = 5.0) -> float:
    """Read-only fraction of finite activation elements above ``threshold``."""
    if torch is None:
        raise RuntimeError("Activation outlier canaries require torch.")
    bound = float(threshold)
    if not math.isfinite(bound) or bound < 0.0:
        raise ValueError("activation outlier threshold must be finite and non-negative.")
    values = torch.as_tensor(activations).detach().reshape(-1).float()
    if int(values.numel()) == 0:
        return 0.0
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("activations must be finite for the outlier-tail canary.")
    return float((values.abs() > bound).double().mean().item())


class ExpertOutputNormCanary:
    """Bounded read-only observer for already-dispatched routed expert outputs.

    The observer implements both provider seams used in Mirai: direct sorted
    capture and compressed-host ``begin/capture/end`` route capture. It keeps
    only fp64 CPU sum/count aggregates and bounded outlier counters; no token or
    activation tensor is retained after a capture call.
    """

    capture_in_eval = False

    def __init__(
        self,
        *,
        num_experts: int,
        max_observations: int = 4096,
        outlier_threshold: float = 5.0,
    ) -> None:
        if torch is None:
            raise RuntimeError("Expert output canaries require torch.")
        if int(num_experts) <= 0 or int(max_observations) <= 0:
            raise ValueError("Expert output canary requires positive experts and observations.")
        if not math.isfinite(float(outlier_threshold)) or float(outlier_threshold) < 0.0:
            raise ValueError("Expert output outlier threshold must be finite and non-negative.")
        self.num_experts = int(num_experts)
        self.max_observations = int(max_observations)
        self.outlier_threshold = float(outlier_threshold)
        self._route_expert_ids = None
        self._sums = torch.zeros(self.num_experts, dtype=torch.float64)
        self._counts = torch.zeros(self.num_experts, dtype=torch.int64)
        self._outlier_elements = torch.zeros((), dtype=torch.int64)
        self._observed_elements = 0
        self._non_finite_rows = torch.zeros((), dtype=torch.int64)

    @property
    def is_enabled(self) -> bool:
        return True

    def bind_routes(self, top_indices: Any, top_scores: Any = None) -> None:
        del top_scores
        self._route_expert_ids = torch.as_tensor(top_indices).detach().reshape(-1).long()

    def begin_routes(self, *, num_tokens: int, top_k: int, device: Any) -> None:
        del device
        if int(num_tokens) <= 0 or int(top_k) <= 0:
            raise ValueError("Expert output capture requires positive token and top-k counts.")

    def _capture(self, routed_tensor: Any, route_positions: Any) -> None:
        if self._route_expert_ids is None:
            raise RuntimeError("Expert output routes were not bound before capture.")
        positions = torch.as_tensor(route_positions).detach().reshape(-1).long()
        values = torch.as_tensor(routed_tensor).detach()
        if values.ndim < 2 or int(values.shape[0]) != int(positions.numel()):
            raise ValueError("Expert output capture rows and route positions do not match.")
        rows = int(positions.numel())
        if rows == 0:
            return
        if rows > self.max_observations:
            stride = int(math.ceil(rows / self.max_observations))
            sample = torch.arange(0, rows, stride, device=positions.device)
            positions = positions.index_select(0, sample)
            values = values.index_select(0, sample)
        valid = (positions >= 0) & (positions < self._route_expert_ids.numel())
        safe_positions = positions.clamp(0, max(0, int(self._route_expert_ids.numel()) - 1))
        expert_ids = self._route_expert_ids.to(device=positions.device).index_select(0, safe_positions)
        in_range = valid & (expert_ids >= 0) & (expert_ids < self.num_experts)
        flat = values.reshape(int(values.shape[0]), -1).float()
        finite_rows = torch.isfinite(flat).all(dim=1)
        device = flat.device
        if self._sums.device != device:
            self._sums = self._sums.to(device=device)
            self._counts = self._counts.to(device=device)
            self._outlier_elements = self._outlier_elements.to(device=device)
            self._non_finite_rows = self._non_finite_rows.to(device=device)
        keep = in_range & finite_rows
        self._non_finite_rows = self._non_finite_rows + (in_range & ~finite_rows).sum(dtype=torch.int64)
        safe_flat = torch.where(keep.unsqueeze(1), flat, torch.zeros_like(flat))
        safe_ids = torch.where(keep, expert_ids, torch.zeros_like(expert_ids))
        norms = safe_flat.norm(dim=1).double() * keep.double()
        self._sums.index_add_(0, safe_ids, norms)
        self._counts.index_add_(0, safe_ids, keep.to(torch.int64))
        self._outlier_elements = self._outlier_elements + (
            (safe_flat.abs() > self.outlier_threshold) & keep.unsqueeze(1)
        ).sum(dtype=torch.int64)
        self._observed_elements += int(flat.numel())

    def capture_routes(self, routed_tensor: Any, route_positions: Any) -> None:
        self._capture(routed_tensor, route_positions)

    def capture_sorted(
        self,
        routed_tensor: Any,
        sorted_positions: Any,
        *,
        num_tokens: int,
        top_k: int,
    ) -> None:
        del num_tokens, top_k
        self._capture(routed_tensor, sorted_positions)
        self._route_expert_ids = None

    def end_routes(self) -> None:
        self._route_expert_ids = None

    def abort_capture(self) -> None:
        self._route_expert_ids = None

    def summary(self) -> dict[str, float]:
        """Return per-step scalar metrics and clear the observer aggregates."""
        counts_cpu = self._counts.detach().to(device="cpu")
        sums_cpu = self._sums.detach().to(device="cpu")
        observed = counts_cpu > 0
        if not bool(observed.any().item()):
            result: dict[str, float] = {}
        else:
            means = sums_cpu[observed] / counts_cpu[observed].double()
            expert_ids = torch.nonzero(observed, as_tuple=False).reshape(-1).tolist()
            rows = {
                int(expert_id): [float(means[index].item())]
                for index, expert_id in enumerate(expert_ids)
            }
            result = expert_output_norm_ratios(rows, num_experts=self.num_experts)
        non_finite = int(self._non_finite_rows.detach().to(device="cpu").item())
        valid_rows = int(counts_cpu.sum().item())
        if self._observed_elements and (valid_rows > 0 or non_finite == 0):
            outliers = int(self._outlier_elements.detach().to(device="cpu").item())
            denom = self._observed_elements
            if non_finite > 0 and (valid_rows + non_finite) > 0:
                cols = self._observed_elements // (valid_rows + non_finite)
                denom = max(1, valid_rows * cols)
            result["moe_activation_outlier_tail_fraction"] = float(outliers) / float(denom)
        self._sums.zero_()
        self._counts.zero_()
        self._outlier_elements.zero_()
        self._non_finite_rows.zero_()
        self._observed_elements = 0
        return result


class CompositeRoutedOutputObserver:
    """Fan out one provider observer seam to independent read-only observers."""

    def __init__(self, *observers: Any) -> None:
        children = tuple(observer for observer in observers if observer is not None)
        if not children:
            raise ValueError("Composite routed-output observer requires a child.")
        self._children = children

    @property
    def is_enabled(self) -> bool:
        return any(bool(getattr(child, "is_enabled", True)) for child in self._children)

    @property
    def capture_in_eval(self) -> bool:
        return any(bool(getattr(child, "capture_in_eval", False)) for child in self._children)

    def _forward(self, name: str, *args: Any, **kwargs: Any) -> None:
        for child in self._children:
            method = getattr(child, name, None)
            if callable(method):
                method(*args, **kwargs)

    def bind_routes(self, *args: Any) -> None:
        self._forward("bind_routes", *args)

    def begin_routes(self, *args: Any, **kwargs: Any) -> None:
        self._forward("begin_routes", *args, **kwargs)

    def capture_routes(self, *args: Any) -> None:
        self._forward("capture_routes", *args)

    def end_routes(self, *args: Any) -> None:
        self._forward("end_routes", *args)

    def abort_capture(self, *args: Any) -> None:
        self._forward("abort_capture", *args)

    def capture_sorted(self, *args: Any, **kwargs: Any) -> None:
        self._forward("capture_sorted", *args, **kwargs)

    def begin_sorted(self, *args: Any, **kwargs: Any) -> None:
        self._forward("begin_sorted", *args, **kwargs)

    def capture_sorted_chunk(self, *args: Any) -> None:
        self._forward("capture_sorted_chunk", *args)

    def end_sorted(self, *args: Any) -> None:
        self._forward("end_sorted", *args)


class TimestepBucketMetricAccumulator:
    """Bounded scalar accumulator with fixed timestep/sigma buckets.

    Values outside the configured range are clamped into the edge bucket. Only
    compact count/mean/min/max summaries are emitted; raw observations and
    tensors are never retained.
    """

    def __init__(self, *, bucket_count: int = 4, minimum: float = 0.0, maximum: float = 1.0) -> None:
        count = int(bucket_count)
        low = float(minimum)
        high = float(maximum)
        if count <= 0 or not math.isfinite(low) or not math.isfinite(high) or not low < high:
            raise ValueError("timestep buckets require a positive count and finite increasing range.")
        self.bucket_count = count
        self.minimum = low
        self.maximum = high
        self._global: dict[str, list[float]] = {}
        self._buckets: list[dict[str, list[float]]] = [dict() for _ in range(count)]

    def bucket_index(self, value: float) -> int:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("timestep/sigma bucket value must be finite.")
        width = (self.maximum - self.minimum) / float(self.bucket_count)
        return min(self.bucket_count - 1, max(0, int((number - self.minimum) / width)))

    @staticmethod
    def _record(store: dict[str, list[float]], key: str, value: float) -> None:
        stats = store.setdefault(str(key), [0.0, 0.0, math.inf, -math.inf])
        stats[0] += 1.0
        stats[1] += value
        stats[2] = min(stats[2], value)
        stats[3] = max(stats[3], value)

    def observe(self, bucket_value: float, metrics: Mapping[str, Any]) -> int:
        index = self.bucket_index(bucket_value)
        for key, raw in sorted(metrics.items()):
            value = float(raw)
            if not math.isfinite(value):
                continue
            self._record(self._global, str(key), value)
            self._record(self._buckets[index], str(key), value)
        return index

    add = observe

    @staticmethod
    def _rows(store: Mapping[str, list[float]]) -> dict[str, dict[str, float | int]]:
        return {
            key: {"count": int(count), "mean": total / count, "min": low, "max": high}
            for key, (count, total, low, high) in sorted(store.items())
            if count > 0
        }

    def summary(self) -> dict[str, Any]:
        width = (self.maximum - self.minimum) / float(self.bucket_count)
        buckets: dict[str, Any] = {}
        for index, store in enumerate(self._buckets):
            rows = self._rows(store)
            if rows:
                buckets[f"q{index + 1}"] = {
                    "range": [self.minimum + width * index, self.minimum + width * (index + 1)],
                    "metrics": rows,
                }
        return {"global": self._rows(self._global), "buckets": buckets}

    def reset(self) -> None:
        self._global.clear()
        self._buckets = [dict() for _ in range(self.bucket_count)]


def routing_health_available() -> bool:
    """True when torch is importable (the metrics need tensor ops)."""
    return torch is not None


__all__ = [
    "DEADLOCK_MONOPOLY_THRESHOLD",
    "DEADLOCK_DEPTH_BANDS",
    "DEFAULT_COSSIM_SAMPLE_SLOTS",
    "DeadlockTracker",
    "expert_output_cossim",
    "CompositeRoutedOutputObserver",
    "ExpertOutputNormCanary",
    "TimestepBucketMetricAccumulator",
    "activation_outlier_tail_fraction",
    "combine_weight_scale_metrics",
    "expert_output_norm_ratios",
    "fp32_routing_flip_rate",
    "load_max_violation",
    "max_tokens_per_expert",
    "router_underflow_fraction",
    "routing_health_available",
]
