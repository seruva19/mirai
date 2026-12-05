"""Offline error-aware allocation and inference-time expert reweighting.

The local cosine objective and sigma weighting follow ESEA section 5:
https://arxiv.org/abs/2611.36930.  Mirai aggregates pairwise similarities
only for co-routed experts over each layer, then gates redistribution at each
token. This differs from the paper's all-expert measurement and step/layer
rescale decision.
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F


FORMAT = "mirai.moe.esea_schedule"
VERSION = 1


def _sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fingerprint_model(model: Any) -> str:
    """Hash the actual persistent model tensors in bounded host-memory chunks."""
    digest = hashlib.sha256()
    state = model.state_dict()
    if not state:
        raise ValueError("ESEA requires a non-empty loaded model state.")
    for name in sorted(state):
        tensor = state[name]
        if (not torch.is_tensor(tensor) or tensor.device.type == "meta"
                or tensor.layout != torch.strided or not tensor.is_contiguous()):
            raise ValueError(f"ESEA cannot fingerprint unloaded or non-contiguous tensor {name!r}.")
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode())
        flat = tensor.detach().reshape(-1)
        for offset in range(0, flat.numel(), 262144):
            chunk = flat[offset:offset + 262144].to(device="cpu").contiguous()
            digest.update(chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ESEALayerTopology:
    name: str
    num_experts: int
    top_k: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    route_scale: float

    def validate(self) -> "ESEALayerTopology":
        if (not isinstance(self.name, str) or not self.name
                or any(type(value) is not int for value in (self.num_experts, self.top_k, self.n_group, self.topk_group))
                or type(self.norm_topk_prob) is not bool
                or self.num_experts < 2 or not 1 <= self.top_k <= self.num_experts
                or self.n_group < 1 or self.num_experts % self.n_group
                or not 1 <= self.topk_group <= self.n_group
                or self.top_k > self.topk_group * (self.num_experts // self.n_group)
                or (self.n_group > 1 and self.num_experts // self.n_group < 2)
                or not math.isfinite(self.route_scale) or self.route_scale <= 0):
            raise ValueError("Invalid ESEA router topology.")
        return self


@dataclass(frozen=True)
class ESEATarget:
    """Provider-owned access to one router and its sampled expert outputs."""

    name: str
    num_experts: int
    top_k: int
    n_group: int
    topk_group: int
    norm_topk_prob: bool
    route_scale: float
    validate_baseline: Callable[[], None]
    get_capture_observer: Callable[[], Any]
    set_capture_observer: Callable[[Any], None]
    capture_routes: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    get_selector: Callable[[], Any]
    set_selector: Callable[[Any], None]


@dataclass(frozen=True)
class ESEALineage:
    model_sha256: str
    calibration_split_sha256: str
    model_type: str
    sampler: str
    timesteps: tuple[float, ...]
    geometry: tuple[int, int, int]
    cfg_mode: str
    cfg_scale: float
    topology: tuple[ESEALayerTopology, ...]

    def validate(self) -> "ESEALineage":
        for value in (self.model_sha256, self.calibration_split_sha256):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("ESEA lineage requires lowercase SHA-256 fingerprints.")
        if (not isinstance(self.model_type, str) or not self.model_type
                or self.sampler not in {"euler", "unipc"} or not self.timesteps or not self.topology
                or len(self.geometry) != 3 or any(type(v) is not int or v < 1 for v in self.geometry)
                or self.cfg_mode != "sequential" or not math.isfinite(self.cfg_scale)
                or self.cfg_scale <= 0 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in self.timesteps)):
            raise ValueError("Invalid ESEA sampling lineage.")
        if len({item.name for item in self.topology}) != len(self.topology):
            raise ValueError("ESEA layer names must be unique.")
        for item in self.topology:
            item.validate()
        return self


@dataclass(frozen=True)
class ESEASchedule:
    lineage: ESEALineage
    widths: tuple[tuple[int, ...], ...]
    similarities: tuple[tuple[tuple[float, ...], ...], ...]
    errors: tuple[tuple[tuple[float, ...], ...], ...]
    sample_counts: tuple[tuple[int, ...], ...]
    threshold: float
    alpha: float
    budget: int

    def content_sha256(self) -> str:
        """Fingerprint the complete validated schedule payload."""
        return _sha(asdict(self.validate()))

    def validate(self) -> "ESEASchedule":
        self.lineage.validate()
        layers = self.lineage.topology
        if (len(self.widths) != len(self.lineage.timesteps)
                or any(len(row) != len(layers) for row in self.widths)
                or any(type(k) is not int or not 1 <= k <= layers[i].top_k
                       for row in self.widths for i, k in enumerate(row))
                or type(self.budget) is not int or sum(map(sum, self.widths)) != self.budget
                or not math.isfinite(self.alpha) or self.alpha < 0
                or not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1
                or len(self.similarities) != len(layers)
                or len(self.errors) != len(self.widths) or len(self.sample_counts) != len(self.widths)):
            raise ValueError("Invalid ESEA schedule or budget.")
        for error_row, count_row in zip(self.errors, self.sample_counts):
            if len(error_row) != len(layers) or len(count_row) != len(layers):
                raise ValueError("Invalid ESEA calibration grid.")
            for index, (errors, count) in enumerate(zip(error_row, count_row)):
                if (type(count) is not int or count < 1 or len(errors) != layers[index].top_k
                        or any(not math.isfinite(v) or not 0 <= v <= 2 for v in errors)):
                    raise ValueError("Invalid ESEA local errors or sample counts.")
        for matrix, layer in zip(self.similarities, layers):
            if (len(matrix) != layer.num_experts or any(len(row) != layer.num_experts for row in matrix)
                    or any(not math.isfinite(v) or not -1 <= v <= 1 for row in matrix for v in row)):
                raise ValueError("Invalid ESEA expert similarity matrix.")
        return self

    def save(self, path: str | Path, *, overwrite: bool = False) -> None:
        self.validate()
        data = asdict(self)
        payload = {"format": FORMAT, "version": VERSION, "schedule": data, "sha256": _sha(data)}
        output = Path(path)
        text = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            if overwrite:
                os.replace(temporary, output)
            else:
                os.link(temporary, output)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path: str | Path) -> "ESEASchedule":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"format", "version", "schedule", "sha256"}:
            raise ValueError("Invalid ESEA artifact envelope.")
        if raw["format"] != FORMAT or raw["version"] != VERSION or _sha(raw["schedule"]) != raw["sha256"]:
            raise ValueError("ESEA artifact version or fingerprint mismatch.")
        try:
            data = raw["schedule"]
            if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
                raise ValueError("Malformed ESEA schedule fields.")
            line = dict(data["lineage"])
            line["topology"] = tuple(ESEALayerTopology(**item) for item in line["topology"])
            line["timesteps"] = tuple(line["timesteps"])
            line["geometry"] = tuple(line["geometry"])
            return cls(ESEALineage(**line), tuple(tuple(row) for row in data["widths"]),
                       tuple(tuple(tuple(row) for row in matrix) for matrix in data["similarities"]),
                       tuple(tuple(tuple(col) for col in row) for row in data["errors"]),
                       tuple(tuple(row) for row in data["sample_counts"]),
                       data["threshold"], data["alpha"], data["budget"]).validate()
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Malformed ESEA schedule.") from exc


def solve_exact_budget(costs: Sequence[Sequence[float]], budget: int) -> tuple[int, ...]:
    """Minimize additive slot costs at exactly ``budget`` expert assignments.

    Entry ``costs[i][k - 1]`` is the cost of assigning k experts to slot i.
    Equal costs retain the first ascending-k predecessor for deterministic ties.
    """
    if not costs or type(budget) is not int:
        raise ValueError("ESEA requires slots and an integer budget.")
    values = tuple(tuple(float(v) for v in row) for row in costs)
    if any(not row or any(not math.isfinite(v) for v in row) for row in values):
        raise ValueError("ESEA costs must be finite and non-empty.")
    n = len(values)
    max_total = sum(len(row) for row in values)
    if not n <= budget <= max_total:
        raise ValueError("ESEA budget is outside the feasible exact range.")
    future = max_total
    previous = [math.inf] * (budget + 1)
    previous[0] = 0.0
    parents: list[array] = []
    for index, row in enumerate(values):
        future -= len(row)
        remaining = n - index - 1
        current = [math.inf] * (budget + 1)
        choices = array("i", [0]) * (budget + 1)
        lower = max(index + 1, budget - future)
        upper = min(budget - remaining, sum(len(v) for v in values[:index + 1]))
        for total in range(lower, upper + 1):
            for k, cost in enumerate(row, start=1):
                if k > total:
                    break
                candidate = previous[total - k] + cost
                if candidate < current[total]:
                    current[total], choices[total] = candidate, k
        previous = current
        parents.append(choices)
    if not math.isfinite(previous[budget]):
        raise ValueError("ESEA exact budget is infeasible.")
    solution = [0] * n
    total = budget
    for index in range(n - 1, -1, -1):
        k = parents[index][total]
        if not k:
            raise RuntimeError("ESEA DP backtracking failed.")
        solution[index] = k
        total -= k
    return tuple(solution)


@dataclass(frozen=True)
class ESEASelection:
    top_indices: torch.Tensor
    top_weights: torch.Tensor


def select_routes(choice_scores: torch.Tensor, native_indices: torch.Tensor,
                  native_weights: torch.Tensor, *, width: int,
                  similarity: torch.Tensor, threshold: float) -> ESEASelection:
    """Select native candidates by choice scores and redistribute dropped mass."""
    if choice_scores.ndim != 2 or native_indices.ndim != 2 or native_indices.shape != native_weights.shape:
        raise ValueError("ESEA expects aligned rank-two routing tensors.")
    full_k = int(native_indices.shape[1])
    if not 1 <= width <= full_k or int(choice_scores.shape[0]) != int(native_indices.shape[0]):
        raise ValueError("ESEA routing width or batch is invalid.")
    if width == full_k:
        return ESEASelection(native_indices, native_weights)
    if tuple(similarity.shape) != (choice_scores.shape[1], choice_scores.shape[1]):
        raise ValueError("ESEA similarity matrix does not match router topology.")
    ranked = torch.argsort(choice_scores.gather(1, native_indices), dim=1, descending=True, stable=True)
    selected_pos, dropped_pos = ranked[:, :width], ranked[:, width:]
    kept = native_indices.gather(1, selected_pos)
    dropped = native_indices.gather(1, dropped_pos)
    kept_weights = native_weights.gather(1, selected_pos)
    dropped_weights = native_weights.gather(1, dropped_pos)
    sim = similarity.to(device=choice_scores.device)[kept.unsqueeze(2), dropped.unsqueeze(1)]
    sim = torch.where((sim >= threshold) & (sim > 0), sim, torch.zeros_like(sim))
    total = sim.sum(dim=1, keepdim=True)
    proportions = torch.where(total > 0, sim / total.clamp_min(torch.finfo(sim.dtype).tiny), torch.zeros_like(sim))
    redistributed = kept_weights + (proportions * dropped_weights.unsqueeze(1)).sum(dim=2)
    return ESEASelection(kept, redistributed.to(dtype=native_weights.dtype))


class ESEARuntimeSelector:
    _mirai_apply_in_eval = True

    def __init__(self, *, width: int, similarity: torch.Tensor, threshold: float) -> None:
        self.width = width
        self.similarity = similarity
        self.threshold = threshold
        self._device_similarity: dict[torch.device, torch.Tensor] = {}

    def __call__(self, layer_name: str, choice_scores: torch.Tensor, native_indices: torch.Tensor, **kwargs: Any) -> ESEASelection | None:
        del layer_name
        if kwargs.get("training"):
            raise RuntimeError("ESEA is inference-only.")
        if self.width == native_indices.shape[1]:
            return None
        device = choice_scores.device
        if device not in self._device_similarity:
            self._device_similarity[device] = self.similarity.to(device=device)
        return select_routes(choice_scores, native_indices, kwargs["native_top_weights"],
                             width=self.width, similarity=self._device_similarity[device], threshold=self.threshold)


class ESEABinding:
    """Install one selector per provider router and restore it after sampling."""

    def __init__(self, targets: Sequence[Any], schedule: ESEASchedule, policy: Any) -> None:
        self.targets = tuple(targets)
        self.schedule = schedule.validate()
        self.policy = policy
        self.selectors = tuple(ESEARuntimeSelector(
            width=topology.top_k, similarity=torch.tensor(matrix, dtype=torch.float32),
            threshold=schedule.threshold,
        ) for topology, matrix in zip(schedule.lineage.topology, schedule.similarities))

    def allot_policy(self) -> Any:
        """Describe the policy used by this binding for attention calibration."""
        from mirai.core.inference.allot_sparsity_plan import AllotESEAPolicy

        if topology_from_targets(self.targets) != self.schedule.lineage.topology:
            raise ValueError("ESEA artifact router topology does not match the loaded provider.")
        widths = tuple(tuple(self.policy.resolve_scheduled_top_k(i, step, self.schedule.widths)
                             for i in range(len(self.targets)))
                       for step in range(len(self.schedule.widths)))
        return AllotESEAPolicy(
            schedule_sha256=self.schedule.content_sha256(),
            layers=tuple(target.name for target in self.targets),
            widths=widths, threshold=self.schedule.threshold,
        ).validate(len(self.schedule.widths))

    def __enter__(self) -> "ESEABinding":
        if topology_from_targets(self.targets) != self.schedule.lineage.topology:
            raise ValueError("ESEA artifact router topology does not match the loaded provider.")
        for i, target in enumerate(self.targets):
            target.validate_baseline()
            if target.get_capture_observer() is not None or target.get_selector() is not None:
                raise ValueError("ESEA requires unused capture and selector hooks.")
            if self.policy.resolve(i).top_k != target.top_k:
                raise ValueError("ESEA router width disagrees with LayerRouterPolicy.")
        installed = []
        try:
            for target, selector in zip(self.targets, self.selectors):
                target.set_selector(selector)
                installed.append(target)
        except Exception:
            for target in reversed(installed):
                target.set_selector(None)
            raise
        return self

    def set_step(self, step: int) -> None:
        for layer, selector in enumerate(self.selectors):
            selector.width = self.policy.resolve_scheduled_top_k(layer, step, self.schedule.widths)

    def __exit__(self, *args: Any) -> None:
        for target in reversed(self.targets):
            target.set_selector(None)


def topology_from_targets(targets: Sequence[Any]) -> tuple[ESEALayerTopology, ...]:
    result = tuple(ESEALayerTopology(
        str(target.name), int(target.num_experts), int(target.top_k),
        int(target.n_group), int(target.topk_group), bool(target.norm_topk_prob),
        float(target.route_scale),
    ).validate() for target in targets)
    if not result or len({item.name for item in result}) != len(result):
        raise ValueError("ESEA requires uniquely named provider calibration targets.")
    return result


@dataclass(frozen=True)
class _Capture:
    choice: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor
    outputs: torch.Tensor


class _Observer:
    def __init__(self, owner: "ESEACalibrator", layer: int, target: Any) -> None:
        self.owner, self.layer, self.target = owner, layer, target

    def sample_token_indices(self, tokens: torch.Tensor, *, layer_name: str = "") -> torch.Tensor:
        del layer_name
        count = min(int(tokens.shape[0]), self.owner.tokens_per_call)
        if count < 1:
            return torch.empty(0, dtype=torch.long, device=tokens.device)
        return torch.linspace(0, int(tokens.shape[0]) - 1, count, device=tokens.device).long()

    def capture_layer(self, **raw: Any) -> None:
        if self.owner.step is None:
            raise RuntimeError("ESEA capture requires an active denoising step.")
        rows = raw["sampled_token_indices"].long()
        if not rows.numel():
            return
        if (int(raw["top_k"]) != self.target.top_k
                or int(raw["n_group"]) != self.target.n_group
                or int(raw["topk_group"]) != self.target.topk_group):
            raise ValueError("ESEA capture router topology changed.")
        indices, weights = self.target.capture_routes(rows)
        indices, weights = indices.detach(), weights.detach()
        scores = raw["router_scores"].index_select(0, rows)
        choice = scores + raw["choice_bias"].unsqueeze(0)
        all_outputs = raw["expert_outputs"]
        element_bytes = all_outputs.element_size()
        capture_bytes = (4 * (choice.numel() + weights.numel())
                         + element_bytes * indices.numel() * int(all_outputs.shape[-1])
                         + 8 * indices.numel())
        if self.owner.capture_bytes + capture_bytes > self.owner.max_capture_bytes:
            raise MemoryError("ESEA retained capture exceeds max_capture_bytes.")
        outputs = all_outputs.gather(1, indices.unsqueeze(-1).expand(-1, -1, all_outputs.shape[-1]))
        capture = _Capture(choice.detach().float().cpu(), indices.detach().long().cpu(),
                           weights.detach().float().cpu(), outputs.detach().cpu())
        if any(not bool(torch.isfinite(value).all()) for value in (capture.choice, capture.weights, capture.outputs)):
            raise ValueError("ESEA capture contains non-finite data.")
        self.owner.captures[self.owner.step][self.layer].append(capture)
        self.owner.capture_bytes += capture_bytes


class ESEACalibrator:
    """Collect bounded real expert outputs through provider capture targets."""

    def __init__(self, targets: Sequence[Any], *, tokens_per_call: int = 16,
                 max_capture_bytes: int = 268435456) -> None:
        if type(tokens_per_call) is not int or tokens_per_call < 1:
            raise ValueError("ESEA token capture limit must be a positive integer.")
        if type(max_capture_bytes) is not int or max_capture_bytes < 1:
            raise ValueError("ESEA capture byte limit must be a positive integer.")
        self.targets = tuple(targets)
        self.topology = topology_from_targets(self.targets)
        self.tokens_per_call = tokens_per_call
        self.max_capture_bytes = max_capture_bytes
        self.capture_bytes = 0
        self.observers = tuple(_Observer(self, i, target) for i, target in enumerate(self.targets))
        self.step: int | None = None
        self.run_signature: tuple[Any, ...] | None = None
        self.captures: list[list[list[_Capture]]] = []

    def __enter__(self) -> "ESEACalibrator":
        for target in self.targets:
            target.validate_baseline()
        if any(target.get_capture_observer() is not None or target.get_selector() is not None for target in self.targets):
            raise ValueError("ESEA cannot replace an active capture observer.")
        installed = []
        try:
            for target, observer in zip(self.targets, self.observers):
                target.set_capture_observer(observer)
                installed.append(target)
        except Exception:
            for target in reversed(installed):
                target.set_capture_observer(None)
            raise
        return self

    def __exit__(self, *args: Any) -> None:
        self.step = None
        for target in reversed(self.targets):
            target.set_capture_observer(None)

    def begin_run(self, *, sampler: str, timesteps: Sequence[float], geometry: Sequence[int],
                  cfg_mode: str, cfg_scale: float) -> None:
        signature = (str(sampler), tuple(float(t) for t in timesteps), tuple(int(v) for v in geometry),
                     str(cfg_mode), float(cfg_scale))
        if self.run_signature is None:
            self.run_signature = signature
            self.captures = [[[] for _ in self.targets] for _ in signature[1]]
        elif signature != self.run_signature:
            raise ValueError("ESEA calibration requests must share sampler, timesteps, geometry and CFG.")

    def set_step(self, step: int) -> None:
        if not 0 <= step < len(self.captures):
            raise ValueError("ESEA capture step is outside its sampler grid.")
        self.step = step

    def finish(self, *, model_sha256: str, split_sha256: str, model_type: str,
               budget: int, alpha: float = 1.0, threshold: float = 0.9) -> ESEASchedule:
        if self.run_signature is None:
            raise ValueError("ESEA calibration captured no denoising run.")
        if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("ESEA alpha or similarity threshold is invalid.")
        sampler, timesteps, geometry, cfg_mode, cfg_scale = self.run_signature
        lineage = ESEALineage(model_sha256, split_sha256, model_type, sampler, timesteps,
                              geometry, cfg_mode, cfg_scale, self.topology).validate()
        matrices = []
        for layer, topology in enumerate(self.topology):
            count = torch.zeros(topology.num_experts ** 2, dtype=torch.float64)
            total = torch.zeros_like(count)
            for row in self.captures:
                for capture in row[layer]:
                    normalized = F.normalize(capture.outputs.float(), dim=-1)
                    pair = torch.einsum("nkd,njd->nkj", normalized, normalized).reshape(-1).double()
                    ids = (capture.indices.unsqueeze(2) * topology.num_experts + capture.indices.unsqueeze(1)).reshape(-1)
                    total.index_add_(0, ids, pair)
                    count.index_add_(0, ids, torch.ones_like(pair))
            matrices.append(torch.where(count > 0, total / count.clamp_min(1), total).reshape(
                topology.num_experts, topology.num_experts).clamp(-1, 1).float())
        errors: list[tuple[tuple[float, ...], ...]] = []
        counts: list[tuple[int, ...]] = []
        costs: list[tuple[float, ...]] = []
        for step, row in enumerate(self.captures):
            error_row, count_row = [], []
            for layer, records in enumerate(row):
                if not records:
                    raise ValueError(f"ESEA captured no tokens at step {step}, layer {layer}.")
                sums = [0.0] * self.topology[layer].top_k
                n = 0
                for capture in records:
                    outputs = capture.outputs.float()
                    weights = capture.weights.float()
                    ref = (outputs * weights.unsqueeze(-1)).sum(dim=1)
                    n += int(ref.shape[0])
                    for width in range(1, self.topology[layer].top_k):
                        selected = select_routes(capture.choice, capture.indices, weights,
                                                 width=width, similarity=matrices[layer], threshold=threshold)
                        positions = (selected.top_indices.unsqueeze(2) == capture.indices.unsqueeze(1)).long().argmax(dim=2)
                        out = outputs.gather(1, positions.unsqueeze(-1).expand(-1, -1, ref.shape[-1]))
                        predicted = (out * selected.top_weights.unsqueeze(-1)).sum(dim=1)
                        cosine = F.cosine_similarity(ref, predicted, dim=-1).clamp(-1, 1)
                        cosine = torch.where((ref == predicted).all(dim=-1), torch.ones_like(cosine), cosine)
                        sums[width - 1] += float((1 - cosine).double().sum())
                error = tuple(min(2.0, max(0.0, value / n)) for value in sums)
                error_row.append(error)
                count_row.append(n)
                costs.append(tuple(value * (1.0 + alpha * timesteps[step]) for value in error))
            errors.append(tuple(error_row))
            counts.append(tuple(count_row))
        widths_flat = solve_exact_budget(costs, budget)
        layer_count = len(self.topology)
        widths = tuple(tuple(widths_flat[i:i + layer_count]) for i in range(0, len(widths_flat), layer_count))
        similarities = tuple(tuple(tuple(float(x) for x in row) for row in matrix.tolist()) for matrix in matrices)
        return ESEASchedule(lineage, widths, similarities, tuple(errors), tuple(counts),
                            float(threshold), float(alpha), budget).validate()
