"""Bounded eager selector references for the block-sparse attention contract.

Methods: https://arxiv.org/abs/2609.38978, https://arxiv.org/abs/2610.21129,
https://arxiv.org/abs/2610.11302, https://arxiv.org/abs/2606.23019,
https://arxiv.org/abs/2610.06801, https://arxiv.org/abs/2609.37001,
https://arxiv.org/abs/2610.14672.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import torch

from mirai.core.models.block_sparse_video_attention import (
    BlockSparsePlan, BlockSparseRequest, _global_row, _row, block_sparse_attention,
)
from mirai.core.models.bsa_selector_names import SELECTORS

_MAX_PRIOR_BYTES = 16 * 1024 * 1024
_MAX_PRIOR_VALUES = 1_000_000


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _sha(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def west_adapter_signature(model: torch.nn.Module) -> str:
    """Bind inference adapter settings that are not persistent tensors."""
    from mirai.core.models.adapters.lora import LoRAExpertTensorParametrization, LoRALinear

    adapters = []
    for name, module in model.named_modules():
        if isinstance(module, (LoRALinear, LoRAExpertTensorParametrization)):
            if (module.training or module._timestep_mask_per_sample is not None
                    or module._timestep_mask_uniform is not None or module._tc_gate_hypernet is not None):
                raise ValueError("WEST does not support training or dynamic adapter gates.")
            scalars = (float(module._lora_scale), float(module._rank_schedule_scale), float(module._alpha()))
            if not all(math.isfinite(value) for value in scalars):
                raise ValueError("WEST requires finite adapter scaling.")
            adapters.append((name, module.rank, module.use_rslora, module.use_dora, *scalars))
    return _digest(adapters)


def fingerprint_west_model(model: torch.nn.Module) -> str:
    """Bind persistent tensors and non-persistent adapter settings used at inference."""
    from mirai.core.moe.routing.esea_schedule import fingerprint_model

    return _digest({"model_sha256": fingerprint_model(model), "adapter_sha256": west_adapter_signature(model)})


@dataclass(frozen=True)
class WestPrior:
    """Versioned per-layer/head threshold maps for one calibrated visual grid."""

    model_sha256: str
    calibration_sha256: str
    grid: tuple[int, int, int]
    block_size: int
    sigmas: tuple[float, ...]
    maps: dict[str, list]

    def validate(self) -> None:
        if (not _sha(self.model_sha256) or not _sha(self.calibration_sha256)
                or len(self.grid) != 3 or any(type(x) is not int or x < 1 for x in self.grid)
                or math.prod(self.grid) > 1024
                or type(self.block_size) is not int or self.block_size < 1
                or not 1 <= len(self.sigmas) <= 1024
                or any(type(s) not in (int, float) or not 0 < s <= 1 or not math.isfinite(s)
                                          for s in self.sigmas)
                or any(a <= b for a, b in zip(self.sigmas, self.sigmas[1:]))
                or not isinstance(self.maps, dict) or not self.maps or len(self.maps) > 1024):
            raise ValueError("Invalid WEST prior lineage or geometry.")
        count = (math.prod(self.grid) + self.block_size - 1) // self.block_size
        total = 0
        covered = set()
        for key, heads in self.maps.items():
            parts = key.split(":") if isinstance(key, str) else []
            if (len(parts) != 2 or any(len(part) > 10 or not part.isascii() or not part.isdecimal()
                                       or str(int(part)) != part for part in parts)
                    or int(parts[1]) >= len(self.sigmas) or not isinstance(heads, list)
                    or not 1 <= len(heads) <= 256):
                raise ValueError("Invalid WEST layer, step, or heads.")
            covered.add((int(parts[0]), int(parts[1])))
            total += len(heads) * count * count
            if total > _MAX_PRIOR_VALUES:
                raise ValueError("WEST threshold map exceeds the value limit.")
            for matrix in heads:
                if (not isinstance(matrix, list) or len(matrix) != count
                        or any(not isinstance(row, list) or len(row) != count for row in matrix)):
                    raise ValueError("WEST threshold map shape does not match the grid.")
                if any(type(x) not in (int, float) or not 0 < x <= 1 or not math.isfinite(x)
                       for row in matrix for x in row):
                    raise ValueError("Invalid WEST threshold value.")
        layers = {layer for layer, _ in covered}
        if len(covered) != len(layers) * len(self.sigmas):
            raise ValueError("WEST prior must cover every calibrated step for each layer.")

    def save(self, path: str | Path) -> None:
        self.validate()
        data = {"model_sha256": self.model_sha256, "calibration_sha256": self.calibration_sha256,
                "grid": list(self.grid), "block_size": self.block_size,
                "sigmas": list(self.sigmas), "maps": self.maps}
        encoded = json.dumps({"format": "mirai.west", "version": 1, "data": data,
                              "sha256": _digest(data)}, sort_keys=True, allow_nan=False).encode()
        if len(encoded) > _MAX_PRIOR_BYTES:
            raise ValueError("WEST prior exceeds the file size limit.")
        target = Path(path)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(encoded)
        os.replace(temporary, target)

    @classmethod
    def load(cls, path: str | Path, *, model_sha256: str) -> WestPrior:
        try:
            def unique(pairs):
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("Duplicate WEST artifact key.")
                    result[key] = value
                return result

            def bounded_integer(value):
                if len(value) > 12:
                    raise ValueError("WEST integer is too large.")
                return int(value)

            def bounded_float(value):
                if len(value) > 64:
                    raise ValueError("WEST number is too large.")
                return float(value)

            with Path(path).open("rb") as stream:
                encoded = stream.read(_MAX_PRIOR_BYTES + 1)
            if len(encoded) > _MAX_PRIOR_BYTES:
                raise ValueError("WEST prior exceeds the file size limit.")
            raw = json.loads(encoded, object_pairs_hook=unique, parse_int=bounded_integer, parse_float=bounded_float)
            if (not isinstance(raw, dict) or set(raw) != {"format", "version", "data", "sha256"}
                    or raw["format"] != "mirai.west" or type(raw["version"]) is not int
                    or raw["version"] != 1 or _digest(raw["data"]) != raw["sha256"]):
                raise ValueError("WEST prior envelope or checksum mismatch.")
            data = raw["data"]
            if (not isinstance(data, dict)
                    or set(data) != {"model_sha256", "calibration_sha256", "grid", "block_size", "sigmas", "maps"}):
                raise ValueError("Invalid WEST prior fields.")
            prior = cls(data["model_sha256"], data["calibration_sha256"], tuple(data["grid"]),
                        data["block_size"], tuple(data["sigmas"]), data["maps"])
            prior.validate()
            if prior.model_sha256 != model_sha256:
                raise ValueError("WEST prior model fingerprint mismatch.")
            return prior
        except (OSError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Cannot load WEST prior.") from exc


def build_west_prior(observations: list[BlockSparseRequest], *, model_sha256: str,
                     calibration_sha256: str, sigmas: tuple[float, ...], block_size: int = 16) -> WestPrior:
    """Aggregate dense calibration attention into per-row union threshold maps.

    Observations must cover each calibrated layer, and the caller fingerprints the
    loaded model and disjoint calibration set. Only one video sample is accepted.
    """
    if not observations or len(observations) > 256 or type(block_size) is not int or block_size < 1:
        raise ValueError("WEST calibration needs observations and a positive block size.")
    observations[0].validate()
    if len(observations[0].layout.samples) != 1:
        raise ValueError("WEST calibration requires a single video sample.")
    grid = observations[0].layout.samples[0].grid
    maps: dict[str, torch.Tensor] = {}
    for request in observations:
        request.validate()
        if len(request.layout.samples) != 1 or request.layout.samples[0].grid != grid:
            raise ValueError("WEST calibration requires a single consistent video grid.")
        sample = request.layout.samples[0]
        if request.layout.tokens > 1024:
            raise ValueError("WEST calibration is limited to 1024 packed tokens.")
        groups = list(sample.video.split(block_size))
        if request.query.shape[1] * len(groups) ** 2 > _MAX_PRIOR_VALUES:
            raise ValueError("WEST calibration threshold map exceeds the value limit.")
        thresholds = torch.empty((request.query.shape[1], len(groups), len(groups)), dtype=torch.float64)
        for head in range(request.query.shape[1]):
            kh = head // (request.query.shape[1] // request.key.shape[1])
            sizes = torch.tensor([group.numel() for group in groups], device=request.query.device)
            significance = torch.stack([_exact_mass(request, queries, groups, head, kh, sample.global_keys)
                                        / sizes for queries in groups])
            order = torch.argsort(significance.flatten(), descending=True, stable=True).cpu()
            ranks = torch.empty(len(groups) ** 2, dtype=torch.float64)
            ranks[order] = torch.arange(1, ranks.numel() + 1, dtype=torch.float64) / ranks.numel()
            thresholds[head] = ranks.reshape(len(groups), len(groups))
        if request.step >= len(sigmas):
            raise ValueError("WEST calibration step exceeds its schedule.")
        key = f"{request.layer}:{request.step}"
        if key in maps and maps[key].shape != thresholds.shape:
            raise ValueError("WEST calibration head topology changed.")
        if key not in maps and sum(matrix.numel() for matrix in maps.values()) + thresholds.numel() > _MAX_PRIOR_VALUES:
            raise ValueError("WEST calibration threshold maps exceed the value limit.")
        maps[key] = torch.minimum(maps[key], thresholds) if key in maps else thresholds
    prior = WestPrior(model_sha256, calibration_sha256, tuple(grid), block_size, tuple(sigmas),
                      {layer: matrix.tolist() for layer, matrix in maps.items()})
    prior.validate()
    return prior


def _scale(request: BlockSparseRequest) -> float:
    return request.scale if request.scale is not None else request.query.shape[-1] ** -0.5


def _top_mass(scores: torch.Tensor, threshold: float, minimum: int = 1) -> torch.Tensor:
    if not 0 < threshold <= 1 or not bool(torch.isfinite(scores).all()) or bool((scores < 0).any()):
        raise ValueError("Invalid retained-mass scores or threshold.")
    if threshold == 1:
        return torch.arange(scores.numel(), device=scores.device)
    order = torch.argsort(scores, descending=True, stable=True)
    total = scores.sum()
    if float(total) <= 0:
        return order[:minimum]
    before = scores[order].cumsum(0) - scores[order]
    count = max(minimum, int((before < threshold * total).sum()))
    return order[:min(count, scores.numel())]


def _exact_mass(request: BlockSparseRequest, queries: torch.Tensor, groups: list[torch.Tensor],
                head: int, kh: int, global_keys: torch.Tensor) -> torch.Tensor:
    all_keys = torch.cat((*groups, global_keys))
    probs = (request.query[queries, head].float() @ request.key[all_keys, kh].float().T
             * _scale(request)).softmax(-1)
    offsets = 0
    mass = []
    for group in groups:
        mass.append(probs[:, offsets:offsets + group.numel()].sum(-1).mean())
        offsets += group.numel()
    return torch.stack(mass)


def _centroid_mass(request: BlockSparseRequest, queries: torch.Tensor, groups: list[torch.Tensor],
                   head: int, kh: int, global_keys: torch.Tensor | None = None) -> torch.Tensor:
    video_count = len(groups)
    if global_keys is not None:
        groups = [*groups, *global_keys.split(1)]
    centroids = torch.stack([request.key[group, kh].float().mean(0) for group in groups])
    sizes = torch.tensor([group.numel() for group in groups], device=centroids.device).float()
    logits = request.query[queries, head].float() @ centroids.T * _scale(request) + sizes.log()
    return logits.softmax(-1).mean(0)[:video_count]


def _clusters(x: torch.Tensor, metric: torch.Tensor, count: int, iterations: int = 4) -> list[torch.Tensor]:
    """Deterministic k-means under a positive semidefinite quadratic metric."""
    x = x.float()
    count = min(max(1, count), x.shape[0])
    def distances(centers: torch.Tensor) -> torch.Tensor:
        projected = x @ metric
        center_projected = centers @ metric
        return ((projected * x).sum(-1)[:, None] + (center_projected * centers).sum(-1)[None, :]
                - 2 * projected @ centers.T).clamp_min(0)
    chosen = [0]
    for _ in range(1, count):
        d = distances(x[chosen]).amin(-1)
        d[chosen] = -1
        chosen.append(int(d.argmax()))
    centers = x[chosen]
    for _ in range(iterations):
        labels = distances(centers).argmin(-1)
        centers = torch.stack([x[labels == i].mean(0) if bool((labels == i).any()) else centers[i]
                               for i in range(count)])
    labels = distances(centers).argmin(-1)
    return [torch.nonzero(labels == i, as_tuple=False).flatten() for i in range(count)
            if bool((labels == i).any())]


def _icats_schedule(sigmas: tuple[float, ...], minimum: float) -> tuple[float, ...]:
    if not sigmas or any(not math.isfinite(s) or not 0 < s <= 1 for s in sigmas):
        raise ValueError("iCATS requires a flow-sigma schedule in (0, 1].")
    if len(sigmas) == 1 or minimum == 1:
        return (1.0,) * len(sigmas)
    logsnr = [2 * (math.log(max(1 - s, 1e-8)) - math.log(s)) for s in sigmas]
    if any(b <= a for a, b in zip(logsnr, logsnr[1:])):
        raise ValueError("iCATS requires strictly decreasing flow sigmas.")
    pivot = 1 + min(range(len(logsnr) - 1), key=lambda i: logsnr[i + 1] - logsnr[i])
    slope = math.log(99.0) / max(abs(logsnr[0] - logsnr[pivot]), 1e-8)
    return tuple(minimum + (1 - minimum) / (1 + math.exp(max(-80, min(80, slope * (x - logsnr[pivot])))))
                 for x in logsnr)


def _bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, BlockSparsePlan):
        return sum(_bytes(row.queries) + _bytes(row.keys) + _bytes(row.log_weights) for row in value.rows)
    if isinstance(value, dict):
        return sum(_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_bytes(v) for v in value)
    return 0


def _signature(request: BlockSparseRequest) -> str:
    return _digest((tuple(request.query.shape), tuple(request.key.shape), str(request.query.dtype),
                    str(request.query.device), request.density, request.scale,
                    tuple((sample.grid, tuple(sample.video.tolist()), tuple(sample.global_queries.tolist()),
                           tuple(sample.global_keys.tolist())) for sample in request.layout.samples)))


class SelectorRun:
    """One clip's selector state, partitioned by CFG branch and layer."""

    def __init__(self, selector: str, clip: str, *, prior: WestPrior | None = None,
                 block_size: int = 16, max_bytes: int = 64 * 1024 * 1024):
        if (selector not in SELECTORS or not clip or type(block_size) is not int or block_size < 1
                or type(max_bytes) is not int or max_bytes < 1 or (selector == "west") != (prior is not None)):
            raise ValueError("Invalid selector, clip, prior, or resource bound.")
        if prior is not None:
            prior.validate()
            if prior.block_size != block_size:
                raise ValueError("WEST block size differs from calibration.")
        self.selector, self.clip, self.prior = selector, clip, prior
        self.block_size, self.max_bytes = block_size, max_bytes
        self.schedule: tuple[float, ...] = ()
        self.states: dict[tuple[str, int], dict] = {}

    def configure_schedule(self, sigmas: tuple[float, ...]) -> None:
        if self.schedule or self.states or not sigmas or any(not math.isfinite(s) or not 0 < s <= 1 for s in sigmas):
            raise ValueError("Selector schedule must be set once before attention.")
        if self.prior is not None and tuple(sigmas) != self.prior.sigmas:
            raise ValueError("WEST schedule differs from the calibrated prior.")
        self.schedule = tuple(sigmas)

    def clear(self) -> None:
        self.states.clear()
        self.schedule = ()

    def __getstate__(self):
        raise TypeError("Selector run state is transient.")

    def attention(self, request: BlockSparseRequest, value: torch.Tensor, *, scheduler=None) -> torch.Tensor:
        request.validate()
        if (request.clip != self.clip or not self.schedule or request.step >= len(self.schedule)
                or request.layout.tokens > 1024):
            raise ValueError("Selector clip or schedule lineage mismatch.")
        key = (request.branch, request.layer)
        old = self.states.get(key)
        if old is None and len(self.states) >= 8192:
            raise ValueError("Selector clip state entry limit exceeded.")
        signature = _signature(request)
        if old is not None and (old["signature"] != signature or request.step != old["step"] + 1):
            raise ValueError("Selector shape lineage changed or the step did not advance.")
        if old is None and request.step != 0:
            raise ValueError("Selector state requires the first denoising step.")
        anchor = self.selector == "mc_sparse" and (old is None or request.step % 4 == 0)
        if self.selector == "mc_sparse" and not anchor:
            plan, extra = old["plan"], {}
        else:
            plan, extra = self._plan(request, value, old)
        sparse = block_sparse_attention(request, value, lambda _: plan, scheduler=scheduler)
        state = {"signature": signature, "step": request.step, **extra}
        if self.selector == "mc_sparse":
            if anchor:
                dense = block_sparse_attention(request, value, _dense_plan, scheduler=scheduler)
                state.update(plan=plan, residual=(dense - sparse).detach())
                output = dense
            else:
                state.update(plan=plan, residual=old["residual"])
                output = sparse + old["residual"]
        else:
            output = sparse
        used = sum(_bytes(v) for k, v in self.states.items() if k != key) + _bytes(state)
        if used > self.max_bytes:
            raise ValueError("Selector clip state byte limit exceeded.")
        self.states[key] = state
        return output

    def _plan(self, request: BlockSparseRequest, value: torch.Tensor, old: dict | None) -> tuple[BlockSparsePlan, dict]:
        if value.shape != request.key.shape or value.device != request.key.device or value.dtype != request.key.dtype:
            raise ValueError("Selector requires compatible values.")
        if self.selector == "eg_sparse":
            return self._eg(request, value), {}
        if self.selector == "psa":
            return self._psa(request), {}
        rows, candidates, metrics = [], {}, {}
        for sample_id, sample in enumerate(request.layout.samples):
            fixed = list(sample.video.split(self.block_size))
            if self.selector == "west":
                prior_key = f"{request.layer}:{request.step}"
                if sample.grid != self.prior.grid or prior_key not in self.prior.maps:
                    raise ValueError("WEST grid, layer, or step is absent from the calibrated prior.")
                if len(self.prior.maps[prior_key]) != request.query.shape[1]:
                    raise ValueError("WEST head topology differs from calibration.")
            for head in range(request.query.shape[1]):
                kh = head // (request.query.shape[1] // request.key.shape[1])
                identity = (sample_id, head)
                qgroups, kgroups = fixed, fixed
                if self.selector == "park":
                    q = request.query[sample.video, head].float()
                    kgroups = [sample.video[idx] for idx in _clusters(request.key[sample.video, kh],
                                                                      q.T @ q, len(fixed))]
                elif self.selector == "icats":
                    q = request.query[sample.video, head].float()
                    k = request.key[sample.video, kh].float()
                    metric = old["metrics"].get(identity) if old else None
                    if metric is None:
                        metric = torch.eye(q.shape[1], device=q.device)
                    qgroups = [sample.video[idx] for idx in _clusters(q, metric, len(fixed))]
                    kgroups = [sample.video[idx] for idx in _clusters(k, q.T @ q, len(fixed))]
                    metrics[identity] = (k.T @ k).detach()
                elif self.selector == "mc_sparse":
                    qgroups = _pddp(sample.video, request.query[:, head], self.block_size)
                    kgroups = list(sample.video.split(1))
                selections = []
                for qi, queries in enumerate(qgroups):
                    if request.density == 1:
                        selected = torch.arange(len(kgroups), device=queries.device)
                    elif self.selector == "west":
                        heads = self.prior.maps[prior_key]
                        thresholds = torch.tensor(heads[head][qi], device=queries.device, dtype=torch.float64)
                        selected = torch.nonzero(thresholds <= request.density, as_tuple=False).flatten()
                        if not selected.numel():
                            raise ValueError("WEST density leaves a query row empty; recalibrate or increase density.")
                    elif self.selector == "gsrs":
                        prior = old["candidates"][identity][qi] if old else torch.arange(len(kgroups), device=queries.device)
                        search_groups = [kgroups[i] for i in prior.tolist()]
                        mass = _exact_mass(request, queries, search_groups, head, kh, sample.global_keys)
                        fraction = request.step / max(1, len(self.schedule) - 1)
                        p = 1.0 - (1.0 - request.density) * (0.01 + 0.99 * fraction)
                        selected = prior[_top_mass(mass, p)]
                        candidates.setdefault(identity, []).append(selected if old is None else prior)
                    elif self.selector == "mc_sparse":
                        mass = _exact_mass(request, queries, kgroups, head, kh, sample.global_keys)
                        budget = max(1, math.ceil(request.density * len(kgroups)))
                        selected = torch.argsort(mass, descending=True, stable=True)[:budget]
                    else:
                        mass = _centroid_mass(request, queries, kgroups, head, kh, sample.global_keys)
                        if self.selector == "icats":
                            p = _icats_schedule(self.schedule, request.density)[request.step]
                            minimum = max(1, math.ceil(0.1 * p / ((1 + request.density) / 2) * len(kgroups)))
                            selected = _top_mass(mass, p, minimum)
                        else:
                            budget = max(1, math.ceil(request.density * len(kgroups)))
                            selected = torch.argsort(mass, descending=True, stable=True)[:budget]
                    selections.append((queries, set(selected.tolist())))
                if self.selector == "icats":
                    selections = _merge_tails(selections, self.block_size)
                for queries, selected in selections:
                    keys = torch.cat([kgroups[i] for i in sorted(selected)] + [sample.global_keys])
                    rows.append(_row(sample_id, head, queries, keys))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows)), {"candidates": candidates, "metrics": metrics}

    def _psa(self, request: BlockSparseRequest) -> BlockSparsePlan:
        rows = []
        for sample_id, sample in enumerate(request.layout.samples):
            frames, height, width = sample.grid
            spatial = height * width
            ratio = math.sqrt(request.density)
            tw, sw = max(1, math.ceil(frames * ratio)), max(1, math.ceil(spatial * ratio))
            ts, ss = max(tw + 1, math.ceil(frames / 2)), max(sw + 1, math.ceil(spatial / 2))
            positions = torch.arange(sample.video.numel(), device=sample.video.device)
            for head in range(request.query.shape[1]):
                for position, query in enumerate(sample.video):
                    delta_t = positions.div(spatial, rounding_mode="floor") - position // spatial
                    delta_s = positions.remainder(spatial) - position % spatial
                    mask = ((delta_t.abs().remainder(ts) < tw) & (delta_s.abs().remainder(ss) < sw))
                    keys = torch.cat((sample.video[mask], sample.global_keys))
                    rows.append(_row(sample_id, head, query.reshape(1), keys))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows))

    def _eg(self, request: BlockSparseRequest, value: torch.Tensor) -> BlockSparsePlan:
        rows = []
        for sample_id, sample in enumerate(request.layout.samples):
            groups = list(sample.video.split(self.block_size))
            scores = []
            entropies = []
            for head in range(request.query.shape[1]):
                kh = head // (request.query.shape[1] // request.key.shape[1])
                prob = torch.stack([_centroid_mass(request, group, groups, head, kh) for group in groups])
                entropies.append(-(prob * prob.clamp_min(1e-30).log()).sum(-1).mean())
                norms = torch.stack([value[group, kh].float().mean(0).norm() for group in groups])
                scores.append((prob, prob * norms[None, :]))
            threshold = torch.stack(entropies).median()
            low = [h for h, entropy in enumerate(entropies) if entropy <= threshold]
            pool = torch.stack([scores[h][1] for h in low])
            picked = _top_mass(pool.flatten(), request.density)
            selected = torch.zeros_like(pool, dtype=torch.bool).flatten()
            selected[picked] = True
            selected = selected.reshape(pool.shape)
            for head, (prob, _) in enumerate(scores):
                for qi, queries in enumerate(groups):
                    if head in low:
                        chosen = torch.nonzero(selected[low.index(head), qi], as_tuple=False).flatten()
                        if not chosen.numel():
                            chosen = prob[qi].argmax().reshape(1)
                    else:
                        chosen = _top_mass(prob[qi], request.density)
                    keys = torch.cat([groups[i] for i in sorted(chosen.tolist())] + [sample.global_keys])
                    rows.append(_row(sample_id, head, queries, keys))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows))


def _dense_plan(request: BlockSparseRequest) -> BlockSparsePlan:
    rows = []
    for sample_id, sample in enumerate(request.layout.samples):
        for head in range(request.query.shape[1]):
            rows.append(_row(sample_id, head, sample.video, torch.cat((sample.video, sample.global_keys))))
            rows.extend(_global_row(sample_id, head, sample))
    return BlockSparsePlan(tuple(rows))


def _pddp(indices: torch.Tensor, query: torch.Tensor, tile: int) -> list[torch.Tensor]:
    groups = [indices]
    while any(group.numel() > tile for group in groups):
        updated = []
        for group in groups:
            if group.numel() <= tile:
                updated.append(group)
                continue
            x = query[group].float()
            x = x - x.mean(0)
            _, vectors = torch.linalg.eigh(x.T @ x)
            direction = vectors[:, -1]
            sign = torch.where(direction[direction.abs().argmax()] < 0, -1.0, 1.0)
            projection = x @ (direction * sign)
            order = torch.argsort(projection, stable=True)
            middle = group.numel() // 2
            updated.extend((group[order[:middle]], group[order[middle:]]))
        groups = updated
    return groups


def _merge_tails(groups: list[tuple[torch.Tensor, set[int]]], tile: int) -> list[tuple[torch.Tensor, set[int]]]:
    groups = [(q, set(mask)) for q, mask in groups]
    i = 0
    while i < len(groups):
        q, mask = groups[i]
        choices = [(len(mask ^ other_mask), j) for j, (other, other_mask) in enumerate(groups)
                   if j != i and q.numel() <= tile and other.numel() <= tile
                   and q.numel() + other.numel() <= tile]
        if choices:
            _, j = min(choices)
            other, other_mask = groups[j]
            groups[i] = (torch.cat((q, other)), mask | other_mask)
            groups.pop(j)
            if j < i:
                i -= 1
        else:
            i += 1
    return groups
