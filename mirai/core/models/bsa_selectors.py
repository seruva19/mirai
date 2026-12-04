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
from typing import Callable, ContextManager, Iterable, Protocol
import uuid

import torch

from mirai.core.models.block_sparse_video_attention import (
    BlockSparsePlan, BlockSparseRequest, _global_row, _row, _validate_attention_modifiers, block_sparse_attention,
)
from mirai.core.models.bsa_selector_names import SELECTORS

_MAX_PRIOR_BYTES = 256 * 1024 * 1024
_MAX_PRIOR_VALUES = 8_000_000
_MAX_PRIOR_CELLS = 65_536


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
    branches: tuple[str, ...] = ()
    sampler: str = ""
    geometry: tuple[int, ...] = ()
    cfg_scale: float | None = None
    adapter_sha256: str = ""

    def validate(self) -> None:
        if (not _sha(self.model_sha256) or not _sha(self.calibration_sha256)
                or len(self.grid) != 3 or any(type(x) is not int or x < 1 for x in self.grid)
                or math.prod(self.grid) > 1024
                or type(self.block_size) is not int or self.block_size < 1
                or not 1 <= len(self.sigmas) <= 1024
                or any(type(s) not in (int, float) or not 0 < s <= 1 or not math.isfinite(s)
                                          for s in self.sigmas)
                or any(a <= b for a, b in zip(self.sigmas, self.sigmas[1:]))
                or not isinstance(self.maps, dict) or not self.maps or len(self.maps) > _MAX_PRIOR_CELLS):
            raise ValueError("Invalid WEST prior lineage or geometry.")
        native = bool(self.branches)
        if native:
            if (self.branches not in (("cond",), ("cond", "uncond"))
                    or self.sampler not in {"euler", "unipc"} or len(self.geometry) != 3
                    or any(type(x) is not int or x < 1 for x in self.geometry)
                    or type(self.cfg_scale) not in (int, float) or not math.isfinite(self.cfg_scale)
                    or self.cfg_scale <= 0 or (self.cfg_scale > 1) != (len(self.branches) == 2)
                    or not _sha(self.adapter_sha256)):
                raise ValueError("Invalid WEST native sampling lineage.")
        elif self.sampler or self.geometry or self.cfg_scale is not None or self.adapter_sha256:
            raise ValueError("Invalid legacy WEST lineage.")
        count = (math.prod(self.grid) + self.block_size - 1) // self.block_size
        total = 0
        covered = set()
        layer_heads: dict[int, int] = {}
        for key, heads in self.maps.items():
            parts = key.split(":") if isinstance(key, str) else []
            branch = parts.pop(0) if native and len(parts) == 3 else None
            if (len(parts) != 2 or (native and branch not in self.branches)
                    or any(len(part) > 10 or not part.isascii() or not part.isdecimal()
                           or str(int(part)) != part for part in parts)
                    or int(parts[1]) >= len(self.sigmas) or not isinstance(heads, list)
                    or not 1 <= len(heads) <= 256):
                raise ValueError("Invalid WEST layer, step, or heads.")
            covered.add((branch, int(parts[0]), int(parts[1])))
            layer = int(parts[0])
            if native and layer in layer_heads and layer_heads[layer] != len(heads):
                raise ValueError("WEST head topology differs between branches or steps.")
            layer_heads[layer] = len(heads)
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
        layers = {layer for _, layer, _ in covered}
        if (len(covered) != len(layers) * len(self.sigmas) * (len(self.branches) if native else 1)
                or native and layers != set(range(len(layers)))):
            raise ValueError("WEST prior must cover every calibrated step for each layer.")

    def save(self, path: str | Path) -> None:
        self.validate()
        data = {"model_sha256": self.model_sha256, "calibration_sha256": self.calibration_sha256,
                "grid": list(self.grid), "block_size": self.block_size,
                "sigmas": list(self.sigmas), "maps": self.maps}
        version = 1
        if self.branches:
            version = 2
            data.update(branches=list(self.branches), sampler=self.sampler, geometry=list(self.geometry),
                        cfg_scale=self.cfg_scale, adapter_sha256=self.adapter_sha256)
        encoded = json.dumps({"format": "mirai.west", "version": version, "data": data,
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
                    or raw["version"] not in (1, 2) or _digest(raw["data"]) != raw["sha256"]):
                raise ValueError("WEST prior envelope or checksum mismatch.")
            data = raw["data"]
            fields = {"model_sha256", "calibration_sha256", "grid", "block_size", "sigmas", "maps"}
            if raw["version"] == 2:
                fields |= {"branches", "sampler", "geometry", "cfg_scale", "adapter_sha256"}
            if not isinstance(data, dict) or set(data) != fields:
                raise ValueError("Invalid WEST prior fields.")
            prior = cls(data["model_sha256"], data["calibration_sha256"], tuple(data["grid"]),
                        data["block_size"], tuple(data["sigmas"]), data["maps"],
                        tuple(data.get("branches", ())), data.get("sampler", ""),
                        tuple(data.get("geometry", ())), data.get("cfg_scale"), data.get("adapter_sha256", ""))
            prior.validate()
            if prior.model_sha256 != model_sha256:
                raise ValueError("WEST prior model fingerprint mismatch.")
            return prior
        except (OSError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Cannot load WEST prior.") from exc


class WestCalibrationAccumulator:
    """Accumulate bounded threshold tensors without retaining Q/K observations."""

    def __init__(self, *, model_sha256: str, calibration_sha256: str, sigmas: tuple[float, ...],
                 block_size: int = 16, branches: tuple[str, ...] = (), sampler: str = "",
                 geometry: tuple[int, ...] = (), cfg_scale: float | None = None,
                 adapter_sha256: str = "", max_map_bytes: int = 256 * 1024 * 1024,
                 max_observations: int = 1_000_000):
        if (type(block_size) is not int or block_size < 1 or type(max_map_bytes) is not int
                or not 1 <= max_map_bytes <= 2 * 1024 * 1024 * 1024
                or type(max_observations) is not int or max_observations < 1
                or not _sha(model_sha256) or not _sha(calibration_sha256)
                or not 1 <= len(sigmas) <= 1024
                or any(type(s) not in (int, float) or not math.isfinite(s) or not 0 < s <= 1 for s in sigmas)
                or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
            raise ValueError("Invalid WEST calibration resource bound.")
        if branches and (branches not in (("cond",), ("cond", "uncond"))
                         or sampler not in {"euler", "unipc"} or len(geometry) != 3
                         or any(type(x) is not int or x < 1 for x in geometry)
                         or type(cfg_scale) not in (int, float) or not math.isfinite(cfg_scale)
                         or cfg_scale <= 0 or (cfg_scale > 1) != (len(branches) == 2)
                         or not _sha(adapter_sha256)):
            raise ValueError("Invalid WEST native sampling lineage.")
        if not branches and (sampler or geometry or cfg_scale is not None or adapter_sha256):
            raise ValueError("Invalid legacy WEST lineage.")
        self.model_sha256, self.calibration_sha256 = model_sha256, calibration_sha256
        self.sigmas, self.block_size = tuple(sigmas), block_size
        self.branches, self.sampler, self.geometry = branches, sampler, geometry
        self.cfg_scale, self.adapter_sha256 = cfg_scale, adapter_sha256
        self.max_map_bytes, self.max_observations = max_map_bytes, max_observations
        self.grid = None
        self.maps: dict[str, torch.Tensor] = {}
        self.map_bytes = 0
        self.working_bytes = 0
        self.serialized_bytes_bound = 0
        self.observations = 0
        self.expected_grid: tuple[int, int, int] | None = None
        self.expected_heads: tuple[int, ...] = ()

    @staticmethod
    def _cost(heads: int, groups: int) -> tuple[int, int, int]:
        values = heads * groups ** 2
        rows = heads * groups
        # Include tensors, nested Python lists and repeated JSON buffers.
        return (values * 8, values * 160 + rows * 64 + heads * 64 + 1024,
                values * 32 + rows * 2 + heads * 2 + 1024)

    def preflight(self, grid: tuple[int, int, int], heads: tuple[int, ...]) -> None:
        if (self.observations or self.expected_heads or len(grid) != 3
                or any(type(v) is not int or v < 1 for v in grid) or math.prod(grid) > 1024
                or not heads or any(type(v) is not int or not 1 <= v <= 256 for v in heads)):
            raise ValueError("Invalid WEST expected grid or head topology.")
        groups = (math.prod(grid) + self.block_size - 1) // self.block_size
        cells = len(self.sigmas) * max(1, len(self.branches))
        costs = [self._cost(head, groups) for head in heads]
        totals = tuple(sum(cost[i] for cost in costs) * cells for i in range(3))
        if (len(heads) * cells > _MAX_PRIOR_CELLS or totals[0] > _MAX_PRIOR_VALUES * 8
                or totals[1] > self.max_map_bytes or totals[2] > _MAX_PRIOR_BYTES):
            raise ValueError("WEST calibration map byte limit exceeded before capture.")
        self.expected_grid, self.expected_heads = tuple(grid), tuple(heads)

    def observe(self, request: BlockSparseRequest, *, sink_logits: torch.Tensor | None = None,
                softcap: float = 0.0) -> None:
        if self.observations >= self.max_observations:
            raise ValueError("WEST calibration observation limit exceeded.")
        request.validate()
        _validate_attention_modifiers(request.query, sink_logits, softcap)
        if sink_logits is not None and not bool(torch.isfinite(sink_logits).all()):
            raise ValueError("WEST calibration requires finite sink logits.")
        if len(request.layout.samples) != 1:
            raise ValueError("WEST calibration requires a single video sample.")
        if self.grid is None:
            self.grid = tuple(request.layout.samples[0].grid)
        if request.layout.samples[0].grid != self.grid:
            raise ValueError("WEST calibration requires a single consistent video grid.")
        if self.expected_heads and (self.grid != self.expected_grid or request.layer >= len(self.expected_heads)
                                    or request.query.shape[1] != self.expected_heads[request.layer]):
            raise ValueError("WEST capture does not match the preflight grid or head topology.")
        if request.step >= len(self.sigmas) or self.branches and request.branch not in self.branches:
            raise ValueError("WEST calibration branch or step exceeds its schedule.")
        sample = request.layout.samples[0]
        if request.layout.tokens > 1024:
            raise ValueError("WEST calibration is limited to 1024 packed tokens.")
        if not bool(torch.isfinite(request.query).all() and torch.isfinite(request.key).all()):
            raise ValueError("WEST calibration requires finite attention inputs.")
        groups = list(sample.video.split(self.block_size))
        key = f"{request.layer}:{request.step}"
        if self.branches:
            key = f"{request.branch}:{key}"
        required, working, serialized = self._cost(request.query.shape[1], len(groups))
        if key not in self.maps and (len(self.maps) >= _MAX_PRIOR_CELLS
                                     or self.map_bytes + required > _MAX_PRIOR_VALUES * 8
                                     or self.working_bytes + working > self.max_map_bytes
                                     or self.serialized_bytes_bound + serialized > _MAX_PRIOR_BYTES):
            raise ValueError("WEST calibration map byte limit exceeded.")
        thresholds = torch.empty((request.query.shape[1], len(groups), len(groups)), dtype=torch.float64)
        for head in range(request.query.shape[1]):
            kh = head // (request.query.shape[1] // request.key.shape[1])
            sizes = torch.tensor([group.numel() for group in groups], device=request.query.device)
            significance = torch.stack([_exact_mass(request, queries, groups, head, kh, sample.global_keys,
                                                    sink_logits=sink_logits, softcap=softcap)
                                        / sizes for queries in groups])
            order = torch.argsort(significance.flatten(), descending=True, stable=True).cpu()
            ranks = torch.empty(len(groups) ** 2, dtype=torch.float64)
            ranks[order] = torch.arange(1, ranks.numel() + 1, dtype=torch.float64) / ranks.numel()
            thresholds[head] = ranks.reshape(len(groups), len(groups))
        if key in self.maps and self.maps[key].shape != thresholds.shape:
            raise ValueError("WEST calibration head topology changed.")
        if key in self.maps:
            torch.minimum(self.maps[key], thresholds, out=self.maps[key])
        else:
            self.maps[key] = thresholds
            self.map_bytes += required
            self.working_bytes += working
            self.serialized_bytes_bound += serialized
        self.observations += 1

    def finish(self) -> WestPrior:
        if self.grid is None or not self.observations:
            raise ValueError("WEST calibration needs observations.")
        prior = WestPrior(self.model_sha256, self.calibration_sha256, self.grid, self.block_size,
                          self.sigmas, {key: value.tolist() for key, value in self.maps.items()},
                          self.branches, self.sampler, self.geometry, self.cfg_scale, self.adapter_sha256)
        prior.validate()
        return prior


class WestCaptureConsumer(Protocol):
    """A provider supplies model lineage and a scoped native capture run."""

    def source_fingerprint(self) -> str: ...
    def adapter_signature(self) -> str: ...
    def layer_count(self) -> int: ...
    def capture_shape(self, geometry: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, ...]]: ...
    def calibration_solver(self, *, sampler: str, steps: int, geometry: tuple[int, int, int],
                           cfg_scale: float, device: str): ...
    def bind(self, accumulator: WestCalibrationAccumulator, seed: int) -> ContextManager: ...


def build_west_prior(observations: Iterable[BlockSparseRequest], *, model_sha256: str,
                     calibration_sha256: str, sigmas: tuple[float, ...], block_size: int = 16) -> WestPrior:
    """Stream caller-supplied dense observations into a legacy shared-branch prior."""
    accumulator = WestCalibrationAccumulator(model_sha256=model_sha256, calibration_sha256=calibration_sha256,
                                             sigmas=sigmas, block_size=block_size)
    for request in observations:
        accumulator.observe(request)
    return accumulator.finish()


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
                head: int, kh: int, global_keys: torch.Tensor, *,
                sink_logits: torch.Tensor | None = None, softcap: float = 0.0) -> torch.Tensor:
    all_keys = torch.cat((*groups, global_keys))
    logits = request.query[queries, head].float() @ request.key[all_keys, kh].float().T * _scale(request)
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    if sink_logits is not None and sink_logits.numel():
        logits = torch.cat((logits, sink_logits[:, head].float().expand(logits.shape[0], -1)), dim=-1)
    probs = logits.softmax(-1)
    offsets = 0
    mass = []
    for group in groups:
        mass.append(probs[:, offsets:offsets + group.numel()].sum(-1).mean())
        offsets += group.numel()
    return torch.stack(mass)


def _centroid_mass(request: BlockSparseRequest, queries: torch.Tensor, groups: list[torch.Tensor],
                   head: int, kh: int, global_keys: torch.Tensor | None = None, *,
                   sink_logits: torch.Tensor | None = None, softcap: float = 0.0) -> torch.Tensor:
    video_count = len(groups)
    if global_keys is not None:
        groups = [*groups, *global_keys.split(1)]
    centroids = torch.stack([request.key[group, kh].float().mean(0) for group in groups])
    sizes = torch.tensor([group.numel() for group in groups], device=centroids.device).float()
    logits = request.query[queries, head].float() @ centroids.T * _scale(request)
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits + sizes.log()
    if sink_logits is not None and sink_logits.numel():
        logits = torch.cat((logits, sink_logits[:, head].float().expand(logits.shape[0], -1)), dim=-1)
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


def _psa_parameters(grid: tuple[int, int, int], density: float) -> tuple[int, int, int, int]:
    frames, height, width = grid
    spatial = height * width
    ratio = math.sqrt(density)
    temporal_width = max(1, math.ceil(frames * ratio))
    spatial_width = max(1, math.ceil(spatial * ratio))
    temporal_period = max(temporal_width + 1, math.ceil(frames / 2))
    spatial_period = max(spatial_width + 1, math.ceil(spatial / 2))
    return temporal_width, spatial_width, temporal_period, spatial_period


def _periodic_prefix_count(count: int, width: int, period: int) -> int:
    complete, remainder = divmod(count, period)
    return complete * width + min(remainder, width)


def _periodic_axis_counts(size: int, width: int, period: int) -> tuple[int, ...]:
    return tuple(
        _periodic_prefix_count(position + 1, width, period)
        + _periodic_prefix_count(size - position, width, period) - 1
        for position in range(size)
    )


def _periodic_axis_positions(size: int, width: int, period: int) -> tuple[tuple[int, ...], ...]:
    positions = []
    for origin in range(size):
        selected = [origin]
        for base in range(0, size, period):
            for distance in range(base, min(base + width, size)):
                if distance == 0:
                    continue
                before, after = origin - distance, origin + distance
                if before >= 0:
                    selected.append(before)
                if after < size:
                    selected.append(after)
        positions.append(tuple(sorted(selected)))
    return tuple(positions)


def _psa_flex_capacity(request: BlockSparseRequest) -> tuple[int, int, int, int]:
    """Prove PSA row, membership, and Flex build-work bounds before row creation."""
    from mirai.core.models.bsa_execution_planner import (
        _MAX_FLEX_BUILD_WORK, _MAX_PLAN_MEMBERSHIPS, _MAX_PLAN_ROWS, _flex_shape_capacity,
    )

    blocks = _flex_shape_capacity(request)
    heads = request.query.shape[1]
    rows = sum(heads * (sample.video.numel() + bool(sample.global_queries.numel()))
               for sample in request.layout.samples)
    queries = heads * request.layout.tokens
    if rows > _MAX_PLAN_ROWS or queries > _MAX_PLAN_MEMBERSHIPS:
        raise ValueError("Flex sparse plan exceeds its bounded metadata capacity.")
    keys = build_work = 0
    for sample in request.layout.samples:
        frames, height, width = sample.grid
        spatial = height * width
        temporal_width, spatial_width, temporal_period, spatial_period = _psa_parameters(
            sample.grid, request.density)
        temporal_counts = _periodic_axis_counts(frames, temporal_width, temporal_period)
        spatial_counts = _periodic_axis_counts(spatial, spatial_width, spatial_period)
        video_tokens = sample.video.numel()
        global_queries = sample.global_queries.numel()
        global_keys = sample.global_keys.numel()
        has_global_row = bool(global_queries)
        local_memberships = sum(temporal_counts) * sum(spatial_counts)
        keys += heads * (local_memberships + video_tokens * global_keys
                         + (video_tokens + global_keys if has_global_row else 0))
        build_work += heads * sum(
            min(temporal * spatial_count + global_keys, blocks)
            for temporal in temporal_counts for spatial_count in spatial_counts
        )
        if has_global_row:
            build_work += heads * min(global_queries, blocks) * min(video_tokens + global_keys, blocks)
        if keys > _MAX_PLAN_MEMBERSHIPS:
            raise ValueError("Flex sparse plan exceeds its bounded metadata capacity.")
        if build_work > _MAX_FLEX_BUILD_WORK:
            raise ValueError("Flex sparse plan exceeds its bounded metadata build work.")
    return rows, queries, keys, build_work


class SelectorRun:
    """One clip's selector state, partitioned by CFG branch and layer."""

    def __init__(self, selector: str, clip: str, *, prior: WestPrior | None = None,
                 block_size: int = 16, max_bytes: int = 64 * 1024 * 1024,
                 west_modifier_guard: Callable | None = None):
        if (selector not in SELECTORS or not clip or type(block_size) is not int or block_size < 1
                or type(max_bytes) is not int or max_bytes < 1 or (selector == "west") != (prior is not None)):
            raise ValueError("Invalid selector, clip, prior, or resource bound.")
        if prior is not None:
            prior.validate()
            if prior.block_size != block_size:
                raise ValueError("WEST block size differs from calibration.")
        self.selector, self.clip, self.prior = selector, clip, prior
        if west_modifier_guard is not None and (selector != "west" or not callable(west_modifier_guard)):
            raise ValueError("WEST modifier validation requires a family-owned guard.")
        self.west_modifier_guard = west_modifier_guard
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

    def attention(self, request: BlockSparseRequest, value: torch.Tensor, *, scheduler=None,
                  sink_logits: torch.Tensor | None = None, softcap: float = 0.0) -> torch.Tensor:
        request.validate()
        _validate_attention_modifiers(request.query, sink_logits, softcap)
        if self.selector == "west":
            if self.west_modifier_guard is not None:
                self.west_modifier_guard(request, sink_logits, softcap)
            elif sink_logits is not None or softcap:
                raise ValueError("WEST modifiers require matching family-owned lineage.")
        if request.clip != self.clip or not self.schedule or request.step >= len(self.schedule):
            raise ValueError("Selector clip or schedule lineage mismatch.")
        if request.layout.tokens > 1024:
            from mirai.core.models.bsa_execution_planner import BSAExecutionPlanner

            if self.selector != "psa":
                raise ValueError("Modular selectors are limited to 1024 packed tokens.")
            if type(scheduler) is not BSAExecutionPlanner or scheduler.mode != "flex":
                raise ValueError("Large PSA plans require the built-in Flex executor.")
            _psa_flex_capacity(request)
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
            plan, extra = self._plan(request, value, old, sink_logits=sink_logits, softcap=softcap)
        sparse = block_sparse_attention(request, value, lambda _: plan, scheduler=scheduler,
                                        sink_logits=sink_logits, softcap=softcap)
        state = {"signature": signature, "step": request.step, **extra}
        if self.selector == "mc_sparse":
            if anchor:
                dense = block_sparse_attention(request, value, _dense_plan, scheduler=scheduler,
                                               sink_logits=sink_logits, softcap=softcap)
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

    def _plan(self, request: BlockSparseRequest, value: torch.Tensor, old: dict | None, *,
              sink_logits: torch.Tensor | None = None, softcap: float = 0.0) -> tuple[BlockSparsePlan, dict]:
        if value.shape != request.key.shape or value.device != request.key.device or value.dtype != request.key.dtype:
            raise ValueError("Selector requires compatible values.")
        if self.selector == "eg_sparse":
            return self._eg(request, value, sink_logits=sink_logits, softcap=softcap), {}
        if self.selector == "psa":
            return self._psa(request), {}
        rows, candidates, metrics = [], {}, {}
        for sample_id, sample in enumerate(request.layout.samples):
            fixed = list(sample.video.split(self.block_size))
            if self.selector == "west":
                prior_key = f"{request.layer}:{request.step}"
                if self.prior.branches:
                    prior_key = f"{request.branch}:{prior_key}"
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
                        mass = _exact_mass(request, queries, search_groups, head, kh, sample.global_keys,
                                           sink_logits=sink_logits, softcap=softcap)
                        fraction = request.step / max(1, len(self.schedule) - 1)
                        p = 1.0 - (1.0 - request.density) * (0.01 + 0.99 * fraction)
                        selected = prior[_top_mass(mass, p)]
                        candidates.setdefault(identity, []).append(selected if old is None else prior)
                    elif self.selector == "mc_sparse":
                        mass = _exact_mass(request, queries, kgroups, head, kh, sample.global_keys,
                                           sink_logits=sink_logits, softcap=softcap)
                        budget = max(1, math.ceil(request.density * len(kgroups)))
                        selected = torch.argsort(mass, descending=True, stable=True)[:budget]
                    else:
                        mass = _centroid_mass(request, queries, kgroups, head, kh, sample.global_keys,
                                              sink_logits=sink_logits, softcap=softcap)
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
            tw, sw, ts, ss = _psa_parameters(sample.grid, request.density)
            temporal_positions = _periodic_axis_positions(frames, tw, ts)
            spatial_positions = _periodic_axis_positions(spatial, sw, ss)
            video = sample.video.long()
            global_keys = sample.global_keys.long()
            selected_keys = []
            for position in range(sample.video.numel()):
                frame, space = divmod(position, spatial)
                offsets = [time * spatial + spatial_position
                           for time in temporal_positions[frame]
                           for spatial_position in spatial_positions[space]]
                offset_ids = torch.tensor(offsets, dtype=torch.long, device=sample.video.device)
                selected_video = video.index_select(0, offset_ids)
                selected_keys.append(torch.cat((selected_video, global_keys)))
            queries = [video[position:position + 1] for position in range(sample.video.numel())]
            global_queries = sample.global_queries.long()
            all_keys = torch.cat((video, global_keys))
            for head in range(request.query.shape[1]):
                rows.extend(_row(sample_id, head, queries[position], selected_keys[position])
                            for position in range(sample.video.numel()))
                if global_queries.numel():
                    rows.append(_row(sample_id, head, global_queries, all_keys))
        return BlockSparsePlan(tuple(rows))

    def _eg(self, request: BlockSparseRequest, value: torch.Tensor, *,
            sink_logits: torch.Tensor | None = None, softcap: float = 0.0) -> BlockSparsePlan:
        rows = []
        for sample_id, sample in enumerate(request.layout.samples):
            groups = list(sample.video.split(self.block_size))
            scores = []
            entropies = []
            for head in range(request.query.shape[1]):
                kh = head // (request.query.shape[1] // request.key.shape[1])
                prob = torch.stack([_centroid_mass(request, group, groups, head, kh,
                                                   sink_logits=sink_logits, softcap=softcap) for group in groups])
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
