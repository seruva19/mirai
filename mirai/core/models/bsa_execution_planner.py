"""Bounded reference planning for block-sparse attention execution.

Row ordering follows https://arxiv.org/abs/2609.34814. The separation of
logical connectivity, physical tiles and tasks follows
https://arxiv.org/abs/2609.25869. No tiled GPU executor is provided here.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import torch

from mirai.core.models.block_sparse_video_attention import BlockSparsePlan


@dataclass(frozen=True)
class PhysicalSpec:
    query_tile: int | None = None
    key_tile: int | None = None
    tiles_per_task: int = 1
    row_order: str = "original"

    def __post_init__(self) -> None:
        if (any(value is not None and (type(value) is not int or value < 1)
                for value in (self.query_tile, self.key_tile))
                or type(self.tiles_per_task) is not int or self.tiles_per_task < 1
                or not isinstance(self.row_order, str) or self.row_order not in {"original", "wavealign"}):
            raise ValueError("Invalid physical block-sparse plan specification.")


@dataclass(frozen=True)
class PhysicalTile:
    row: int
    query_start: int
    query_stop: int
    key_start: int
    key_stop: int


@dataclass(frozen=True)
class PhysicalTask:
    tiles: tuple[int, ...]


@dataclass(frozen=True)
class PhysicalPlan:
    spec: PhysicalSpec
    tiles: tuple[PhysicalTile, ...]
    tasks: tuple[PhysicalTask, ...]


def map_physical_plan(plan: BlockSparsePlan, spec: PhysicalSpec, *, max_tiles: int = 65536,
                      wave_size: int = 8) -> PhysicalPlan:
    """Partition each logical row's query/key product without changing key IDs.

    Tile offsets index the row's query, key, and per-key log-weight arrays.
    Separate key tiles need a softmax reduction across tiles in an executor.
    """
    if (type(max_tiles) is not int or max_tiles < 1
            or type(wave_size) is not int or not 1 <= wave_size <= 64):
        raise ValueError("Invalid physical plan tile limit or wave size.")
    tiles: list[PhysicalTile] = []
    tasks: list[PhysicalTask] = []
    order = tuple(range(len(plan.rows)))
    if spec.row_order == "wavealign":
        try:
            _logical_signature(plan)
            order = _wave_order(plan, wave_size)
        except _PlanCapacityError:
            pass
    for row_index in order:
        row = plan.rows[row_index]
        queries, keys = row.queries.numel(), row.keys.numel()
        if (row.queries.ndim != 1 or row.keys.ndim != 1 or not queries or not keys
                or row.log_weights.shape != row.keys.shape):
            raise ValueError("Physical mapping requires nonempty logical rows and per-key weights.")
        qsize, ksize = spec.query_tile or queries, spec.key_tile or keys
        required = math.ceil(queries / qsize) * math.ceil(keys / ksize)
        if len(tiles) + required > max_tiles:
            raise ValueError("Physical plan exceeds its tile limit.")
        for qstart in range(0, queries, qsize):
            indices = []
            for kstart in range(0, keys, ksize):
                indices.append(len(tiles))
                tiles.append(PhysicalTile(row_index, qstart, min(qstart + qsize, queries),
                                          kstart, min(kstart + ksize, keys)))
            for start in range(0, len(indices), spec.tiles_per_task):
                tasks.append(PhysicalTask(tuple(indices[start:start + spec.tiles_per_task])))
    return PhysicalPlan(spec, tuple(tiles), tuple(tasks))


def _eager_compatible(spec: PhysicalSpec) -> bool:
    return spec.query_tile is None and spec.key_tile is None and spec.tiles_per_task == 1


@dataclass(frozen=True)
class CalibrationMeasurement:
    spec: PhysicalSpec
    rows: int
    queries: int
    keys: int
    latency_ms: float

    def __post_init__(self) -> None:
        if (not isinstance(self.spec, PhysicalSpec)
                or any(type(v) is not int or v < 1 for v in (self.rows, self.queries, self.keys))
                or type(self.latency_ms) not in (int, float)
                or not math.isfinite(self.latency_ms) or self.latency_ms <= 0):
            raise ValueError("Invalid block-sparse calibration measurement.")


@dataclass(frozen=True)
class CalibrationProfile:
    architecture: str
    executor: str
    measurements: tuple[CalibrationMeasurement, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.architecture, str) or not self.architecture.strip()
                or self.executor != "eager_rows" or not isinstance(self.measurements, tuple)
                or len(self.measurements) > 100
                or any(not isinstance(item, CalibrationMeasurement) for item in self.measurements)):
            raise ValueError("Invalid block-sparse calibration profile.")
        identities = [(m.spec, m.rows, m.queries, m.keys) for m in self.measurements]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate block-sparse calibration measurement.")

    @classmethod
    def load(cls, path: str) -> CalibrationProfile:
        source = Path(path)
        with source.open("rb") as handle:
            payload = handle.read(65537)
        if len(payload) > 65536:
            raise ValueError("Block-sparse calibration profile exceeds 64 KiB.")
        data = json.loads(payload.decode("utf-8"))
        if not isinstance(data, dict) or set(data) != {"version", "architecture", "executor", "measurements"}:
            raise ValueError("Invalid block-sparse calibration profile schema.")
        if (type(data["version"]) is not int or data["version"] != 1
                or not isinstance(data["measurements"], list) or len(data["measurements"]) > 100):
            raise ValueError("Unsupported or oversized block-sparse calibration profile.")
        measurements = []
        for item in data["measurements"]:
            if not isinstance(item, dict) or set(item) != {"spec", "rows", "queries", "keys", "latency_ms"}:
                raise ValueError("Invalid block-sparse calibration measurement schema.")
            spec = item["spec"]
            if not isinstance(spec, dict) or set(spec) != {"query_tile", "key_tile", "tiles_per_task", "row_order"}:
                raise ValueError("Invalid block-sparse calibration plan schema.")
            measurements.append(CalibrationMeasurement(PhysicalSpec(**spec), item["rows"], item["queries"],
                                                       item["keys"], item["latency_ms"]))
        return cls(data["architecture"], data["executor"], tuple(measurements))


def execution_architecture(device: torch.device) -> str:
    device = torch.device(device)
    if device.type == "cpu":
        return "cpu"
    if device.type != "cuda":
        raise ValueError("Block-sparse planner supports CPU or CUDA devices.")
    major, minor = torch.cuda.get_device_capability(device)
    return f"cuda:sm{major}{minor}:{torch.cuda.get_device_name(device)}"


class _PlanCapacityError(ValueError):
    pass


def _logical_signature(plan: BlockSparsePlan) -> tuple[str, tuple[int, int, int]]:
    if not plan.rows or len(plan.rows) > 8192:
        raise _PlanCapacityError("Block-sparse planner row limit exceeded or plan is empty.")
    digest = hashlib.sha256()
    queries = keys = 0
    for row in plan.rows:
        queries += row.queries.numel()
        keys += row.keys.numel()
        if queries > 1048576 or keys > 1048576:
            raise _PlanCapacityError("Block-sparse planner token-index limit exceeded.")
        digest.update(repr((row.sample, row.head, row.queries.tolist(), row.keys.tolist())).encode("ascii"))
    return digest.hexdigest(), (len(plan.rows), queries, keys)


def _wave_order(plan: BlockSparsePlan, wave_size: int) -> tuple[int, ...]:
    """Group row access vectors by centered SVD distance, then sort each wave by work."""
    original = tuple(range(len(plan.rows)))
    groups: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(plan.rows):
        groups.setdefault((row.sample, row.head), []).append(index)
    result = list(original)
    for indices in groups.values():
        if len(indices) < 3 or len(indices) > 512:
            continue
        accesses = [set(plan.rows[index].keys.tolist()) for index in indices]
        columns = sorted(set().union(*accesses))
        if len(indices) * len(columns) > 524288 or all(keys == accesses[0] for keys in accesses):
            continue
        matrix = torch.zeros((len(indices), len(columns)), dtype=torch.float64)
        column_index = {key: i for i, key in enumerate(columns)}
        for row, keys in enumerate(accesses):
            matrix[row, [column_index[key] for key in sorted(keys)]] = 1
        matrix -= matrix.mean(dim=0, keepdim=True)
        try:
            vectors, values, _ = torch.linalg.svd(matrix, full_matrices=False)
        except RuntimeError:
            continue
        if not values.numel() or float(values[0]) <= 1e-12:
            continue
        rank = min(2, values.numel())
        while rank < values.numel() and math.isclose(float(values[rank - 1]), float(values[rank]),
                                                      rel_tol=1e-8, abs_tol=1e-10):
            rank += 1
        embedding = vectors[:, :rank] * values[:rank]
        distances = torch.cdist(embedding, embedding).square().tolist()
        remaining = set(range(len(indices)))
        local_order = [min(remaining)]
        remaining.remove(local_order[0])
        while remaining:
            previous = local_order[-1]
            chosen = min(remaining, key=lambda i: (round(distances[previous][i], 9), indices[i]))
            local_order.append(chosen)
            remaining.remove(chosen)
        candidate = []
        for start in range(0, len(local_order), wave_size):
            wave = local_order[start:start + wave_size]
            candidate.extend(sorted(wave, key=lambda i: (-len(accesses[i]), indices[i])))

        if (_locality(candidate, accesses, wave_size)
                > _locality(range(len(indices)), accesses, wave_size)):
            for position, local in zip(indices, candidate):
                result[position] = indices[local]
    return tuple(result)


def _locality(order: Sequence[int], accesses: Sequence[set[int]], wave_size: int) -> int:
    return sum(len(accesses[a] & accesses[b])
               for start in range(0, len(order), wave_size)
               for offset, a in enumerate(order[start:start + wave_size])
               for b in order[start + offset + 1:start + wave_size])


class BSAExecutionPlanner:
    """Clip-local scheduler and architecture-bound, bounded physical-plan cache."""

    def __init__(self, mode: str, architecture: str, *, profile: CalibrationProfile | None = None,
                 wave_size: int = 8, max_cache: int = 64):
        if (mode not in {"wavealign", "tessera"} or not isinstance(architecture, str) or not architecture.strip()
                or type(wave_size) is not int or not 1 <= wave_size <= 64
                or type(max_cache) is not int or not 1 <= max_cache <= 256):
            raise ValueError("Invalid block-sparse execution planner settings.")
        if profile is not None and (not isinstance(profile, CalibrationProfile)
                                    or mode != "tessera" or profile.architecture != architecture):
            raise ValueError("Block-sparse calibration profile architecture or planner mismatch.")
        self.mode, self.architecture, self.profile = mode, architecture, profile
        self.wave_size, self.max_cache = wave_size, max_cache
        self._cache: OrderedDict[tuple[str, str, PhysicalSpec], tuple[int, ...]] = OrderedDict()

    def select(self, plan: BlockSparsePlan, candidates: Sequence[PhysicalSpec]) -> PhysicalPlan:
        _, shape = _logical_signature(plan)
        return map_physical_plan(plan, self._select_spec(shape, candidates), wave_size=self.wave_size)

    def _select_spec(self, shape: tuple[int, int, int], candidates: Sequence[PhysicalSpec]) -> PhysicalSpec:
        if not candidates or len(candidates) > 32 or any(not isinstance(c, PhysicalSpec) for c in candidates):
            raise ValueError("Physical candidate list must contain at most 32 specifications.")
        compatible = [candidate for candidate in candidates if _eager_compatible(candidate)]
        if not compatible:
            raise ValueError("No candidate is supported by the eager row executor.")
        measured = []
        if self.profile is not None:
            for candidate in compatible:
                for item in self.profile.measurements:
                    if item.spec == candidate and (item.rows, item.queries, item.keys) == shape:
                        measured.append((item.latency_ms, compatible.index(candidate), candidate))
        return (min(measured, key=lambda item: (item[0], item[1]))[2]
                if len(measured) == len(compatible) else compatible[0])

    def __call__(self, plan: BlockSparsePlan) -> tuple[int, ...]:
        try:
            signature, shape = _logical_signature(plan)
        except _PlanCapacityError:
            return tuple(range(len(plan.rows)))
        candidates = (PhysicalSpec(), PhysicalSpec(row_order="wavealign"))
        spec = (PhysicalSpec(row_order="wavealign") if self.mode == "wavealign"
                else self._select_spec(shape, candidates))
        key = (self.architecture, signature, spec)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        order = (_wave_order(plan, self.wave_size) if spec.row_order == "wavealign"
                 else tuple(range(len(plan.rows))))
        self._cache[key] = order
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)
        return order

    def clear(self) -> None:
        self._cache.clear()

    def __getstate__(self):
        raise TypeError("Block-sparse planner state is transient.")
