"""Bounded reference planning for block-sparse attention execution.

Row ordering follows https://arxiv.org/abs/2609.34814. The separation of
logical connectivity, physical tiles and tasks follows
https://arxiv.org/abs/2609.25869.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import torch

from mirai.core.models.block_sparse_video_attention import (
    BlockSparsePlan, BlockSparseRequest, _block_sparse_scores, block_sparse_attention,
)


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
    signature: str | None = None
    baseline_ms: float | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.spec, PhysicalSpec)
                or any(type(v) is not int or v < 1 for v in (self.rows, self.queries, self.keys))
                or type(self.latency_ms) not in (int, float)
                or not math.isfinite(self.latency_ms) or self.latency_ms <= 0
                or self.signature is not None and (not isinstance(self.signature, str)
                    or len(self.signature) != 64 or any(c not in "0123456789abcdef" for c in self.signature))
                or self.baseline_ms is not None and (type(self.baseline_ms) not in (int, float)
                    or not math.isfinite(self.baseline_ms) or self.baseline_ms <= 0)):
            raise ValueError("Invalid block-sparse calibration measurement.")


@dataclass(frozen=True)
class CalibrationProfile:
    architecture: str
    executor: str
    measurements: tuple[CalibrationMeasurement, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.architecture, str) or not self.architecture.strip()
                or self.executor not in ("eager_rows", "torch_tiles") or not isinstance(self.measurements, tuple)
                or len(self.measurements) > 100
                or any(not isinstance(item, CalibrationMeasurement) for item in self.measurements)):
            raise ValueError("Invalid block-sparse calibration profile.")
        if self.executor == "eager_rows":
            if any(m.signature is not None or m.baseline_ms is not None for m in self.measurements):
                raise ValueError("Eager-row profiles cannot contain tiled workload measurements.")
        elif any(m.signature is None or m.baseline_ms is None or m.spec.query_tile is None
                 or m.spec.key_tile is None for m in self.measurements):
            raise ValueError("Tiled profiles require a workload signature, baseline and tile dimensions.")
        baselines: dict[str, float] = {}
        for item in self.measurements:
            if item.signature is not None:
                previous = baselines.setdefault(item.signature, item.baseline_ms)
                if previous != item.baseline_ms:
                    raise ValueError("Tiled measurements for one workload require the same baseline.")
        identities = [(m.spec, m.rows, m.queries, m.keys, m.signature) for m in self.measurements]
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
        if (type(data["version"]) is not int or data["version"] not in (1, 2)
                or not isinstance(data["measurements"], list) or len(data["measurements"]) > 100):
            raise ValueError("Unsupported or oversized block-sparse calibration profile.")
        if (data["version"], data["executor"]) not in ((1, "eager_rows"), (2, "torch_tiles")):
            raise ValueError("Block-sparse profile version and executor do not match.")
        measurements = []
        for item in data["measurements"]:
            expected = {"spec", "rows", "queries", "keys", "latency_ms"}
            if data["version"] == 2:
                expected |= {"signature", "baseline_ms"}
            if not isinstance(item, dict) or set(item) != expected:
                raise ValueError("Invalid block-sparse calibration measurement schema.")
            spec = item["spec"]
            if not isinstance(spec, dict) or set(spec) != {"query_tile", "key_tile", "tiles_per_task", "row_order"}:
                raise ValueError("Invalid block-sparse calibration plan schema.")
            measurements.append(CalibrationMeasurement(PhysicalSpec(**spec), item["rows"], item["queries"],
                                                       item["keys"], item["latency_ms"],
                                                       item.get("signature"), item.get("baseline_ms")))
        return cls(data["architecture"], data["executor"], tuple(measurements))

    def save(self, path: str) -> None:
        measurements = [asdict(item) for item in self.measurements]
        if self.executor == "eager_rows":
            for item in measurements:
                del item["signature"], item["baseline_ms"]
        payload = json.dumps({"version": 1 if self.executor == "eager_rows" else 2,
                              "architecture": self.architecture, "executor": self.executor,
                              "measurements": measurements}, indent=2, allow_nan=False) + "\n"
        if len(payload.encode("utf-8")) > 65536:
            raise ValueError("Block-sparse calibration profile exceeds 64 KiB.")
        with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)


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
        digest.update(repr((row.sample, row.head, row.queries.tolist(), str(row.queries.dtype), row.queries.stride(),
                            row.keys.tolist(), str(row.keys.dtype), row.keys.stride(),
                            str(row.log_weights.dtype), row.log_weights.stride(),
                            row.log_weights.requires_grad)).encode("ascii"))
    return digest.hexdigest(), (len(plan.rows), queries, keys)


def _tensor_signature(tensor: torch.Tensor | None) -> tuple | None:
    if tensor is None:
        return None
    return tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype), tensor.requires_grad


def _workload_signature(
    logical: str, request: BlockSparseRequest, value: torch.Tensor, *,
    attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None,
    softcap: float, query_chunk: int,
) -> str:
    device_type = request.query.device.type
    details = (
        logical, _tensor_signature(request.query), _tensor_signature(request.key), _tensor_signature(value),
        _tensor_signature(attn_mask), _tensor_signature(sink_logits), request.scale, is_causal, softcap,
        query_chunk, torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_autocast_enabled(device_type),
        str(torch.get_autocast_dtype(device_type)), torch.get_float32_matmul_precision(),
        torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(), torch.get_num_interop_threads(),
        torch.__version__, torch.version.cuda,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    return hashlib.sha256(repr(details).encode("ascii")).hexdigest()


def tiled_workload_signature(
    request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
    attn_mask: torch.Tensor | None = None, is_causal: bool = False,
    sink_logits: torch.Tensor | None = None, softcap: float = 0.0, query_chunk: int = 128,
) -> str:
    logical, _ = _logical_signature(plan)
    return _workload_signature(logical, request, value, attn_mask=attn_mask, is_causal=is_causal,
                               sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)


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


def _merge_softmax_tile(
    maximum: torch.Tensor, denominator: torch.Tensor, numerator: torch.Tensor, active: torch.Tensor,
    scores: torch.Tensor, values: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tile_max = scores.amax(dim=-1, keepdim=True)
    tile_active = ~torch.isneginf(tile_max)
    safe_tile_max = torch.where(tile_active, tile_max, torch.zeros_like(tile_max))
    next_max = torch.where(active & tile_active, torch.maximum(maximum, safe_tile_max),
                           torch.where(active, maximum, safe_tile_max))
    old_delta = torch.where(active, maximum - next_max, torch.zeros_like(next_max))
    tile_delta = torch.where(tile_active, safe_tile_max - next_max, torch.zeros_like(next_max))
    old_scale = torch.exp(old_delta).masked_fill(~active, 0)
    tile_scale = torch.exp(tile_delta).masked_fill(~tile_active, 0)
    weights = torch.exp(scores - safe_tile_max)
    denominator = denominator * old_scale + weights.sum(dim=-1, keepdim=True) * tile_scale
    numerator = numerator * old_scale
    if values is not None:
        numerator = numerator + (weights @ values) * tile_scale
    return next_max, denominator, numerator, active | tile_active


def _execute_physical(
    request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, physical: PhysicalPlan, *,
    attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None, softcap: float,
) -> torch.Tensor:
    q, k = request.query, request.key
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    result = torch.empty_like(q)
    group = None
    maximum = denominator = numerator = active = queries = row = None

    def finish() -> None:
        nonlocal maximum, denominator, numerator, active
        if sink_logits is not None and sink_logits.numel():
            sinks = sink_logits[:, row.head].to(dtype).expand(queries.numel(), -1)
            maximum, denominator, numerator, active = _merge_softmax_tile(
                maximum, denominator, numerator, active, sinks, None,
            )
        safe_denominator = torch.where(active, denominator, torch.ones_like(denominator))
        result[queries, row.head] = (numerator / safe_denominator).to(q.dtype)

    for task in physical.tasks:
        for index in task.tiles:
            tile = physical.tiles[index]
            next_group = (tile.row, tile.query_start, tile.query_stop)
            if next_group != group:
                if group is not None:
                    finish()
                group = next_group
                row = plan.rows[tile.row]
                queries = row.queries[tile.query_start:tile.query_stop]
                maximum = torch.zeros((queries.numel(), 1), device=q.device, dtype=dtype)
                denominator = torch.zeros_like(maximum)
                numerator = torch.zeros((queries.numel(), value.shape[-1]), device=q.device, dtype=dtype)
                active = torch.zeros_like(maximum, dtype=torch.bool)
            keys = row.keys[tile.key_start:tile.key_stop]
            weights = row.log_weights[tile.key_start:tile.key_stop]
            scores = _block_sparse_scores(request, row, queries, keys, weights, dtype=dtype,
                                          attn_mask=attn_mask, is_causal=is_causal, softcap=softcap)
            kh = row.head // (q.shape[1] // k.shape[1])
            maximum, denominator, numerator, active = _merge_softmax_tile(
                maximum, denominator, numerator, active, scores, value[keys, kh].to(scores.dtype),
            )
    if group is not None:
        finish()
    return result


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
        self._physical_cache: OrderedDict[tuple, PhysicalPlan] = OrderedDict()

    def select(self, plan: BlockSparsePlan, candidates: Sequence[PhysicalSpec]) -> PhysicalPlan:
        _, shape = _logical_signature(plan)
        return map_physical_plan(plan, self._select_spec(shape, candidates), wave_size=self.wave_size)

    def select_tiles(
        self, request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
        attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None,
        softcap: float, query_chunk: int,
    ) -> PhysicalPlan | None:
        if self.profile is None or self.profile.executor != "torch_tiles":
            return None
        try:
            logical, shape = _logical_signature(plan)
        except _PlanCapacityError:
            return None
        signature = _workload_signature(logical, request, value, attn_mask=attn_mask, is_causal=is_causal,
                                        sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)
        candidates = [item for item in self.profile.measurements
                      if (item.rows, item.queries, item.keys) == shape and item.signature == signature
                      and item.spec.query_tile <= query_chunk and item.latency_ms < item.baseline_ms]
        if not candidates:
            return None
        if len(candidates) > 32:
            raise ValueError("Too many measured physical plans for one block-sparse shape.")
        spec = min(candidates, key=lambda item: item.latency_ms).spec
        required = sum(math.ceil(row.queries.numel() / spec.query_tile)
                       * math.ceil(row.keys.numel() / spec.key_tile) for row in plan.rows)
        if required > 65536:
            return None
        key = (self.architecture, logical, signature, self.profile, spec)
        if key not in self._physical_cache:
            self._physical_cache[key] = map_physical_plan(plan, spec, wave_size=self.wave_size)
            if len(self._physical_cache) > self.max_cache:
                self._physical_cache.popitem(last=False)
        self._physical_cache.move_to_end(key)
        return self._physical_cache[key]

    def execute_tiles(
        self, request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
        attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None,
        softcap: float, query_chunk: int,
    ) -> torch.Tensor | None:
        physical = self.select_tiles(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                     sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)
        if physical is None:
            return None
        return _execute_physical(request, value, plan, physical, attn_mask=attn_mask,
                                 is_causal=is_causal, sink_logits=sink_logits, softcap=softcap)

    def _select_spec(self, shape: tuple[int, int, int], candidates: Sequence[PhysicalSpec]) -> PhysicalSpec:
        if not candidates or len(candidates) > 32 or any(not isinstance(c, PhysicalSpec) for c in candidates):
            raise ValueError("Physical candidate list must contain at most 32 specifications.")
        compatible = [candidate for candidate in candidates if _eager_compatible(candidate)]
        if not compatible:
            raise ValueError("No candidate is supported by the eager row executor.")
        measured = []
        if self.profile is not None and self.profile.executor == "eager_rows":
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
        self._physical_cache.clear()

    def __getstate__(self):
        raise TypeError("Block-sparse planner state is transient.")


def capture_tiled_profile(
    request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan,
    candidates: Sequence[PhysicalSpec], measure: Callable[[Callable[[], torch.Tensor]], float], *,
    attn_mask: torch.Tensor | None = None, is_causal: bool = False,
    sink_logits: torch.Tensor | None = None, softcap: float = 0.0, query_chunk: int = 128,
    cold: bool = False,
) -> CalibrationProfile:
    """Measure an exact selected plan; the caller owns synchronization and any GPU lease.

    The callback must invoke its supplied operation at least once and return a
    positive finite latency in milliseconds. Call this under the same grad and
    autocast settings as the intended execution; changing them inside the
    callback rejects the candidate instead of timing a row fallback. Output
    parity is checked before timing; gradient parity requires separate checks.
    """
    if (not callable(measure) or type(query_chunk) is not int or query_chunk < 1 or type(cold) is not bool
            or not candidates or len(candidates) > 32 or any(not isinstance(spec, PhysicalSpec)
                or spec.query_tile is None or spec.key_tile is None or spec.query_tile > query_chunk
                for spec in candidates) or len(set(candidates)) != len(candidates)):
        raise ValueError("Profile capture requires 1-32 unique supported tiled candidates.")
    logical, shape = _logical_signature(plan)
    signature = _workload_signature(logical, request, value, attn_mask=attn_mask, is_causal=is_causal,
                                    sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)
    architecture = execution_architecture(request.query.device)

    class CapturePlanner(BSAExecutionPlanner):
        def execute_tiles(self, *args, **kwargs):
            output = super().execute_tiles(*args, **kwargs)
            if output is None:
                raise ValueError("Profile capture candidate did not match the measured workload.")
            return output

    def timing(planner: BSAExecutionPlanner | None) -> float:
        calls = 0

        def operation() -> torch.Tensor:
            nonlocal calls
            calls += 1
            if cold and planner is not None:
                planner.clear()
            return block_sparse_attention(request, value, lambda _: plan, attn_mask=attn_mask,
                                          is_causal=is_causal, sink_logits=sink_logits, softcap=softcap,
                                          scheduler=planner, query_chunk=query_chunk)

        elapsed = measure(operation)
        if not calls or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Profile evaluator must execute the operation and return positive finite milliseconds.")
        return float(elapsed)

    baseline_output = block_sparse_attention(request, value, lambda _: plan, attn_mask=attn_mask,
                                             is_causal=is_causal, sink_logits=sink_logits, softcap=softcap,
                                             query_chunk=query_chunk).detach()
    baseline = timing(None)
    measurements = []
    for spec in candidates:
        forced = CalibrationMeasurement(spec, *shape, .001, signature, 1e30)
        planner = CapturePlanner("tessera", architecture,
                                 profile=CalibrationProfile(architecture, "torch_tiles", (forced,)))
        candidate = block_sparse_attention(request, value, lambda _: plan, attn_mask=attn_mask,
                                           is_causal=is_causal, sink_logits=sink_logits, softcap=softcap,
                                           scheduler=planner, query_chunk=query_chunk).detach()
        tolerance = {torch.bfloat16: .03, torch.float16: .005, torch.float64: 1e-10}.get(request.query.dtype, 1e-5)
        torch.testing.assert_close(candidate, baseline_output, rtol=tolerance, atol=tolerance)
        latency = timing(planner)
        measurements.append(CalibrationMeasurement(spec, *shape, latency, signature, baseline))
    return CalibrationProfile(architecture, "torch_tiles", tuple(measurements))
