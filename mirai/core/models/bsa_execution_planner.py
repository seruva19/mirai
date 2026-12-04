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
    BlockSparsePlan, BlockSparseRequest, BlockSparseRow, _block_sparse_scores, block_sparse_attention,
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


_MAX_PLAN_ROWS = 8192
_MAX_PLAN_MEMBERSHIPS = 1_048_576
_MAX_FLEX_BLOCK_METADATA = 262_144
_MAX_FLEX_BUILD_WORK = 16_777_216
_MAX_CSR_SELECTOR_WORK = 16_777_216
_MAX_CSR_METADATA_BYTES = 24 * 1024 * 1024
_MAX_COALESCED_WORKSPACE_BYTES = 16 * 1024 * 1024
_TILED_EXECUTOR_REVISION = "coalesced-kv-tiles-v1"


def _plan_capacity(plan: BlockSparsePlan) -> tuple[int, int, int]:
    if not plan.rows or len(plan.rows) > _MAX_PLAN_ROWS:
        raise _PlanCapacityError("Block-sparse planner row limit exceeded or plan is empty.")
    queries = keys = 0
    for row in plan.rows:
        queries += row.queries.numel()
        keys += row.keys.numel()
        if queries > _MAX_PLAN_MEMBERSHIPS or keys > _MAX_PLAN_MEMBERSHIPS:
            raise _PlanCapacityError("Block-sparse planner token-index limit exceeded.")
    return len(plan.rows), queries, keys


def _flex_shape_capacity(request: BlockSparseRequest, *, include_full_blocks: bool = False) -> int:
    tokens = request.layout.tokens
    if type(tokens) is not int or tokens < 1 or request.query.ndim != 3:
        raise ValueError("Flex sparse plan exceeds its bounded metadata capacity.")
    if type(include_full_blocks) is not bool:
        raise ValueError("Flex sparse full-block metadata selection must be boolean.")
    heads = request.query.shape[1]
    blocks = (tokens + 127) // 128
    metadata_planes = 2 if include_full_blocks else 1
    if (heads < 1 or heads * tokens > _MAX_PLAN_MEMBERSHIPS
            or metadata_planes * heads * blocks * blocks > _MAX_FLEX_BLOCK_METADATA):
        raise ValueError("Flex sparse plan exceeds its bounded metadata capacity.")
    return blocks


def _flex_plan_capacity(request: BlockSparseRequest, plan: BlockSparsePlan, *,
                        include_full_blocks: bool = False) -> None:
    blocks = _flex_shape_capacity(request, include_full_blocks=include_full_blocks)
    try:
        _plan_capacity(plan)
    except _PlanCapacityError as exc:
        raise ValueError("Flex sparse plan exceeds its bounded metadata capacity.") from exc
    work = sum(min(row.queries.numel(), blocks) * min(row.keys.numel(), blocks) for row in plan.rows)
    if work > _MAX_FLEX_BUILD_WORK:
        raise ValueError("Flex sparse plan exceeds its bounded metadata build work.")


def _triton_csr_shape_capacity(
    request: BlockSparseRequest, *, sink_logits: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    """Check the compact executor's launch geometry before plan validation allocates."""
    from mirai.core.models.bsa_csr_triton import _MAX_CSR_MEMBERSHIPS, _SUPPORTED_HEAD_DIMS

    query, key = request.query, request.key
    tokens = request.layout.tokens
    if (type(tokens) is not int or tokens < 1 or query.ndim != 3 or key.ndim != 3
            or query.shape[0] != tokens or key.shape[0] != tokens
            or query.device != key.device or query.dtype != key.dtype
            or query.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or query.shape[-1] != key.shape[-1] or query.shape[-1] not in _SUPPORTED_HEAD_DIMS):
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    heads, kv_heads = query.shape[1], key.shape[1]
    if (heads < 1 or heads > 65_535 or kv_heads < 1 or heads % kv_heads
            or tokens * heads > _MAX_CSR_MEMBERSHIPS):
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    if sink_logits is not None and (
        sink_logits.ndim != 2 or sink_logits.shape[1] != heads or sink_logits.device != query.device
        or not sink_logits.is_floating_point() or sink_logits.shape[0] > _MAX_CSR_MEMBERSHIPS
    ):
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    return tokens, heads, query.shape[-1]


def _triton_csr_plan_capacity(request: BlockSparseRequest, plan: BlockSparsePlan
                               ) -> tuple[int, int, int, int]:
    """Bound logical rows and compact CSR metadata before allocating device buffers."""
    from mirai.core.models.bsa_csr_triton import _MAX_CSR_MEMBERSHIPS, _MAX_CSR_ROWS

    tokens, heads, dimension = _triton_csr_shape_capacity(request)
    if not isinstance(plan, BlockSparsePlan) or not isinstance(plan.rows, tuple):
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    row_count = len(plan.rows)
    if not 1 <= row_count <= _MAX_CSR_ROWS:
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    query_memberships = key_memberships = max_query_row = max_key_row = 0
    for row in plan.rows:
        if (not isinstance(row, BlockSparseRow) or not isinstance(row.queries, torch.Tensor)
                or not isinstance(row.keys, torch.Tensor) or not isinstance(row.log_weights, torch.Tensor)
                or row.queries.ndim != 1 or row.keys.ndim != 1 or row.log_weights.shape != row.keys.shape):
            raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
        query_count, key_count = row.queries.numel(), row.keys.numel()
        if query_count < 1 or key_count < 1:
            raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
        query_memberships += query_count
        key_memberships += key_count
        max_query_row = max(max_query_row, query_count)
        max_key_row = max(max_key_row, key_count)
        if (query_memberships > _MAX_CSR_MEMBERSHIPS or key_memberships > _MAX_CSR_MEMBERSHIPS):
            raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")
    if query_memberships != tokens * heads or key_memberships < row_count:
        raise ValueError("Block-sparse plan exceeds Triton CSR shape or metadata limits.")

    metadata_bytes = 4 * (query_memberships + row_count + 1 + key_memberships * 2)
    max_row_temporary_bytes = max(8 * max_query_row, 4 * max_key_row)
    if metadata_bytes + max_row_temporary_bytes > _MAX_CSR_METADATA_BYTES:
        raise ValueError("Triton CSR metadata exceeds its bounded allocation limit.")
    return row_count, query_memberships, key_memberships, dimension


def _require_triton_csr_device(device: torch.device) -> None:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Triton CSR sparse execution requires a CUDA device.")
    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - device runtime failure
        raise ValueError("Triton CSR sparse execution could not determine CUDA capability.") from exc
    if capability < (8, 0):
        raise ValueError("Triton CSR sparse execution requires CUDA SM80 or newer.")


def _logical_signature(plan: BlockSparsePlan) -> tuple[str, tuple[int, int, int]]:
    shape = _plan_capacity(plan)
    digest = hashlib.sha256()
    for row in plan.rows:
        digest.update(repr((row.sample, row.head, row.queries.tolist(), str(row.queries.dtype), row.queries.stride(),
                            row.keys.tolist(), str(row.keys.dtype), row.keys.stride(),
                            str(row.log_weights.dtype), row.log_weights.stride(),
                            row.log_weights.requires_grad)).encode("ascii"))
    return digest.hexdigest(), shape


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
        _TILED_EXECUTOR_REVISION, logical, _tensor_signature(request.query), _tensor_signature(request.key),
        _tensor_signature(value),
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


def _coalesced_workspace_bytes(query_count: int, key_count: int, value: torch.Tensor,
                               mask: torch.Tensor | None, dtype: torch.dtype) -> int:
    compute_bytes = torch.finfo(dtype).bits // 8
    score_bytes = max(compute_bytes, mask.element_size() if mask is not None and mask.is_floating_point() else 0)
    input_bytes = value.element_size()
    pairs = query_count * key_count
    # This admission estimate is not a bound on allocator or autograd peak memory.
    return (pairs * (8 * score_bytes + 1 + (mask.element_size() if mask is not None else 0))
            + (query_count + key_count) * value.shape[-1] * (input_bytes + compute_bytes)
            + key_count * value.shape[-1] * (input_bytes + score_bytes)
            + key_count * compute_bytes)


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
        offset = 0
        while offset < len(task.tiles):
            tile = physical.tiles[task.tiles[offset]]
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
            end, key_stop = offset + 1, tile.key_stop
            if (physical.spec.query_tile is not None and physical.spec.key_tile is not None
                    and end < len(task.tiles) and 0 <= tile.key_start < tile.key_stop <= row.keys.numel()):
                eager_bytes = _coalesced_workspace_bytes(queries.numel(), row.keys.numel(), value, attn_mask, dtype)
                budget = min(_MAX_COALESCED_WORKSPACE_BYTES, eager_bytes)
                while end < len(task.tiles):
                    candidate = physical.tiles[task.tiles[end]]
                    if ((candidate.row, candidate.query_start, candidate.query_stop) != next_group
                            or candidate.key_start != key_stop or candidate.key_stop <= key_stop
                            or candidate.key_stop > row.keys.numel()
                            or _coalesced_workspace_bytes(queries.numel(), candidate.key_stop - tile.key_start,
                                                          value, attn_mask, dtype) > budget):
                        break
                    key_stop = candidate.key_stop
                    end += 1
            keys = row.keys[tile.key_start:key_stop]
            weights = row.log_weights[tile.key_start:key_stop]
            scores = _block_sparse_scores(request, row, queries, keys, weights, dtype=dtype,
                                          attn_mask=attn_mask, is_causal=is_causal, softcap=softcap)
            kh = row.head // (q.shape[1] // k.shape[1])
            values = value[keys, kh].to(scores.dtype)
            if end == offset + 1:
                maximum, denominator, numerator, active = _merge_softmax_tile(
                    maximum, denominator, numerator, active, scores, values,
                )
            else:
                for index in task.tiles[offset:end]:
                    logical_tile = physical.tiles[index]
                    start = logical_tile.key_start - tile.key_start
                    stop = logical_tile.key_stop - tile.key_start
                    maximum, denominator, numerator, active = _merge_softmax_tile(
                        maximum, denominator, numerator, active, scores[:, start:stop], values[start:stop],
                    )
            offset = end
    if group is not None:
        finish()
    return result


@dataclass(frozen=True)
class FlexSparsePlan:
    """Host-side compact row lookup and FlexAttention block metadata."""

    query_rows: torch.Tensor
    offsets: torch.Tensor
    keys: torch.Tensor
    weights: torch.Tensor
    kv_num_blocks: torch.Tensor
    kv_indices: torch.Tensor
    search_steps: int
    full_kv_num_blocks: torch.Tensor | None = None
    full_kv_indices: torch.Tensor | None = None


def map_flex_plan(request: BlockSparseRequest, plan: BlockSparsePlan, *,
                  classify_full_blocks: bool = False) -> FlexSparsePlan:
    """Map logical rows to bounded FlexAttention metadata without token-pair masks."""
    tokens, heads = request.layout.tokens, request.query.shape[1]
    block_size = 128
    blocks = math.ceil(tokens / block_size)
    if type(classify_full_blocks) is not bool:
        raise ValueError("Flex sparse full-block classification must be boolean.")
    _flex_plan_capacity(request, plan, include_full_blocks=classify_full_blocks)
    query_rows = [[-1] * tokens for _ in range(heads)]
    block_rows = [[set() for _ in range(blocks)] for _ in range(heads)]
    full_block_rows = ([[None for _ in range(blocks)] for _ in range(heads)]
                       if classify_full_blocks else None)
    offsets = [0]
    keys: list[int] = []
    weights: list[float] = []
    longest = 0
    for row_index, row in enumerate(plan.rows):
        queries = row.queries.detach().cpu().tolist()
        row_keys = row.keys.detach().cpu().tolist()
        row_weights = row.log_weights.detach().float().cpu().tolist()
        if (not queries or not row_keys or len(row_keys) != len(row_weights)
                or not 0 <= row.head < heads or any(not 0 <= q < tokens for q in queries)
                or any(not 0 <= k < tokens for k in row_keys)
                or len(set(queries)) != len(queries) or len(set(row_keys)) != len(row_keys)
                or not all(math.isfinite(weight) for weight in row_weights)):
            raise ValueError("Invalid Flex sparse row.")
        ordered = sorted(zip(row_keys, row_weights), key=lambda item: item[0])
        keys.extend(key for key, _ in ordered)
        weights.extend(weight for _, weight in ordered)
        offsets.append(len(keys))
        longest = max(longest, len(row_keys))
        key_blocks = {key // block_size for key in row_keys}
        full_key_blocks: set[int] | None = None
        if classify_full_blocks:
            key_block_counts: dict[int, int] = {}
            for key in row_keys:
                key_block = key // block_size
                key_block_counts[key_block] = key_block_counts.get(key_block, 0) + 1
            full_key_blocks = {
                key_block for key_block, count in key_block_counts.items()
                if count == block_size and (key_block + 1) * block_size <= tokens
            }
        query_blocks = set()
        for query in queries:
            if query_rows[row.head][query] != -1:
                raise ValueError("Flex sparse rows overlap.")
            query_rows[row.head][query] = row_index
            query_blocks.add(query // block_size)
        for query_block in query_blocks:
            block_rows[row.head][query_block].update(key_blocks)
            if full_block_rows is not None:
                selected = (full_key_blocks if (query_block + 1) * block_size <= tokens
                            and full_key_blocks is not None else set())
                previous = full_block_rows[row.head][query_block]
                if previous is None:
                    full_block_rows[row.head][query_block] = set(selected)
                else:
                    previous.intersection_update(selected)
    if any(row == -1 for head in query_rows for row in head):
        raise ValueError("Flex sparse rows must cover every query and head.")
    counts = torch.empty((1, heads, blocks), dtype=torch.int32)
    indices = torch.zeros((1, heads, blocks, blocks), dtype=torch.int32)
    full_counts = torch.empty_like(counts) if full_block_rows is not None else None
    full_indices = torch.zeros_like(indices) if full_block_rows is not None else None
    for head in range(heads):
        for query_block, selected in enumerate(block_rows[head]):
            full = full_block_rows[head][query_block] if full_block_rows is not None else None
            full_blocks = full if full is not None else set()
            partial_blocks = sorted(selected - full_blocks)
            counts[0, head, query_block] = len(partial_blocks)
            if partial_blocks:
                indices[0, head, query_block, :len(partial_blocks)] = torch.tensor(
                    partial_blocks, dtype=torch.int32)
            if full_counts is not None and full_indices is not None:
                ordered_full_blocks = sorted(full_blocks)
                full_counts[0, head, query_block] = len(ordered_full_blocks)
                if ordered_full_blocks:
                    full_indices[0, head, query_block, :len(ordered_full_blocks)] = torch.tensor(
                        ordered_full_blocks, dtype=torch.int32)
    return FlexSparsePlan(torch.tensor(query_rows, dtype=torch.int32), torch.tensor(offsets, dtype=torch.int32),
                          torch.tensor(keys, dtype=torch.int32), torch.tensor(weights, dtype=torch.float32),
                          counts, indices, longest.bit_length(), full_counts, full_indices)


def _validate_flex_execution(request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
                             attn_mask: torch.Tensor | None, sink_logits: torch.Tensor | None) -> None:
    q = request.query
    if q.device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Flex sparse execution requires a CUDA device.")
    from mirai.core.models.attention_backends import attention_backend_status

    status = attention_backend_status("flex", device=q.device, varlen=True)
    if not status.available or status.cuda_capability is None or status.cuda_capability < (8, 0):
        raise ValueError(f"Flex sparse execution requires available FlexAttention on CUDA SM80+: {status.reason}")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or q.shape[-1] not in (16, 32, 64, 128, 256):
        raise ValueError("Flex sparse execution requires FP16/BF16/FP32 and head dimension 16, 32, 64, 128 or 256.")
    tensors = (q, request.key, value, attn_mask, sink_logits, *(row.log_weights for row in plan.rows))
    if torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in tensors):
        raise ValueError("Flex sparse execution supports inference without gradients only.")
    if any(not bool(torch.isfinite(tensor).all()) for tensor in (q, request.key, value)):
        raise ValueError("Flex sparse execution requires finite Q, K and V tensors.")
    if attn_mask is not None and attn_mask.dtype != torch.bool:
        if attn_mask.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Flex sparse additive masks require FP16, BF16 or FP32.")
        if bool((torch.isnan(attn_mask) | torch.isposinf(attn_mask)).any()):
            raise ValueError("Flex sparse additive masks cannot contain NaN or positive infinity.")
    if sink_logits is not None and not bool(torch.isfinite(sink_logits).all()):
        raise ValueError("Flex sparse sink logits must be finite.")


def _flex_modifiers(physical: FlexSparsePlan, *, device: torch.device, tokens: int,
                    attn_mask: torch.Tensor | None, is_causal: bool, softcap: float) -> tuple[Callable, Callable]:
    rows, offsets, keys, weights = (tensor.to(device) for tensor in
                                    (physical.query_rows, physical.offsets, physical.keys, physical.weights))
    steps = physical.search_steps

    def lookup(head, query_index, key_index):
        row = rows[head, query_index.clamp(max=tokens - 1)]
        lo, end = offsets[row], offsets[row + 1]
        hi = end
        for _ in range(steps):
            active = lo < hi
            mid = torch.minimum((lo + hi) // 2, end - 1)
            move = active & (keys[mid] < key_index)
            hi = torch.where(active & ~move, mid, hi)
            lo = torch.where(move, mid + 1, lo)
        position = torch.minimum(lo, end - 1)
        return position, (lo < end) & (keys[position] == key_index)

    def mask_mod(batch, head, query_index, key_index):
        _, selected = lookup(head, query_index, key_index)
        allowed = selected & (query_index < tokens) & (key_index < tokens)
        if is_causal:
            allowed = allowed & (key_index <= query_index)
        if attn_mask is not None and attn_mask.dtype == torch.bool:
            qi, ki = query_index.clamp(max=tokens - 1), key_index.clamp(max=tokens - 1)
            if attn_mask.ndim == 2:
                allowed = allowed & attn_mask[qi, ki]
            else:
                mask_head = 0 if attn_mask.shape[0] == 1 else head
                allowed = allowed & attn_mask[mask_head, qi, ki]
        return allowed

    def score_mod(score, batch, head, query_index, key_index):
        position, _ = lookup(head, query_index, key_index)
        if softcap:
            score = softcap * torch.tanh(score / softcap)
        score = score + weights[position]
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            qi, ki = query_index.clamp(max=tokens - 1), key_index.clamp(max=tokens - 1)
            if attn_mask.ndim == 2:
                score = score + attn_mask[qi, ki]
            else:
                mask_head = 0 if attn_mask.shape[0] == 1 else head
                score = score + attn_mask[mask_head, qi, ki]
        return score

    return mask_mod, score_mod


def _flex_full_block_metadata_enabled(request: BlockSparseRequest, *,
                                      attn_mask: torch.Tensor | None, is_causal: bool) -> bool:
    if is_causal or (attn_mask is not None and attn_mask.dtype == torch.bool):
        return False
    if request.layout.tokens < 128:
        return False
    try:
        _flex_shape_capacity(request, include_full_blocks=True)
    except ValueError:
        return False
    return True


def _execute_flex(
    request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
    attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None, softcap: float,
) -> torch.Tensor:
    _validate_flex_execution(request, value, plan, attn_mask=attn_mask, sink_logits=sink_logits)
    from torch.nn.attention.flex_attention import BlockMask
    from mirai.core.models.attention_backends import flex_attention_function

    use_full_blocks = _flex_full_block_metadata_enabled(request, attn_mask=attn_mask, is_causal=is_causal)
    physical = map_flex_plan(request, plan, classify_full_blocks=use_full_blocks)
    device = request.query.device
    tokens = request.layout.tokens
    mask_mod, score_mod = _flex_modifiers(physical, device=device, tokens=tokens, attn_mask=attn_mask,
                                          is_causal=is_causal, softcap=softcap)

    block_mask = BlockMask.from_kv_blocks(
        physical.kv_num_blocks.to(device), physical.kv_indices.to(device),
        full_kv_num_blocks=(physical.full_kv_num_blocks.to(device)
                            if physical.full_kv_num_blocks is not None else None),
        full_kv_indices=(physical.full_kv_indices.to(device)
                         if physical.full_kv_indices is not None else None),
        BLOCK_SIZE=128, mask_mod=mask_mod, seq_lengths=(tokens, tokens),
    )
    q, k = request.query.transpose(0, 1).unsqueeze(0), request.key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)
    attended, lse = flex_attention_function(compiled=True)(
        q, k, v, score_mod=score_mod, block_mask=block_mask, scale=request.scale,
        enable_gqa=q.shape[1] != k.shape[1], return_lse=True,
    )
    if sink_logits is not None and sink_logits.numel():
        sink_lse = torch.logsumexp(sink_logits.float(), dim=0).view(1, -1, 1)
        factor = torch.where(torch.isneginf(lse), torch.zeros_like(lse), torch.sigmoid(lse.float() - sink_lse))
        attended = attended.float() * factor.unsqueeze(-1)
    return attended.squeeze(0).transpose(0, 1).to(request.query.dtype)


def _execute_triton_csr(
    request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
    attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None, softcap: float,
) -> torch.Tensor:
    """Execute a validated logical plan through the compact Triton CSR kernel."""
    q, k = request.query, request.key
    _require_triton_csr_device(q.device)
    if (q.ndim != 3 or k.ndim != 3 or value.shape != k.shape
            or q.device != k.device or value.device != k.device or q.dtype != k.dtype or value.dtype != k.dtype
            or q.shape[0] != request.layout.tokens or k.shape[0] != request.layout.tokens
            or q.shape[-1] != k.shape[-1] or k.shape[1] < 1 or q.shape[1] % k.shape[1]):
        raise ValueError("Triton CSR sparse execution requires compatible Q/K/V tensors.")
    tensors = (q, k, value, attn_mask, sink_logits, *(row.log_weights for row in plan.rows))
    if torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in tensors):
        raise ValueError("Triton CSR sparse execution supports inference without gradients only.")

    # Import the optional kernel and its canonical limits only on this execution path.
    from mirai.core.models.bsa_csr_triton import bsa_csr_triton_attention

    _row_count, _query_memberships, key_memberships, _dimension = _triton_csr_plan_capacity(
        request, plan,
    )
    tokens, heads = request.query.shape[:2]

    offsets = [0]
    for row in plan.rows:
        offsets.append(offsets[-1] + row.keys.numel())
    device = q.device
    query_row = torch.full((tokens, heads), -1, device=device, dtype=torch.int32)
    row_offsets = torch.tensor(offsets, device=device, dtype=torch.int32)
    key_indices = torch.empty((key_memberships,), device=device, dtype=torch.int32)
    log_weights = torch.empty((key_memberships,), device=device, dtype=torch.float32)
    start = 0
    for row_index, row in enumerate(plan.rows):
        query_row[row.queries.to(dtype=torch.int64), row.head] = row_index
        stop = offsets[row_index + 1]
        key_indices[start:stop] = row.keys.to(dtype=torch.int32)
        log_weights[start:stop] = row.log_weights.to(dtype=torch.float32)
        start = stop
    output = bsa_csr_triton_attention(
        q, k, value, query_row, row_offsets, key_indices, log_weights,
        attn_mask=attn_mask, is_causal=is_causal, sink_logits=sink_logits,
        softcap=softcap, scale=request.scale,
    )
    if (not isinstance(output, torch.Tensor) or output.shape != q.shape
            or output.dtype != q.dtype or output.device != q.device):
        raise RuntimeError("Triton CSR executor returned an incompatible attention tensor.")
    return output


class BSAExecutionPlanner:
    """Clip-local scheduler and architecture-bound, bounded physical-plan cache."""

    def __init__(self, mode: str, architecture: str, *, profile: CalibrationProfile | None = None,
                 wave_size: int = 8, max_cache: int = 64):
        if (mode not in {"wavealign", "tessera", "flex", "triton_csr"}
                or not isinstance(architecture, str) or not architecture.strip()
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
        if self.mode == "triton_csr":
            return _execute_triton_csr(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                       sink_logits=sink_logits, softcap=softcap)
        if self.mode == "flex":
            return _execute_flex(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                 sink_logits=sink_logits, softcap=softcap)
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
        if self.mode in {"flex", "triton_csr"}:
            raise RuntimeError(f"{self.mode} sparse execution cannot fall back to row scheduling.")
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
