"""Layer-wise microbatch gradient accumulation runtime."""

from __future__ import annotations

import inspect
import math
import sqlite3
import tempfile
import zlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field, fields, is_dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from mirai.core.models.compressed_weights.packed.packed_stream_cache import MoEReconstructionCache
from mirai.core.models.compressed_weights.packed.packed_trace import (
    PackedStorageCounter, capture_unique_packed_bytes, packed_phase,
)
from mirai.core.training.residency.activation_compression import (
    decode_int4_block128,
    encode_int4_block128,
    estimate_int4_block128_bytes,
)
from mirai.core.training.residency.residency_plan import (
    EvictionChurnTracker,
    resolve_unified_host_budget,
)

route_capture_reservation = ContextVar("route_capture_reservation", default=None)


ALLOWED_GRAD_ACCUM_SCHEDULES = frozenset({"sequential", "layerwise"})
ALLOWED_LAYERWISE_BOUNDARY_CODECS = frozenset({
    "bf16",
    "int8_block256",
    "fp8_block256",
    "int8_block256_outlier",
    "fp8_block256_outlier",
    "int4_block128",
    "int4_block128_outlier",
})
ALLOWED_LAYERWISE_RNG_MODES = frozenset({"strict_rng_free", "per_microbatch_fork"})

_DEFAULT_CGROUP_MEMORY_MAX_BYTES = 76 * (1024 ** 3)
_DEFAULT_AUTO_BUDGET_FRACTION = 0.5
_INT8_BLOCK_SIZE = 256
COMPRESSED_ANCHOR_MAX_SEGMENT_LENGTH = 4


def estimate_boundary_codec_bytes(numel: int, codec: str, *, element_size: int = 2) -> int:
    """Return exact serialized host bytes for a boundary tensor under the selected codec."""
    count = int(numel)
    if count < 0:
        raise ValueError("numel must be non-negative.")
    codec_name = str(codec).strip().lower()
    if codec_name == "bf16":
        return count * int(element_size)
    if codec_name == "int4_block128":
        return estimate_int4_block128_bytes(count, outlier=False)
    if codec_name == "int4_block128_outlier":
        return estimate_int4_block128_bytes(count, outlier=True)
    if codec_name in {"int8_block256", "fp8_block256", "int8_block256_outlier", "fp8_block256_outlier"}:
        num_blocks = (count + _INT8_BLOCK_SIZE - 1) // _INT8_BLOCK_SIZE
        metadata_bytes = 12 if codec_name.endswith("_outlier") else 4
        return num_blocks * (_INT8_BLOCK_SIZE + metadata_bytes)
    raise ValueError(f"Unsupported layerwise boundary codec {codec!r}.")


@dataclass(frozen=True)
class LayerwiseMicrobatchConfig:
    """Validated runtime settings for layer-wise microbatch execution."""

    window: int = 0
    boundary_codec: str = "bf16"
    boundary_budget_gib: float = 0.0
    vram_tail_layers: int = 0
    rng_mode: str = "strict_rng_free"
    scoped_weight_borrow: bool = False
    backward_oracle_lookahead: int = 1
    joint_host_budget_gib: float = 0.0
    boundary_prefetch: bool = False
    boundary_async_compress: bool = False
    traffic_aware_checkpointing: bool = False
    unified_boundary_budget: bool = False
    route_local_replay: bool = False
    auto_window: bool = False
    pinned_boundary_layers: int = -1
    skip_frozen_prefix: bool = False
    checkpoint_interval: int = 1
    replay_costs_ms: tuple[float, ...] = ()
    replay_read_ms_per_mib: float = 0.0
    replay_read_basis: str = "logical"
    moe_reconstruction_mib: int = 0
    checkpoint_transfer_ms: tuple[float, ...] = ()
    spill_dir: str = ""
    spill_layers: int = 0
    spill_window_mib: int = 0
    spill_run_mib: int = 0

    def resolve_window(self, grad_accum: int) -> int:
        limits = self.spill_layers, self.spill_window_mib, self.spill_run_mib
        if self.spill_dir or any(limits):
            if (not self.spill_dir or not Path(self.spill_dir).is_dir()
                    or any(type(n) is not int or not 0 < n < 2**43 for n in limits)
                    or self.boundary_codec != "bf16" or self.replay_costs_ms or self.auto_window
                    or self.traffic_aware_checkpointing):
                raise ValueError("Boundary spill requires an existing directory, positive limits and fixed bf16 placement.")
        if type(self.checkpoint_interval) is not int or self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive integer.")
        if self.checkpoint_interval > 1 and self.boundary_codec != "bf16":
            raise ValueError("Sparse checkpoints require the bf16 boundary codec.")
        if self.checkpoint_transfer_ms and (not self.replay_costs_ms or len(self.checkpoint_transfer_ms) != 2):
            raise ValueError("Checkpoint transfers require offload and reload costs and per-layer replay costs.")
        rate = self.replay_read_ms_per_mib
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0 or (rate and not self.replay_costs_ms):
            raise ValueError("Replay read cost must be finite and non-negative and requires per-layer replay costs.")
        if self.replay_read_basis not in ("logical", "storage") or (self.replay_read_basis == "storage" and not rate):
            raise ValueError("Storage-based replay planning requires a positive read cost and a valid basis.")
        if type(self.moe_reconstruction_mib) is not int or self.moe_reconstruction_mib < 0 or (
            self.moe_reconstruction_mib and (self.replay_read_basis != "storage" or self.rng_mode != "strict_rng_free")
        ):
            raise ValueError("MoE reconstruction caching requires storage planning and strict_rng_free.")
        g = int(grad_accum)
        if g < 1:
            raise ValueError("grad_accum must be >= 1.")
        m = g if int(self.window) == 0 else int(self.window)
        if m < 1 or m > g:
            raise ValueError(
                f"training.layerwise_microbatch_window ({m}) must satisfy 1 <= M <= gradient_accumulation ({g})."
            )
        return m


@dataclass(frozen=True)
class RoutingRecord:
    """Deterministic routing decisions captured in Phase F for Phase B replay."""

    layer_idx: int
    microbatch_idx: int
    expert_indices: tuple[torch.Tensor, ...] = ()
    union_experts: frozenset[int] = frozenset()
    aux: Any = None
    trace_route_ids: tuple[int, ...] = field(default=(), compare=False, repr=False)


def experts_to_bitset(experts: Sequence[int] | frozenset[int]) -> int:
    """Encode non-negative expert indices as a compact deterministic bitset."""
    mask = 0
    for expert_id in experts:
        idx = int(expert_id)
        if idx < 0:
            raise ValueError(f"Expert index must be >= 0, got {idx}.")
        mask |= 1 << idx
    return mask


@dataclass(frozen=True)
class BackwardLayerOracle:
    """Exact active-expert set captured in Phase F for one Phase B layer."""

    layer_idx: int
    active_experts: frozenset[int]
    active_bitset: int
    microbatch_count: int
    is_tail_layer: bool = False
    first_use: tuple[int, ...] = ()


@dataclass(frozen=True)
class BackwardOraclePlan:
    """Intra-step Phase F -> Phase B deterministic active-expert and LIFO tail plan."""

    num_layers: int
    tail_layers: frozenset[int]
    layers: tuple[BackwardLayerOracle, ...]

    def layer(self, layer_idx: int) -> BackwardLayerOracle:
        pos = self.num_layers - 1 - int(layer_idx)
        if pos < 0 or pos >= len(self.layers):
            raise IndexError(f"Layer index {layer_idx} out of range for {self.num_layers} layers.")
        return self.layers[pos]

    def active_experts_for(self, layer_idx: int) -> frozenset[int]:
        return self.layer(layer_idx).active_experts

    def active_bitset_for(self, layer_idx: int) -> int:
        return self.layer(layer_idx).active_bitset

    def lookahead_layers(self, current_layer_idx: int, depth: int = 1) -> tuple[BackwardLayerOracle, ...]:
        """Return up to ``depth`` upcoming Phase B layers strictly after ``current_layer_idx``."""
        count = max(0, int(depth))
        if count == 0:
            return ()
        out: list[BackwardLayerOracle] = []
        for offset in range(1, count + 1):
            target = int(current_layer_idx) - offset
            if target < 0:
                break
            out.append(self.layer(target))
        return tuple(out)

    def eviction_order(
        self,
        current_layer_idx: int,
        resident_extents: Mapping[tuple[int, int], tuple[int, float]],
    ) -> list[tuple[int, int]]:
        """Rank resident ``(layer_idx, expert_id)`` extents from best victim to keep.

        Extents from already-consumed layers or inactive in remaining Phase B
        layers evict first. Remaining extents follow a generalized Belady-MIN
        order weighted by reload time ``extent_bytes / bandwidth_gbps`` so
        slower-device or larger extents are retained ahead of cheaper reloads
        at equal backward distance.
        """
        cur = int(current_layer_idx)

        def _victim_score(item: tuple[tuple[int, int], tuple[int, float]]) -> tuple[int, int, float, int, int]:
            (layer_idx, expert_id), (extent_bytes, bw_gbps) = item
            reload_cost = float(max(0, int(extent_bytes))) / max(float(bw_gbps), 1e-6)
            if layer_idx > cur:
                return (2, 0, -reload_cost, -layer_idx, -expert_id)
            if layer_idx < 0 or layer_idx >= self.num_layers:
                return (2, 0, -reload_cost, -layer_idx, -expert_id)
            oracle = self.layer(layer_idx)
            if expert_id not in oracle.active_experts:
                return (2, 0, -reload_cost, -layer_idx, -expert_id)
            distance = cur - layer_idx
            return (0 if distance == 0 else 1, distance, -reload_cost, -layer_idx, -expert_id)

        ranked = sorted(resident_extents.items(), key=_victim_score, reverse=True)
        return [key for key, _meta in ranked]


def _route_replay_order(records):
    """Minimize new expert IDs between adjacent replays in bounded groups."""
    order = list(range(len(records)))
    # Keep the first boundary prefetch and deterministic tie order intact.
    for start in range(0, len(records), 32):
        group = records[start:start + 32]
        if len(group) < 3 or any(rec is None or not rec.union_experts for rec in group):
            continue
        masks = [experts_to_bitset(rec.union_experts) for rec in group]
        path = [0]
        remaining = list(range(1, len(group)))
        while remaining:
            previous = masks[path[-1]]
            selected = max(remaining, key=lambda i, previous=previous: (previous & masks[i]).bit_count())
            path.append(selected)
            remaining.remove(selected)
        # Compare whole-window adjacency, including the next fixed start.
        next_start = start + len(group)

        def hits(indices, masks=masks, following=next_start):
            count = sum((masks[i] & masks[j]).bit_count() for i, j in zip(indices, indices[1:]))
            if following < len(records) and records[following] is not None:
                count += (masks[indices[-1]] & experts_to_bitset(records[following].union_experts)).bit_count()
            return count

        if hits(path) > hits(range(len(group))):
            order[start:start + len(group)] = [start + i for i in path]
    return tuple(order)


def build_backward_oracle_plan(
    routing_table: Sequence[Sequence[RoutingRecord | None]],
    *,
    num_layers: int,
    vram_tail_layers: int = 0,
    track_first_use: bool = False,
) -> BackwardOraclePlan:
    """Build a deterministic reverse-order Phase B oracle from Phase F routing records."""
    layers_count = int(num_layers)
    tail_count = max(0, min(int(vram_tail_layers), layers_count))
    tail_layers = frozenset(range(layers_count - tail_count, layers_count))
    reverse_entries: list[BackwardLayerOracle] = []
    for layer_idx in range(layers_count - 1, -1, -1):
        merged: set[int] = set()
        first_use = []
        records = routing_table[layer_idx] if layer_idx < len(routing_table) else ()
        for rec in records:
            if rec is not None and rec.union_experts:
                if track_first_use:
                    # The caller supplies records in the layer's replay order.
                    first_use.extend(sorted(rec.union_experts.difference(merged)))
                merged.update(int(e) for e in rec.union_experts)
        frozen = frozenset(merged)
        reverse_entries.append(
            BackwardLayerOracle(
                layer_idx=layer_idx,
                active_experts=frozen,
                active_bitset=experts_to_bitset(frozen),
                microbatch_count=len(records),
                is_tail_layer=layer_idx in tail_layers,
                first_use=tuple(first_use),
            )
        )
    return BackwardOraclePlan(
        num_layers=layers_count,
        tail_layers=tail_layers,
        layers=tuple(reverse_entries),
    )


@runtime_checkable
class LayerwiseMicrobatchAdapter(Protocol):
    """Generic model-family seam for layer-wise microbatching."""

    def num_layers(self) -> int: ...

    def has_trainable_prologue(self) -> bool: ...

    def prologue(self, batch: dict[str, Any], *, requires_grad: bool) -> tuple[torch.Tensor, Any]: ...

    def forward_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        cond_state: Any,
        *,
        record_routing: bool = False,
        replay_routing: RoutingRecord | None = None,
    ) -> tuple[torch.Tensor, RoutingRecord | None]: ...

    def epilogue_and_loss(
        self,
        hidden_last: torch.Tensor,
        cond_state: Any,
        batch: dict[str, Any],
        *,
        grad_accum: int,
    ) -> Any: ...

    def enter_layer_residency(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> AbstractContextManager[None]: ...

    def prefetch_layer(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> None: ...

    def release_step_leases(self) -> None: ...


def detect_cgroup_memory_max_bytes() -> int:
    """Read Linux cgroup v2 memory.max when finite, defaulting to 76 GiB."""
    cgroup_path = Path("/sys/fs/cgroup/memory.max")
    try:
        raw = cgroup_path.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            parsed = int(raw)
            if parsed > 0:
                return parsed
    except OSError:
        pass
    return _DEFAULT_CGROUP_MEMORY_MAX_BYTES


def _quantize_int8_block(tensor: torch.Tensor, block_size: int = _INT8_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.dtype]:
    orig_shape = tuple(tensor.shape)
    orig_dtype = tensor.dtype
    flat = tensor.detach().float().reshape(-1)
    numel = flat.numel()
    pad = (-numel) % block_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.view(-1, block_size)
    max_abs = blocks.abs().amax(dim=1, keepdim=True)
    scales = (max_abs / 127.0).clamp_min(1e-8)
    quantized = torch.round(blocks / scales).clamp(-127.0, 127.0).to(torch.int8)
    return quantized, scales.squeeze(1).to(torch.float32), orig_shape, orig_dtype


def _dequantize_int8_block(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: tuple[int, ...],
    orig_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    q = quantized.to(device=device, non_blocking=True).to(dtype=torch.float32)
    s = scales.to(device=device, non_blocking=True).to(dtype=torch.float32).unsqueeze(1)
    numel = 1
    for dim in orig_shape:
        numel *= dim
    out = (q * s).reshape(-1)[:numel].reshape(orig_shape)
    return out.to(dtype=orig_dtype)


def _encode_boundary_blocks(src, codec):
    if codec == "int4_block128":
        return encode_int4_block128(src, outlier=False)
    if codec == "int4_block128_outlier":
        return encode_int4_block128(src, outlier=True)
    if codec == "int8_block256":
        return _quantize_int8_block(src)[:2]
    flat = src.detach().reshape(-1).float()
    pad = (-flat.numel()) % _INT8_BLOCK_SIZE
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(-1, _INT8_BLOCK_SIZE)
    preserve = codec.endswith("_outlier")
    if preserve:
        # Keep the first absolute maximum and its index in the scale record.
        # All indices in a block are exactly representable in FP32.
        index = blocks.abs().argmax(dim=1, keepdim=True)
        peak = blocks.gather(1, index)
        blocks = blocks.scatter(1, index, 0.0)
    fp8 = codec.startswith("fp8_")
    limit = 448.0 if fp8 else 127.0
    scale = (blocks.abs().amax(dim=1, keepdim=True) / limit).clamp_min(torch.finfo(torch.float32).tiny)
    normalized = (blocks / scale).clamp(-limit, limit)
    if fp8:
        payload = normalized.to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        payload = normalized.round().to(torch.int8)
    metadata = torch.cat((scale, index.float(), peak), dim=1) if preserve else scale
    return payload, metadata


def _decode_boundary_blocks(entry):
    if entry.codec == "int4_block128":
        return decode_int4_block128(
            entry.tensor, entry.scales, entry.orig_shape, entry.orig_dtype, entry.device, outlier=False
        )
    if entry.codec == "int4_block128_outlier":
        return decode_int4_block128(
            entry.tensor, entry.scales, entry.orig_shape, entry.orig_dtype, entry.device, outlier=True
        )
    payload = entry.tensor.to(device=entry.device, non_blocking=True)
    metadata = entry.scales.to(device=entry.device, non_blocking=True)
    if entry.codec.startswith("fp8_"):
        payload = payload.view(torch.float8_e4m3fn)
    restored = payload.float() * metadata[:, :1]
    if entry.codec.endswith("_outlier"):
        restored.scatter_(1, metadata[:, 1:2].long(), metadata[:, 2:3])
    return restored.flatten()[:math.prod(entry.orig_shape)].reshape(entry.orig_shape).to(entry.orig_dtype)


@dataclass
class _StoredBoundary:
    tensor: torch.Tensor
    scales: torch.Tensor | None
    orig_shape: tuple[int, ...]
    orig_dtype: torch.dtype
    device: torch.device
    codec: str
    event: Any = None
    in_vram: bool = False


def plan_tiered_checkpoints(costs, host_slots, device_slots, offload_ms, reload_ms, *, max_segment_length: int | None = None):
    """Minimize reconstruction and transfers on a linear chain of equal-sized boundaries."""
    n = len(costs)
    if (any(type(c) not in (int, float) or not math.isfinite(c) or c < 0
            for c in (*costs, offload_ms, reload_ms))
            or any(type(s) is not int or not 0 <= s <= n for s in (host_slots, device_slots))):
        raise ValueError("Invalid tiered checkpoint costs or slot counts.")
    if max_segment_length is not None and (type(max_segment_length) is not int or max_segment_length < 1):
        raise ValueError("max_segment_length must be a positive integer or None.")
    if not n:
        return (), frozenset()
    if not host_slots and not device_slots:
        raise ValueError("Layer-wise boundary budget cannot fit the first checkpoint.")
    if max_segment_length is not None and (host_slots + device_slots) * max_segment_length < n:
        raise ValueError("Tiered checkpoint slots cannot satisfy max_segment_length.")
    if device_slots == n:
        return tuple(range(n)), frozenset(range(n))
    return _tiered_plan(tuple(costs), host_slots, device_slots, offload_ms, reload_ms, max_segment_length)


@lru_cache(maxsize=32)
def _tiered_plan(costs, host_slots, device_slots, offload_ms, reload_ms, max_segment_length=None):
    n = len(costs)
    # A host anchor is written once and restored for every endpoint in its segment.
    # Device anchors always dominate recomputation, so use all available device slots.
    segment = _replay_segments(costs)
    parents = {}
    previous = {}
    winner = None
    for host in range(min(host_slots, n - device_slots) + 1):
        current = {}
        for device in range(device_slots + 1):
            used = host + device
            if not used:
                current[0] = [0.0] + [math.inf] * n
                continue
            best = [math.inf] * (n + 1)
            for end in range(used, n - device_slots + device + 1):
                start_min = used - 1
                if max_segment_length is not None:
                    start_min = max(start_min, end - max_segment_length)
                for start in range(start_min, end):
                    replay = segment[start][end]
                    if device:
                        total = current[device - 1][start] + replay
                        if total < best[end]:
                            best[end] = total
                            parents[host, device, end] = start, True
                    if host:
                        total = previous[device][start] + replay + offload_ms + (end - start) * reload_ms
                        if total < best[end]:
                            best[end] = total
                            parents[host, device, end] = start, False
            current[device] = best
        candidate = current[device_slots][n], host
        if math.isfinite(candidate[0]) and (winner is None or candidate < winner):
            winner = candidate
        previous = current
    if winner is None or not math.isfinite(winner[0]):
        raise ValueError("Tiered checkpoint cost overflow or infeasible max_segment_length.")
    host, device, end = winner[1], device_slots, n
    anchors = [0] * n
    resident = set()
    while end:
        start, keep = parents[host, device, end]
        anchors[start:end] = [start] * (end - start)
        if keep:
            resident.add(start)
            device -= 1
        else:
            host -= 1
        end = start
    return tuple(anchors), frozenset(resident)


def _replay_segments(costs):
    n = len(costs)
    segment = [[0.0] * (n + 1) for _ in range(n)]
    for start in range(n):
        path = 0.0
        for end in range(start + 1, n + 1):
            segment[start][end] = segment[start][end - 1] + path
            path += costs[end - 1]
    return segment


def plan_replay_anchors(
    costs: Sequence[float],
    count: int,
    *,
    max_segment_length: int | None = None,
) -> tuple[int, ...]:
    """Map each host layer to the cheapest preceding checkpoint under a fixed slot count."""
    n = len(costs)
    if max_segment_length is not None and (type(max_segment_length) is not int or max_segment_length < 1):
        raise ValueError("max_segment_length must be a positive integer or None.")
    if not n and count == 0:
        return ()
    if not 1 <= count <= n or any(
        type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in costs
    ):
        raise ValueError("Invalid checkpoint count or replay costs.")
    if max_segment_length is not None and count * max_segment_length < n:
        raise ValueError("Checkpoint count cannot satisfy max_segment_length.")
    # Each new endpoint repeats the path from the previous anchor once.
    segment = _replay_segments(costs)
    best = [math.inf] * (n + 1)
    best[0] = 0.0
    parents = []
    for slots in range(1, count + 1):
        previous, best = best, [math.inf] * (n + 1)
        parent = [0] * (n + 1)
        for end in range(slots, n - count + slots + 1):
            start_min = slots - 1
            if max_segment_length is not None:
                start_min = max(start_min, end - max_segment_length)
            if start_min >= end:
                continue
            best[end], parent[end] = min(
                (previous[start] + segment[start][end], start) for start in range(start_min, end)
            )
        parents.append(parent)
    if not math.isfinite(best[n]):
        raise ValueError("Replay anchor plan is infeasible under max_segment_length.")
    end = n
    anchors = [0] * n
    for parent in reversed(parents):
        start = parent[end]
        anchors[start:end] = [start] * (end - start)
        end = start
    return tuple(anchors)


def _cpu_allocations(batch, *, excluded=(), dataset=()):
    pending = [batch]
    seen = set()
    allocations = {}
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.device.type == "cpu" and item.layout == torch.strided:
                storage = item.untyped_storage()
                address = storage.data_ptr()
                if address not in excluded and address not in dataset:
                    allocations[address] = storage.nbytes()
        elif isinstance(item, Mapping):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif is_dataclass(item) and not isinstance(item, type):
            pending.extend(getattr(item, f.name) for f in fields(item))
    return allocations


@dataclass(frozen=True)
class LayerwiseDatasetStorage:
    size: int
    addresses: frozenset[int] = field(repr=False)

    @classmethod
    def from_prepared_data(cls, data):
        # Indexed records load tensor values on access. Only the eager
        # cache owns persistent tensors outside a microbatch window.
        if data.cache_data_access_mode != "full_cache":
            return cls(0, frozenset())
        allocations = _cpu_allocations((data.train_records, data.val_records))
        return cls(sum(allocations.values()), frozenset(allocations))


class _BoundarySpill:
    """One anonymous file per window, with a durable reservation before any payload write."""

    def __init__(self, config, size, capacity):
        if capacity > config.spill_window_mib << 20:
            raise ValueError("Boundary spill exceeds the window write limit.")
        directory = Path(config.spill_dir)
        with closing(sqlite3.connect(directory / "mirai-boundary.sqlite3")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY, reserved INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO budget VALUES (1, 0)")
            used, = db.execute("SELECT reserved FROM budget WHERE id=1").fetchone()
            if type(used) is not int or used < 0 or used + capacity > config.spill_run_mib << 20:
                raise ValueError("Boundary spill exceeds the cumulative write limit.")
            self.reserved = used + capacity
            db.execute("UPDATE budget SET reserved=? WHERE id=1", (self.reserved,))
        self.capacity = capacity
        self.written = 0
        self.records = {}
        self.buffer = torch.empty(size, dtype=torch.uint8, device="cpu")
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)

    def save(self, key, src):
        size = src.numel() * src.element_size()
        if size > self.buffer.numel() or self.written + size > self.capacity:
            raise ValueError("Boundary spill exceeded its reserved size.")
        data = self.buffer[:size]
        data.view(src.dtype).view(src.shape).copy_(src)
        raw = memoryview(data.numpy())
        self.file.seek(self.written)
        pos = 0
        while pos < size:
            written_now = self.file.write(raw[pos:])
            if written_now is None or written_now <= 0:
                raise OSError("Short boundary spill write.")
            pos += written_now
        self.records[key] = self.written, size, src.dtype, src.shape, src.device, zlib.crc32(raw)
        self.written += size

    def restore(self, key):
        offset, size, dtype, shape, device, checksum = self.records[key]
        self.file.seek(offset)
        data = self.buffer[:size]
        raw = memoryview(data.numpy())
        pos = 0
        while pos < size:
            read_now = self.file.readinto(raw[pos:])
            if read_now is None or read_now <= 0:
                raise OSError("Corrupt or incomplete boundary spill.")
            pos += read_now
        if zlib.crc32(raw) != checksum:
            raise OSError("Corrupt or incomplete boundary spill.")
        # Do not let the next read overwrite an in-flight transfer or a CPU view.
        return data.view(dtype).view(shape).to(device=device, copy=True)


class LayerwiseBoundaryStore:
    """Host/VRAM boundary activation store with cgroup-aware budget checks."""

    def __init__(
        self,
        *,
        num_layers: int,
        window: int,
        codec: str = "bf16",
        vram_tail_layers: int = 0,
        budget_gib: float = 0.0,
        joint_host_ram_budget_bytes: int = 0,
        pinned_boundary_layers: int = -1,
        overlap_save: bool = False,
        async_compress: bool = False,
        unified_boundary_budget: bool = False,
        checkpoint_interval: int = 1,
        on_weight_cache_budget_change: Callable[[int], None] | None = None,
        spill_config: LayerwiseMicrobatchConfig | None = None,
    ) -> None:
        if codec not in ALLOWED_LAYERWISE_BOUNDARY_CODECS:
            raise ValueError(f"Unsupported layerwise boundary codec {codec!r}.")
        self.num_layers = int(num_layers)
        self.window = int(window)
        self.codec = codec
        self.vram_tail_layers = max(0, min(int(vram_tail_layers), self.num_layers))
        self.tail_start = self.num_layers - self.vram_tail_layers
        self.pinned_start = 0 if pinned_boundary_layers < 0 else max(0, self.tail_start - pinned_boundary_layers)
        self._overlap_save = overlap_save
        self._async_compress = bool(async_compress)
        self._unified_boundary_budget = bool(unified_boundary_budget)
        self.checkpoint_interval = checkpoint_interval
        self.planned_anchors: tuple[int, ...] = ()
        self.device_anchors: frozenset[int] | None = None
        self._save_stream: torch.cuda.Stream | None = None
        self._last_save: torch.cuda.Event | None = None
        self._save_ring: list[tuple[Any, tuple[torch.Tensor, ...]] | None] = [None, None]
        self._save_ring_idx: int = 0
        self._in_flight_releases: deque[tuple[Any, tuple[torch.Tensor, ...], int]] = deque()
        self.async_compress_saves: int = 0
        self.dma_double_buffer_bytes: int = 0
        self.budget_bytes = (
            int(float(budget_gib) * (1024 ** 3))
            if float(budget_gib) > 0.0
            else int(detect_cgroup_memory_max_bytes() * _DEFAULT_AUTO_BUDGET_FRACTION)
        )
        self.joint_host_ram_budget_bytes = max(0, int(joint_host_ram_budget_bytes))
        self._on_weight_cache_budget_change = on_weight_cache_budget_change
        self._slots: dict[tuple[int, int], _StoredBoundary] = {}
        self.spill_config = spill_config
        self.spill: _BoundarySpill | None = None
        self._return_stream: torch.cuda.Stream | None = None
        self.prefetch_hits = 0
        self._pending_return: tuple[tuple[int, int], torch.Tensor, torch.cuda.Event] | None = None
        self.peak_host_bytes: int = 0
        self.current_host_bytes: int = 0
        self.replay_host_bytes = 0
        self.peak_replay_host_bytes = 0
        self.peak_route_capture_bytes = 0
        self._replay_by_layer: dict[int, int] = {}
        self.input_host_bytes = 0
        self._input_allocations: set[int] = set()
        self.dataset_addresses = frozenset()

    def retain_batch(self, batch) -> None:
        """Charge distinct CPU storage retained by the window's nested input batches."""
        if not self.joint_host_ram_budget_bytes:
            return
        allocations = _cpu_allocations(batch, excluded=self._input_allocations, dataset=self.dataset_addresses)
        size = sum(allocations.values())
        if not size:
            return
        if size > self.available_weight_cache_bytes():
            raise ValueError("Layer-wise input batches exceeded the joint host RAM budget.")
        self._notify_weight_cache_budget(prospective_host_bytes=self.current_host_bytes + size)
        self._input_allocations.update(allocations)
        self.input_host_bytes += size

    @contextmanager
    def route_capture_scope(self):
        """Shrink the cache before staging routes, including simultaneous module captures."""
        charged = 0

        def reserve(size):
            nonlocal charged
            if charged + size > self.available_weight_cache_bytes():
                raise ValueError("Layer-wise routing capture exceeded the joint host RAM budget.")
            charged += size
            self._notify_weight_cache_budget(prospective_host_bytes=self.current_host_bytes + charged)
            self.peak_route_capture_bytes = max(self.peak_route_capture_bytes, charged)

        token = route_capture_reservation.set(reserve)
        try:
            yield
        finally:
            route_capture_reservation.reset(token)
            if charged:
                # Retained route tensors have already moved into the replay budget.
                self._notify_weight_cache_budget()

    def retain_replay(self, layer: int, tensors) -> None:
        """Charge retained CPU routing and RNG storage before publishing the replay record."""
        if not self.joint_host_ram_budget_bytes:
            return
        size = sum(t.untyped_storage().nbytes() for t in tensors if t is not None and t.device.type == "cpu")
        if not size:
            return
        if size > self.available_weight_cache_bytes():
            raise ValueError("Layer-wise replay state exceeded the joint host RAM budget.")
        self._notify_weight_cache_budget(prospective_host_bytes=self.current_host_bytes + size)
        self._replay_by_layer[layer] = self._replay_by_layer.get(layer, 0) + size
        self.replay_host_bytes += size
        self.peak_replay_host_bytes = max(self.peak_replay_host_bytes, self.replay_host_bytes)

    def release_replay(self, layer: int) -> None:
        if size := self._replay_by_layer.pop(layer, 0):
            self.replay_host_bytes -= size
            self._notify_weight_cache_budget()

    @property
    def _active_dma_reservation_bytes(self) -> int:
        return self.dma_double_buffer_bytes if self._unified_boundary_budget else 0

    @property
    def effective_budget_bytes(self) -> int:
        if self.joint_host_ram_budget_bytes > 0:
            return min(self.budget_bytes, self.joint_host_ram_budget_bytes - self.replay_host_bytes - self.input_host_bytes)
        return self.budget_bytes

    def available_weight_cache_bytes(self) -> int:
        """Return remaining host RAM available for weight caching under the joint cap."""
        if self.joint_host_ram_budget_bytes <= 0:
            return 0
        return max(
            0,
            self.joint_host_ram_budget_bytes
            - self.current_host_bytes
            - self._active_dma_reservation_bytes
            - self.replay_host_bytes
            - self.input_host_bytes,
        )

    def _notify_weight_cache_budget(self, *, prospective_host_bytes: int | None = None) -> None:
        if self.joint_host_ram_budget_bytes > 0 and callable(self._on_weight_cache_budget_change):
            used = self.current_host_bytes if prospective_host_bytes is None else int(prospective_host_bytes)
            remaining = (
                self.joint_host_ram_budget_bytes
                - used
                - self._active_dma_reservation_bytes
                - self.replay_host_bytes
                - self.input_host_bytes
            )
            self._on_weight_cache_budget_change(max(0, remaining))

    def estimate_host_bytes_per_boundary(self, sample: torch.Tensor) -> int:
        element_size = 2 if sample.dtype in (torch.bfloat16, torch.float16) else sample.element_size()
        return estimate_boundary_codec_bytes(sample.numel(), self.codec, element_size=element_size)

    def host_layers(self, first_layer: int) -> int:
        if self.device_anchors is not None:
            return len(set(self.planned_anchors) - self.device_anchors)
        count = max(0, self.tail_start - first_layer)
        return (count + self.checkpoint_interval - 1) // self.checkpoint_interval

    def anchor(self, layer: int, first_layer: int) -> int:
        if self.device_anchors is None and layer >= self.tail_start:
            return layer
        if self.planned_anchors:
            return self.planned_anchors[layer - first_layer]
        return layer - (layer - first_layer) % self.checkpoint_interval

    def reload_anchor(self, layer: int, micro_idx: int) -> torch.Tensor:
        key = (layer, micro_idx)
        if self.spill and key in self.spill.records:
            return self.spill.restore(key)
        return self._take_return(key, self._slots[key])

    def check_budget(self, sample: torch.Tensor, *, first_layer: int = 0) -> int:
        host_layers = self.host_layers(first_layer)
        size = self.estimate_host_bytes_per_boundary(sample)
        cfg = self.spill_config
        spilled = 0
        if cfg and cfg.spill_layers:
            spilled = len(range(first_layer, min(self.tail_start, cfg.spill_layers), self.checkpoint_interval))
        dma_overhead = (2 * size) if (self._async_compress and host_layers > spilled) else 0
        self.dma_double_buffer_bytes = dma_overhead
        estimated = (self.window * (host_layers - spilled) + int(bool(spilled))) * size + (
            dma_overhead if self._unified_boundary_budget else 0
        )
        cap_bytes = self.effective_budget_bytes
        if self._unified_boundary_budget and host_layers > spilled:
            mandatory_first = self.window * size + dma_overhead
            if mandatory_first > cap_bytes:
                raise ValueError(
                    f"Unified host RAM budget ({cap_bytes} B) cannot fit the mandatory first layer boundary anchor "
                    f"({mandatory_first} B, M={self.window}, codec={self.codec})."
                )
        if estimated > cap_bytes:
            est_gib = estimated / (1024 ** 3)
            cap_gib = cap_bytes / (1024 ** 3)
            raise ValueError(
                f"Layer-wise boundary store requires ~{est_gib:.3f} GiB host RAM "
                f"(M={self.window}, host_layers={host_layers}, codec={self.codec}), "
                f"exceeding budget {cap_gib:.3f} GiB. Reduce training.layerwise_microbatch_window, "
                "enable training.layerwise_boundary_codec='int8_block256', or raise "
                "training.layerwise_boundary_budget_gib."
            )
        if spilled and cfg:
            self.current_host_bytes = self.peak_host_bytes = size
            self._notify_weight_cache_budget()
            self.spill = _BoundarySpill(cfg, size, self.window * spilled * size)
        return estimated

    def _drain_in_flight_releases(self, *, wait: bool = False) -> None:
        released = 0
        while self._in_flight_releases:
            event, _refs, hb = self._in_flight_releases[0]
            if not wait and event is not None and not event.query():
                break
            if wait and event is not None:
                event.synchronize()
            self._in_flight_releases.popleft()
            released += hb
        if released:
            self.current_host_bytes = max(0, self.current_host_bytes - released)
            self._notify_weight_cache_budget()

    def _offload(self, layer_idx: int, *values: torch.Tensor):
        if layer_idx < self.pinned_start:
            return tuple(value.cpu() for value in values), None
        device = values[0].device
        current = torch.cuda.current_stream(device)
        stream = current
        if self._overlap_save:
            if self._save_stream is None:
                self._save_stream = torch.cuda.Stream(device=device)
            stream = self._save_stream
            if self._last_save is not None:
                current.wait_event(self._last_save)
            stream.wait_stream(current)
        targets = tuple(torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True) for v in values)
        with torch.cuda.stream(stream):
            for value, host in zip(values, targets, strict=True):
                if stream != current:
                    value.record_stream(stream)
                host.copy_(value, non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        if self._overlap_save:
            self._last_save = event
        return targets, event

    def _async_encode_and_offload(self, layer_idx: int, src: torch.Tensor):
        """Double-buffered async CUDA chain: producer -> encode -> D2H."""
        device = src.device
        current = torch.cuda.current_stream(device)
        if self._save_stream is None:
            self._save_stream = torch.cuda.Stream(device=device)
        stream = self._save_stream
        slot = self._save_ring_idx % len(self._save_ring)
        prev = self._save_ring[slot]
        if prev is not None:
            prev_event, _ = prev
            if prev_event is not None:
                prev_event.synchronize()
            self._save_ring[slot] = None
        producer_event = torch.cuda.Event()
        producer_event.record(current)
        with torch.cuda.stream(stream):
            stream.wait_event(producer_event)
            src.record_stream(stream)
            if self.codec != "bf16":
                q, s = _encode_boundary_blocks(src, self.codec)
                encoded = (q, s)
            else:
                encoded = (src,)
            if layer_idx < self.pinned_start:
                encode_done = torch.cuda.Event()
                encode_done.record(stream)
                encode_done.synchronize()
                targets = tuple(v.cpu() for v in encoded)
                self._save_ring[slot] = None
                self._save_ring_idx += 1
                self.async_compress_saves += 1
                return targets, None
            targets = tuple(torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True) for v in encoded)
            for value, host in zip(encoded, targets, strict=True):
                value.record_stream(stream)
                host.copy_(value, non_blocking=True)
            done_event = torch.cuda.Event()
            done_event.record(stream)
        self._save_ring[slot] = (done_event, (src, *encoded))
        self._save_ring_idx += 1
        self._last_save = done_event
        self.async_compress_saves += 1
        return targets, done_event

    def save(self, layer_idx: int, micro_idx: int, tensor: torch.Tensor) -> None:
        key = (int(layer_idx), int(micro_idx))
        in_vram = (int(layer_idx) >= self.tail_start if self.device_anchors is None
                   else layer_idx in self.device_anchors)
        src = tensor.detach()
        if self.spill and self.spill_config and layer_idx < self.spill_config.spill_layers and not in_vram:
            self.spill.save(key, src)
            return
        orig_shape = tuple(src.shape)
        orig_dtype = src.dtype
        device = src.device
        est_bytes = 0 if in_vram else self.estimate_host_bytes_per_boundary(src)
        if not in_vram:
            dma_reserve = self._active_dma_reservation_bytes
            self._drain_in_flight_releases(wait=False)
            if self.current_host_bytes + est_bytes + dma_reserve > self.effective_budget_bytes:
                self._drain_in_flight_releases(wait=True)
            if self.current_host_bytes + est_bytes + dma_reserve > self.effective_budget_bytes:
                raise ValueError("Layer-wise boundary store exceeded its host RAM budget.")
        # Notify the weight cache before allocating host RAM so shared memory stays under cap.
        if not in_vram and est_bytes > 0:
            self._notify_weight_cache_budget(prospective_host_bytes=self.current_host_bytes + est_bytes)
        event = None
        try:
            if self._async_compress and not in_vram and device.type == "cuda":
                targets, event = self._async_encode_and_offload(layer_idx, src)
                if self.codec != "bf16":
                    stored_t, stored_s = targets
                    host_bytes = stored_t.numel() * stored_t.element_size() + stored_s.numel() * stored_s.element_size()
                    self._slots[key] = _StoredBoundary(
                        tensor=stored_t, scales=stored_s, orig_shape=orig_shape,
                        orig_dtype=orig_dtype, device=device, codec=self.codec,
                        event=event, in_vram=in_vram,
                    )
                else:
                    (stored_t,) = targets
                    host_bytes = stored_t.numel() * stored_t.element_size()
                    self._slots[key] = _StoredBoundary(
                        tensor=stored_t, scales=None, orig_shape=orig_shape,
                        orig_dtype=orig_dtype, device=device, codec=self.codec,
                        event=event, in_vram=in_vram,
                    )
            elif self.codec != "bf16":
                q, s = _encode_boundary_blocks(src, self.codec)
                if in_vram or device.type != "cuda":
                    # The codecs allocate their own payload and scale storage.
                    stored_t, stored_s = q, s
                else:
                    (stored_t, stored_s), event = self._offload(layer_idx, q, s)
                if self._async_compress and not in_vram:
                    self.async_compress_saves += 1
                host_bytes = 0 if in_vram else (stored_t.numel() * stored_t.element_size() + stored_s.numel() * stored_s.element_size())
                self._slots[key] = _StoredBoundary(
                    tensor=stored_t, scales=stored_s, orig_shape=orig_shape,
                    orig_dtype=orig_dtype, device=device, codec=self.codec,
                    event=event, in_vram=in_vram,
                )
            else:
                if in_vram or device.type != "cuda":
                    # detach() still aliases the input, including through detached views.
                    stored_t = src.clone()
                else:
                    (stored_t,), event = self._offload(layer_idx, src)
                if self._async_compress and not in_vram:
                    self.async_compress_saves += 1
                host_bytes = 0 if in_vram else (stored_t.numel() * stored_t.element_size())
                self._slots[key] = _StoredBoundary(
                    tensor=stored_t, scales=None, orig_shape=orig_shape,
                    orig_dtype=orig_dtype, device=device, codec=self.codec,
                    event=event, in_vram=in_vram,
                )
        except BaseException:
            if not in_vram and est_bytes > 0:
                self._notify_weight_cache_budget()
            raise
        self.current_host_bytes += host_bytes
        if self.current_host_bytes > self.peak_host_bytes:
            self.peak_host_bytes = self.current_host_bytes
        if not in_vram and host_bytes != est_bytes:
            self._notify_weight_cache_budget()

    def prefetch(self, layer_idx: int, micro_idx: int) -> None:
        """Return at most one future boundary without consuming its host budget early."""
        key = (layer_idx, micro_idx)
        entry = self._slots.get(key)
        if self._pending_return is not None or entry is None or entry.in_vram or entry.device.type != "cuda":
            return
        if not torch.cuda.is_available():
            return
        if self._return_stream is None:
            self._return_stream = torch.cuda.Stream(device=entry.device)
        with torch.cuda.stream(self._return_stream):
            output = self._restore(entry, prefetch=True)
            ready = torch.cuda.Event()
            ready.record(self._return_stream)
        self._pending_return = key, output, ready

    def _discard_pending_return(self) -> None:
        if self._pending_return is not None:
            self._pending_return[2].synchronize()
            self._pending_return = None

    def pop(self, layer_idx: int, micro_idx: int) -> torch.Tensor:
        key = (int(layer_idx), int(micro_idx))
        if self._pending_return is not None and self._pending_return[0] != key:
            self._discard_pending_return()
        if self.spill and key in self.spill.records:
            result = self.spill.restore(key)
            del self.spill.records[key]
            return result
        entry = self._slots[key]
        result = self._take_return(key, entry)
        self._slots.pop(key)
        if not entry.in_vram:
            hb = entry.tensor.numel() * entry.tensor.element_size()
            if entry.scales is not None:
                hb += entry.scales.numel() * entry.scales.element_size()
            current_stream = (
                torch.cuda.current_stream(entry.device)
                if entry.device.type == "cuda" and torch.cuda.is_available()
                else None
            )
            if isinstance(current_stream, torch.cuda.Stream):
                done = torch.cuda.Event()
                done.record(current_stream)
                refs = (entry.tensor,) if entry.scales is None else (entry.tensor, entry.scales)
                self._in_flight_releases.append((done, refs, hb))
                self._drain_in_flight_releases(wait=False)
            else:
                self.current_host_bytes = max(0, self.current_host_bytes - hb)
                self._notify_weight_cache_budget()
        return result

    def _take_return(self, key: tuple[int, int], entry: _StoredBoundary) -> torch.Tensor:
        if self._pending_return is not None and self._pending_return[0] == key:
            _, output, ready = self._pending_return
            current = torch.cuda.current_stream(entry.device)
            current.wait_event(ready)
            output.record_stream(current)
            self._pending_return = None
            self.prefetch_hits += 1
            return output
        return self._restore(entry)

    @staticmethod
    def _restore(entry: _StoredBoundary, *, prefetch: bool = False) -> torch.Tensor:
        if entry.event is not None:
            if entry.device.type == "cuda":
                torch.cuda.current_stream(entry.device).wait_event(entry.event)
            else:
                entry.event.synchronize()
        elif not entry.in_vram and entry.device.type == "cuda" and not entry.tensor.is_pinned():
            # Only synchronous offloads produce pageable entries. Keep the
            # original slot pageable across repeated anchor reloads.
            def stage(host):
                if prefetch:
                    return host.pin_memory()
                return host.to(device=entry.device, non_blocking=False)

            entry = copy(entry)
            entry.tensor = stage(entry.tensor)
            if entry.codec == "bf16" and not prefetch:
                return entry.tensor
            if entry.scales is not None:
                entry.scales = stage(entry.scales)
        if entry.codec == "int8_block256":
            assert entry.scales is not None
            return _dequantize_int8_block(
                entry.tensor, entry.scales, entry.orig_shape, entry.orig_dtype, entry.device
            )
        if entry.codec != "bf16":
            return _decode_boundary_blocks(entry)
        if not entry.in_vram and entry.device.type == "cuda":
            return entry.tensor.to(device=entry.device, non_blocking=True)
        return entry.tensor

    def clear(self) -> None:
        if self.spill:
            self.spill.file.close()
            self.spill = None
        self._discard_pending_return()
        for idx, ring_slot in enumerate(self._save_ring):
            if ring_slot is not None:
                if ring_slot[0] is not None:
                    ring_slot[0].synchronize()
                self._save_ring[idx] = None
        self._drain_in_flight_releases(wait=True)
        for entry in self._slots.values():
            if entry.event is not None:
                entry.event.synchronize()
        self._slots.clear()
        self._last_save = None
        self.current_host_bytes = 0
        self.dma_double_buffer_bytes = 0
        self._replay_by_layer.clear()
        self.replay_host_bytes = 0
        self._input_allocations.clear()
        self.input_host_bytes = 0
        self._notify_weight_cache_budget()


@dataclass(frozen=True)
class JointHostRamPlan:
    """Cost-aware allocation splitting host RAM between boundary activations and weight cache."""

    boundary_codec: str
    retained_host_layers: int
    recompute_layers: int
    boundary_host_bytes: int
    weight_cache_bytes: int
    incremental_ssd_read_bytes: int
    estimated_step_overhead_ms: float


def plan_joint_host_ram_budget(
    *,
    total_host_ram_budget_bytes: int,
    num_layers: int,
    window: int,
    boundary_bytes_bf16: int,
    weight_working_set_bytes: int,
    vram_tail_layers: int = 0,
    boundary_bytes_int8: int | None = None,
    ssd_bandwidth_gbps: float = 20.0,
    recompute_ms_per_layer: float = 12.0,
    compress_ms_per_boundary: float = 0.25,
    allow_int8_codec: bool = False,
    allowed_codecs: Sequence[str] | None = None,
    min_weight_cache_bytes: int = 0,
    reserved_overhead_bytes: int = 0,
    require_first_anchor: bool = False,
    include_dma_double_buffer: bool = False,
) -> JointHostRamPlan:
    """Choose the minimum-cost host RAM split between boundary activations and weight caching.

    Evaluates retain, compress, and boundary-recompute trade-offs while strictly enforcing
    ``reserved_overhead_bytes + boundary_host_bytes + weight_cache_bytes <= total``.
    When ``require_first_anchor=True`` and ``host_layers >= 1``, fails closed unless at least
    one boundary anchor (plus active DMA buffers when enabled) fits in the available budget.
    """
    total_budget = int(total_host_ram_budget_bytes)
    reserved = max(0, int(reserved_overhead_bytes))
    layers_count = int(num_layers)
    win = int(window)
    bf16_bytes = int(boundary_bytes_bf16)
    working_set = max(0, int(weight_working_set_bytes))
    min_cache = max(0, int(min_weight_cache_bytes))
    bw = float(ssd_bandwidth_gbps)
    if total_budget <= 0:
        raise ValueError("total_host_ram_budget_bytes must be > 0.")
    if layers_count < 1 or win < 1:
        raise ValueError("num_layers and window must be >= 1.")
    if bf16_bytes < 0 or bw <= 0.0:
        raise ValueError("boundary_bytes_bf16 must be >= 0 and ssd_bandwidth_gbps must be > 0.")
    if reserved > total_budget:
        raise ValueError("reserved_overhead_bytes exceeds total_host_ram_budget_bytes.")
    effective_budget = total_budget - reserved
    if min_cache > effective_budget:
        raise ValueError("min_weight_cache_bytes exceeds available host RAM budget.")

    host_layers = max(0, layers_count - max(0, min(int(vram_tail_layers), layers_count)))
    numel = (bf16_bytes + 1) // 2 if bf16_bytes > 0 else 0
    if allowed_codecs is not None:
        codec_names = tuple(str(c).strip().lower() for c in allowed_codecs)
        if not codec_names:
            raise ValueError("allowed_codecs must not be empty.")
        for cname in codec_names:
            if cname not in ALLOWED_LAYERWISE_BOUNDARY_CODECS:
                raise ValueError(f"Unsupported layerwise boundary codec {cname!r}.")
    else:
        codec_names = ("bf16", "int8_block256") if allow_int8_codec else ("bf16",)

    codecs: list[tuple[str, int, float]] = []
    for cname in codec_names:
        if cname == "bf16":
            c_bytes = bf16_bytes
            c_ms = 0.0
        elif cname == "int8_block256" and boundary_bytes_int8 is not None:
            c_bytes = int(boundary_bytes_int8)
            if c_bytes < 0 or (bf16_bytes > 0 and c_bytes == 0):
                raise ValueError("boundary_bytes_int8 must be positive for non-empty boundaries.")
            c_ms = max(0.0, float(compress_ms_per_boundary))
        else:
            c_bytes = 0 if bf16_bytes == 0 else estimate_boundary_codec_bytes(numel, cname, element_size=2)
            c_ms = max(0.0, float(compress_ms_per_boundary))
        codecs.append((cname, c_bytes, c_ms))

    min_retained = 1 if (require_first_anchor and host_layers >= 1) else 0
    best: JointHostRamPlan | None = None
    bytes_per_ms = bw * 1e6  # GB/s * 1e9 / 1e3 = bytes per millisecond
    for codec_name, per_boundary_bytes, per_boundary_compress_ms in codecs:
        for retained in range(host_layers, min_retained - 1, -1):
            recompute_layers = host_layers - retained
            dma_bytes = (2 * per_boundary_bytes) if (include_dma_double_buffer and retained > 0) else 0
            boundary_total = retained * win * per_boundary_bytes + dma_bytes
            if boundary_total + min_cache > effective_budget:
                continue
            available_for_weights = effective_budget - boundary_total
            weight_cache_bytes = min(working_set, available_for_weights)
            # If working set is smaller than minimum reserve, still respect available cap.
            weight_cache_bytes = max(min_cache, weight_cache_bytes) if working_set >= min_cache else available_for_weights
            weight_cache_bytes = min(weight_cache_bytes, available_for_weights)
            incremental_ssd = max(0, working_set - weight_cache_bytes)
            # Recomputing a dropped layer also re-reads weights not resident in host RAM.
            recompute_miss_ratio = (
                float(incremental_ssd) / float(working_set) if working_set > 0 else 0.0
            )
            recompute_ssd_bytes = int(
                recompute_layers * (working_set / max(1, layers_count)) * recompute_miss_ratio
            )
            total_ssd_bytes = incremental_ssd + recompute_ssd_bytes
            ssd_ms = float(total_ssd_bytes) / bytes_per_ms
            recompute_ms = float(recompute_layers * win) * max(0.0, float(recompute_ms_per_layer))
            compress_ms = float(retained * win) * per_boundary_compress_ms
            overhead_ms = ssd_ms + recompute_ms + compress_ms
            candidate = JointHostRamPlan(
                boundary_codec=codec_name,
                retained_host_layers=retained,
                recompute_layers=recompute_layers,
                boundary_host_bytes=boundary_total,
                weight_cache_bytes=weight_cache_bytes,
                incremental_ssd_read_bytes=total_ssd_bytes,
                estimated_step_overhead_ms=overhead_ms,
            )
            if best is None or (
                candidate.estimated_step_overhead_ms,
                candidate.recompute_layers,
                0 if candidate.boundary_codec == "bf16" else 1,
            ) < (
                best.estimated_step_overhead_ms,
                best.recompute_layers,
                0 if best.boundary_codec == "bf16" else 1,
            ):
                best = candidate
    if best is None:
        raise ValueError(
            "Unified host RAM budget cannot fit the mandatory first layer boundary anchor "
            f"(available={effective_budget} B, min_weight_cache={min_cache} B, window={win})."
        )
    return best


def _capture_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.get_rng_state().clone()
    cuda_state = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state(device).clone()
    return cpu_state, cuda_state


def _restore_rng_state(state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device) -> None:
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)
    if cuda_state is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_state, device)


def _rng_states_equal(
    a: tuple[torch.Tensor, torch.Tensor | None],
    b: tuple[torch.Tensor, torch.Tensor | None],
) -> bool:
    if not torch.equal(a[0], b[0]):
        return False
    if (a[1] is None) != (b[1] is None):
        return False
    if a[1] is not None and b[1] is not None and not torch.equal(a[1], b[1]):
        return False
    return True


@dataclass
class LayerwiseExecutionMetrics:
    windows: int = 0
    layer_residency_entries: int = 0
    peak_boundary_host_bytes: int = 0
    peak_replay_host_bytes: int = 0
    peak_route_capture_bytes: int = 0
    peak_input_host_bytes: int = 0
    prologue_replays: int = 0
    scoped_weight_borrows: int = 0
    scoped_weight_generation_checks: int = 0
    scoped_weight_peak_leases: int = 0
    backward_oracle_active_expert_reads: int = 0
    backward_oracle_tail_layers: int = 0
    packed_storage_bytes_forward: int = 0
    packed_storage_bytes_reconstruct: int = 0
    packed_storage_bytes_replay: int = 0
    packed_storage_bytes_backward: int = 0
    packed_h2d_bytes_forward: int = 0
    packed_h2d_bytes_reconstruct: int = 0
    packed_h2d_bytes_replay: int = 0
    packed_h2d_bytes_backward: int = 0


def _zero_param_grads(params: Sequence[Any]) -> None:
    for param in params:
        if hasattr(param, "grad"):
            param.grad = None


def _map_condition(value: Any, visit: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        return visit(value)
    if isinstance(value, tuple):
        items = tuple(_map_condition(item, visit) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    if isinstance(value, list):
        return [_map_condition(item, visit) for item in value]
    if isinstance(value, dict):
        return {key: _map_condition(item, visit) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        result = copy(value)
        for field in fields(value):
            item = _map_condition(getattr(value, field.name), visit)
            object.__setattr__(result, field.name, item)
        return result
    return value


def _condition_tensors(adapter: LayerwiseMicrobatchAdapter, condition: Any) -> list[torch.Tensor]:
    select = getattr(adapter, "grad_cond_tensors", None)
    if callable(select):
        unique: dict[int, torch.Tensor] = {}
        for tensor in select(condition):
            unique.setdefault(id(tensor), tensor)
        return list(unique.values())
    tensors: dict[int, torch.Tensor] = {}

    def collect(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point():
            tensors[id(tensor)] = tensor
        return tensor

    _map_condition(condition, collect)
    return list(tensors.values())


def _prepare_condition(adapter: LayerwiseMicrobatchAdapter, condition: Any) -> tuple[Any, list[torch.Tensor]]:
    selected = _condition_tensors(adapter, condition)
    leaves = {id(tensor): tensor.detach().clone().requires_grad_(True) for tensor in selected}
    return _map_condition(condition, lambda tensor: leaves.get(id(tensor), tensor)), [
        leaves[id(tensor)] for tensor in selected
    ]


def execute_layerwise_microbatches(
    *,
    adapter: LayerwiseMicrobatchAdapter,
    grad_accum: int,
    build_batch: Callable[[int], dict[str, Any]],
    params: Sequence[Any],
    config: LayerwiseMicrobatchConfig,
    previous_replay_bytes: tuple[int, ...] = (),
    churn_tracker: EvictionChurnTracker | None = None,
    previous_traffic_penalties: Sequence[float] = (),
    on_forward_started: Callable[[int, int], None] | None = None,
    on_forward_completed: Callable[[Any], None] | None = None,
    on_backward_started: Callable[[Any], None] | None = None,
    on_backward_completed: Callable[[Any], None] | None = None,
    on_microstep_completed: Callable[[int], None] | None = None,
    finish_backward_offloads: Callable[[], None] | None = None,
    retain_graph: bool = False,
    on_diagnostics_check: Callable[[Any], dict[str, Any] | None] | None = None,
    to_scalar: Callable[[Any], Any] | None = None,
    to_list_fn: Callable[[Any], Any] | None = None,
    to_json_fn: Callable[[Any], Any] | None = None,
) -> tuple[dict[str, Any], bool, LayerwiseExecutionMetrics]:
    """Execute Phases P, F, E, B, and P' across windows of size M within G microbatches."""
    scalar_fn = to_scalar or (lambda v: float(v.item()) if torch.is_tensor(v) else float(v))
    json_fn = to_json_fn or (lambda v: v)

    def list_fn(value: Any) -> Any:
        if value is None:
            return None
        if to_list_fn is not None:
            return to_list_fn(value)
        return value.detach().cpu().tolist() if torch.is_tensor(value) else value

    metrics = LayerwiseExecutionMetrics()
    boundary_hits = 0
    reconstructed_calls = 0
    last_metrics: dict[str, Any] = {}
    all_step_losses: list[float] = []
    all_step_raw_losses: list[float] = []
    all_step_timesteps: list[float] = []
    all_step_loss_weights: list[float] = []
    all_step_microbatch_sizes: list[int] = []
    succeeded = False
    store: LayerwiseBoundaryStore | None = None
    spill_written = spill_reserved = 0
    weight_budget = None

    try:
        if retain_graph:
            raise ValueError("Layer-wise accumulation does not support retain_graph=True.")
        g = int(grad_accum)
        m_max = config.resolve_window(g)
        joint_bytes = int(config.joint_host_budget_gib * (1024 ** 3))
        if joint_bytes:
            reservation = getattr(adapter, "reserved_host_io_bytes", None)
            io_bytes = reservation() if callable(reservation) else 0
            if type(io_bytes) is not int or not 0 <= io_bytes < joint_bytes:
                raise ValueError("Layer-wise host I/O reservation leaves no joint RAM budget.")
            warm_reservation = getattr(adapter, "reserved_host_warm_bytes", None)
            warm_bytes = warm_reservation() if callable(warm_reservation) else 0
            if type(warm_bytes) is not int or warm_bytes < 0:
                raise ValueError("Host warm-up buffers leave no joint RAM budget.")
            dataset = getattr(adapter, "layerwise_dataset_storage", None)
            dataset_bytes = dataset.size if dataset is not None else 0
            if dataset_bytes < 0:
                raise ValueError("Resident dataset leaves no joint host RAM budget.")
            pending = getattr(adapter, "pending_snapshot_bytes", None)
            snapshot_bytes = pending() if callable(pending) else 0
            if type(snapshot_bytes) is not int or snapshot_bytes < 0:
                raise ValueError("Pending checkpoint leaves no joint host RAM budget.")
            staging_reservation = getattr(adapter, "reserved_host_staging_bytes", None)
            staging_bytes = staging_reservation() if (config.unified_boundary_budget and callable(staging_reservation)) else 0
            if type(staging_bytes) is not int or staging_bytes < 0:
                raise ValueError("Host staging reservation leaves no joint RAM budget.")
            if config.unified_boundary_budget:
                unified = resolve_unified_host_budget(
                    total_host_budget_bytes=joint_bytes,
                    staging_budget_bytes=staging_bytes,
                    io_reserved_bytes=io_bytes,
                    warm_reserved_bytes=warm_bytes,
                    dataset_resident_bytes=dataset_bytes,
                    pending_snapshot_bytes=snapshot_bytes,
                )
                if unified.available_bytes <= 0:
                    raise ValueError("Unified host RAM reservations leave no joint RAM budget.")
                joint_bytes = unified.available_bytes
            else:
                joint_bytes -= io_bytes
                if not 0 <= warm_bytes < joint_bytes:
                    raise ValueError("Host warm-up buffers leave no joint RAM budget.")
                joint_bytes -= warm_bytes
                if not 0 <= dataset_bytes < joint_bytes:
                    raise ValueError("Resident dataset leaves no joint host RAM budget.")
                joint_bytes -= dataset_bytes
                if not 0 <= snapshot_bytes < joint_bytes:
                    raise ValueError("Pending checkpoint leaves no joint host RAM budget.")
                joint_bytes -= snapshot_bytes
            resolve = getattr(adapter, "weight_cache_budget_setter", None)
            if not callable(resolve):
                raise ValueError("Layer-wise joint host budgeting requires a resizable packed weight cache.")
            setter = resolve()
            setter(joint_bytes)
            weight_budget = setter
        num_layers = int(adapter.num_layers())
        if num_layers < 1:
            raise ValueError("LayerwiseMicrobatchAdapter must expose at least one transformer layer.")
        if config.rng_mode not in ALLOWED_LAYERWISE_RNG_MODES:
            raise ValueError(f"Unsupported layerwise RNG mode {config.rng_mode!r}.")
        trainable_prologue = adapter.has_trainable_prologue()
        first_layer = 0
        if config.skip_frozen_prefix and not trainable_prologue:
            resolve_prefix = getattr(adapter, "first_backward_layer", None)
            if callable(resolve_prefix):
                first_layer = resolve_prefix(params)
                if type(first_layer) is not int or not 0 <= first_layer < num_layers:
                    raise ValueError("Invalid first backward layer.")
        params_device = next((p.device for p in params if isinstance(p, torch.Tensor)), torch.device("cpu"))
        prologue_device = torch.device(getattr(adapter, "prologue_device", params_device))
        window_start = 0
        reordered_layers = 0
        planned = None
        read_cost = config.replay_read_ms_per_mib
        checkpoint_history = []
        device_history = []
        tiered = config.checkpoint_transfer_ms
        last_plan_key = None
        device_plan = frozenset()
        hosts = []
        moe_hits = moe_mismatches = moe_peak = 0
        if read_cost and previous_replay_bytes and (
            len(previous_replay_bytes) != num_layers or any(type(n) is not int or n < 0 for n in previous_replay_bytes)
        ):
            raise ValueError("Expected a non-negative packed byte count for every previous layer.")
        if config.replay_costs_ms:
            if len(config.replay_costs_ms) != num_layers or config.checkpoint_interval <= 1:
                raise ValueError("Expected one replay cost per layer and a checkpoint interval above one.")
        async_compress_saves = 0
        traffic_penalties: tuple[float, ...] = ()
        while window_start < g:
            window_end = min(g, window_start + m_max)
            window_size = window_end - window_start
            metrics.windows += 1
            store = LayerwiseBoundaryStore(
                num_layers=num_layers,
                window=window_size,
                codec=config.boundary_codec,
                vram_tail_layers=config.vram_tail_layers,
                budget_gib=config.boundary_budget_gib,
                joint_host_ram_budget_bytes=joint_bytes,
                pinned_boundary_layers=config.pinned_boundary_layers,
                overlap_save=config.boundary_prefetch,
                async_compress=config.boundary_async_compress,
                unified_boundary_budget=config.unified_boundary_budget,
                checkpoint_interval=config.checkpoint_interval,
                on_weight_cache_budget_change=weight_budget,
                spill_config=config,
            )
            if joint_bytes and dataset is not None:
                store.dataset_addresses = dataset.addresses

            # Phase P: prepare window batches, prologue, and host boundary budget check.
            batches: list[dict[str, Any]] = []
            hidden_states: list[torch.Tensor] = []
            cond_states: list[Any] = []
            prologue_rng: list[tuple[torch.Tensor, torch.Tensor | None]] = []
            for local_m in range(window_size):
                global_m = window_start + local_m
                batch = build_batch(global_m)
                if str(batch.get("source_type", "")).strip().lower() == "regularization":
                    raise ValueError(
                        "training.grad_accum_schedule='layerwise' does not support prior-preservation regularization batches."
                    )
                if callable(on_forward_started):
                    on_forward_started(global_m + 1, g)
                if trainable_prologue:
                    prologue_rng.append(_capture_rng_state(prologue_device))
                    if joint_bytes:
                        store.retain_replay(-1, prologue_rng[-1])
                with torch.no_grad():
                    h0, cond = adapter.prologue(batch, requires_grad=False)
                if joint_bytes:
                    store.retain_batch(batch)
                    metrics.peak_input_host_bytes = max(metrics.peak_input_host_bytes, store.input_host_bytes)
                batches.append(batch)
                hidden_states.append(h0.detach())
                cond_states.append(cond)
                if config.auto_window and local_m == 0:
                    slots = store.host_layers(first_layer)
                    if tiered:
                        slots = int(first_layer < num_layers and not store.vram_tail_layers)
                    per_boundary = store.estimate_host_bytes_per_boundary(h0)
                    dma_reserve = (
                        2 * per_boundary
                        if (config.unified_boundary_budget and config.boundary_async_compress and slots > 0)
                        else 0
                    )
                    cost = slots * per_boundary
                    if cost:
                        avail_boundary = max(0, store.effective_budget_bytes - dma_reserve)
                        window_size = min(window_size, max(1, avail_boundary // cost))
                    if joint_bytes:
                        per_batch = cost + store.input_host_bytes + store.replay_host_bytes
                        if per_batch:
                            avail_joint = max(0, joint_bytes - dma_reserve)
                            window_size = min(window_size, max(1, avail_joint // per_batch))
                    store.window = window_size
                if local_m + 1 == window_size:
                    break
            sample = max(hidden_states, key=store.estimate_host_bytes_per_boundary)
            use_traffic_planner = bool(config.traffic_aware_checkpointing and config.checkpoint_interval > 1)
            active_churn_tracker = churn_tracker
            if use_traffic_planner and active_churn_tracker is None:
                active_churn_tracker = getattr(adapter, "churn_tracker", None)
                if active_churn_tracker is None:
                    active_churn_tracker = EvictionChurnTracker()
                    churn_tracker = active_churn_tracker
            if config.replay_costs_ms or use_traffic_planner:
                costs = tuple(config.replay_costs_ms) if config.replay_costs_ms else (1.0,) * num_layers
                if read_cost and previous_replay_bytes:
                    costs = tuple(
                        base + size / (1 << 20) * read_cost
                        for base, size in zip(costs, previous_replay_bytes, strict=True)
                    )
                if use_traffic_planner:
                    if active_churn_tracker is not None:
                        traffic_penalties = active_churn_tracker.layer_traffic_penalties(
                            num_layers,
                            previous_penalties=previous_traffic_penalties or traffic_penalties,
                        )
                    elif previous_traffic_penalties and len(previous_traffic_penalties) == num_layers:
                        traffic_penalties = tuple(max(0.0, float(v)) for v in previous_traffic_penalties)
                    else:
                        traffic_penalties = (0.0,) * num_layers
                    costs = tuple(
                        base + pen for base, pen in zip(costs, traffic_penalties, strict=True)
                    )
                slots = store.host_layers(first_layer)
                if tiered:
                    slot_bytes = window_size * store.estimate_host_bytes_per_boundary(sample)
                    if slot_bytes:
                        slots = min(slots, max(0, store.effective_budget_bytes // slot_bytes))
                if last_plan_key != (costs, slots):
                    max_seg = COMPRESSED_ANCHOR_MAX_SEGMENT_LENGTH if config.boundary_codec != "bf16" else None
                    if tiered:
                        offsets, resident = plan_tiered_checkpoints(
                            costs[first_layer:],
                            slots,
                            min(store.vram_tail_layers, num_layers - first_layer),
                            *tiered,
                            max_segment_length=max_seg,
                        )
                        device_plan = frozenset(first_layer + i for i in resident)
                    else:
                        offsets = plan_replay_anchors(
                            costs[first_layer:store.tail_start],
                            slots,
                            max_segment_length=max_seg,
                        )
                    planned = tuple(first_layer + i for i in offsets)
                    last_plan_key = costs, slots
                store.planned_anchors = planned
                if tiered:
                    store.device_anchors = device_plan
                    device_history.append(sorted(device_plan))
                    hosts = sorted(set(planned) - device_plan)
                    if config.pinned_boundary_layers >= 0:
                        pin = min(len(hosts), config.pinned_boundary_layers)
                        store.pinned_start = hosts[-pin] if pin else num_layers
                if read_cost or tiered or use_traffic_planner:
                    checkpoint_history.append(hosts if tiered else sorted(set(planned)))
            store.check_budget(sample, first_layer=first_layer)
            del sample
            has_next_window = window_start + window_size < g
            begin_window_forward = getattr(adapter, "begin_window_forward", None)
            if callable(begin_window_forward):
                begin_window_forward(has_next_window)

            # Phase F: no_grad layer-by-layer forward, 1 residency per layer for all M microbatches.
            routing_table: list[list[RoutingRecord | None]] = [
                [None] * window_size for _ in range(num_layers)
            ]
            rng_table: list[list[tuple[torch.Tensor, torch.Tensor | None] | None]] = [
                [None] * window_size for _ in range(num_layers)
            ]

            storage = config.replay_read_basis == "storage"
            phase_storage = PackedStorageCounter()
            moe_cache = None
            if config.moe_reconstruction_mib:
                anchors = [store.anchor(i, first_layer) if i >= first_layer else i for i in range(num_layers)]
                moe_cache = MoEReconstructionCache(config.moe_reconstruction_mib << 20, anchors)
            forward_reads = (
                [PackedStorageCounter(parent=phase_storage) for _ in range(num_layers)]
                if storage
                else None
            )
            rebuild_reads = (
                [PackedStorageCounter(parent=phase_storage) for _ in range(num_layers)]
                if storage
                else None
            )
            demand_bytes = [0] * num_layers if read_cost and not storage else None
            traffic_fwd_bytes = [0] * num_layers if use_traffic_planner else None
            layer_traffic_fn = getattr(adapter, "layer_traffic_bytes", None)
            with torch.no_grad(), phase_storage.measure():
                for layer_idx in range(num_layers):
                    metrics.layer_residency_entries += 1
                    count_rows = nullcontext()
                    if first_layer <= layer_idx < (num_layers if tiered else store.tail_start):
                        if storage:
                            count_rows = forward_reads[layer_idx].measure()
                        elif demand_bytes is not None:
                            count_rows = capture_unique_packed_bytes(demand_bytes, layer_idx)
                    traffic_scope = (
                        capture_unique_packed_bytes(traffic_fwd_bytes, layer_idx)
                        if traffic_fwd_bytes is not None
                        else nullcontext()
                    )
                    schedule = getattr(adapter, "forward_segment_window", None)
                    window_scope = (
                        schedule(layer_idx) if schedule is not None and window_size > 1
                        and config.rng_mode == "strict_rng_free" and moe_cache is None else nullcontext()
                    )
                    with adapter.enter_layer_residency(layer_idx, None), count_rows, traffic_scope, window_scope as segments:
                        for local_m in range(window_size):
                            h_in = hidden_states[local_m]
                            device = h_in.device
                            version_before = getattr(h_in, "_version", None)
                            rng_before = _capture_rng_state(device)
                            if layer_idx >= first_layer and config.rng_mode == "per_microbatch_fork":
                                if joint_bytes:
                                    store.retain_replay(layer_idx, rng_before)
                                rng_table[layer_idx][local_m] = rng_before
                            if layer_idx >= first_layer and store.anchor(layer_idx, first_layer) == layer_idx:
                                store.save(layer_idx, local_m, h_in)
                            cache_scope = (moe_cache.bind(layer_idx, local_m, forward_reads[layer_idx])
                                           if moe_cache is not None else nullcontext())
                            route_scope = store.route_capture_scope() if joint_bytes else nullcontext()
                            with packed_phase("forward", layer_idx, window_start + local_m), cache_scope, route_scope:
                                h_out, routing_rec = adapter.forward_layer(
                                    layer_idx,
                                    h_in,
                                    cond_states[local_m],
                                    record_routing=True,
                                    replay_routing=None,
                                )
                                if joint_bytes and routing_rec is not None:
                                    if layer_idx >= first_layer:
                                        store.retain_replay(layer_idx, routing_rec.expert_indices)
                                    else:
                                        routing_rec = None
                            version_after = getattr(h_in, "_version", None)
                            if version_before is not None and version_after != version_before:
                                raise RuntimeError(
                                    f"Layer {layer_idx} mutated its input activation in-place during "
                                    "layer-wise Phase F; in-place input mutation breaks boundary recompute."
                                )
                            if config.rng_mode == "strict_rng_free":
                                rng_after = _capture_rng_state(device)
                                if not _rng_states_equal(rng_before, rng_after):
                                    raise RuntimeError(
                                        f"Layer {layer_idx} advanced RNG state under "
                                        "training.layerwise_rng_mode='strict_rng_free'. Use "
                                        "training.layerwise_rng_mode='per_microbatch_fork' for stochastic layers."
                                    )
                            if layer_idx >= first_layer:
                                routing_table[layer_idx][local_m] = routing_rec
                            hidden_states[local_m] = h_out.detach() if segments is None else h_out
                        if segments is not None:
                            with packed_phase("forward", layer_idx, window_start):
                                hidden_states = segments.finish(hidden_states)
                            if not _rng_states_equal(rng_before, _capture_rng_state(device)):
                                raise RuntimeError(f"Layer {layer_idx} advanced RNG state during segment execution.")
                    if active_churn_tracker is not None and traffic_fwd_bytes is not None:
                        measured_bytes = int(traffic_fwd_bytes[layer_idx])
                        if measured_bytes == 0 and callable(layer_traffic_fn):
                            measured_bytes = max(0, int(layer_traffic_fn(layer_idx)))
                        traffic_fwd_bytes[layer_idx] = measured_bytes
                        if measured_bytes > 0:
                            traffic_key = (layer_idx, window_start, "layer")
                            active_churn_tracker.record_admission(traffic_key, measured_bytes, layer_idx=layer_idx)
                            in_vram_tail = (
                                layer_idx >= store.tail_start
                                if store.device_anchors is None
                                else layer_idx in store.device_anchors
                            )
                            if not in_vram_tail:
                                active_churn_tracker.record_eviction(traffic_key, measured_bytes, layer_idx=layer_idx)

            if demand_bytes is not None:
                previous_replay_bytes = tuple(demand_bytes)
            if joint_bytes:
                routing_rec = rng_before = None
                metrics.peak_replay_host_bytes = max(metrics.peak_replay_host_bytes, store.peak_replay_host_bytes)
                metrics.peak_route_capture_bytes = max(metrics.peak_route_capture_bytes, store.peak_route_capture_bytes)
            metrics.peak_boundary_host_bytes = max(
                metrics.peak_boundary_host_bytes, store.peak_host_bytes
            )

            finish_window_forward = getattr(adapter, "finish_window_forward", None)
            if callable(finish_window_forward):
                finish_window_forward(has_next_window)
            natural = tuple(range(window_size))
            orders = ([_route_replay_order(records) for records in routing_table]
                      if config.route_local_replay else [natural] * num_layers)
            reordered_layers += sum(order != natural for order in orders)
            backward_oracle = build_backward_oracle_plan(
                [[records[i] for i in order] for records, order in zip(routing_table, orders, strict=True)]
                if config.route_local_replay else routing_table,
                num_layers=num_layers,
                vram_tail_layers=config.vram_tail_layers,
                track_first_use=getattr(adapter, "track_backward_first_use", False),
            )
            metrics.backward_oracle_active_expert_reads += sum(
                len(layer_oracle.active_experts) for layer_oracle in backward_oracle.layers
            )
            metrics.backward_oracle_tail_layers = max(
                metrics.backward_oracle_tail_layers, len(backward_oracle.tail_layers)
            )
            set_tail_hook = getattr(adapter, "set_lifo_tail_layers", None)
            if callable(set_tail_hook) and backward_oracle.tail_layers:
                set_tail_hook(tuple(sorted(backward_oracle.tail_layers)))
            set_oracle_hook = getattr(adapter, "set_backward_oracle_plan", None)
            if callable(set_oracle_hook):
                set_oracle_hook(backward_oracle)

            cond_leaves: list[list[torch.Tensor]] = []
            if trainable_prologue:
                for local_m, cond in enumerate(cond_states):
                    cond_states[local_m], leaves = _prepare_condition(adapter, cond)
                    cond_leaves.append(leaves)

            # Phase E: epilogue + loss (scaled by 1/G) and immediate epilogue backward.
            grad_hidden: list[torch.Tensor | None] = []
            loss_values: list[float] = []
            for local_m in range(window_size):
                h_last = hidden_states[local_m].detach().requires_grad_(True)
                with torch.enable_grad():
                    loss_res = adapter.epilogue_and_loss(
                        h_last, cond_states[local_m], batches[local_m], grad_accum=g
                    )
                diagnostics = getattr(loss_res, "diagnostics", None)
                diagnostic_additions = on_diagnostics_check(diagnostics) if on_diagnostics_check else None
                loss = loss_res.loss
                loss_pre_accum = scalar_fn(loss_res.loss_pre_accum)
                if callable(on_forward_completed):
                    on_forward_completed(loss_pre_accum)
                if not torch.is_tensor(loss):
                    loss = torch.tensor(float(loss), dtype=torch.float32)
                if not torch.isfinite(loss).all():
                    last_metrics = {
                        "loss": scalar_fn(loss),
                        "loss_pre_accum": loss_pre_accum,
                        "non_finite_loss": True,
                    }
                    return last_metrics, True, metrics
                loss_value = scalar_fn(loss)
                loss_values.append(loss_value)
                if callable(on_backward_started):
                    on_backward_started(loss_value)
                loss.backward()
                grad_hidden.append(None if h_last.grad is None else h_last.grad.detach())
                loss_weights_list = list_fn(getattr(loss_res, "loss_weights", None))
                timesteps_list = list_fn(getattr(loss_res, "timesteps", None))
                last_metrics = {
                    "loss": loss_value,
                    "loss_pre_accum": loss_pre_accum,
                    "per_sample_loss": list_fn(getattr(loss_res, "per_sample_loss", None)),
                    "loss_weights": loss_weights_list,
                    "weighted_loss": list_fn(getattr(loss_res, "weighted_loss", None)),
                    "timesteps": timesteps_list,
                    "auxiliary_losses": json_fn(getattr(loss_res, "auxiliary_losses", None) or {}),
                    "diagnostics": json_fn({**(diagnostics or {}), **(diagnostic_additions or {})}),
                }
                all_step_losses.append(float(loss_value))
                all_step_raw_losses.append(float(loss_pre_accum))
                timesteps_seq = list(timesteps_list or ())
                loss_weights_seq = list(loss_weights_list or ())
                all_step_timesteps.extend(timesteps_seq)
                all_step_loss_weights.extend(loss_weights_seq)
                all_step_microbatch_sizes.append(max(1, len(timesteps_seq)))

            hidden_states.clear()

            # Phase B: recompute and backpropagate each layer in reverse order.
            if config.scoped_weight_borrow:
                from mirai.core.models.compressed_weights.packed.fixed_cuda_arena import scoped_weight_borrow_scope

            lookahead_depth = max(1, int(config.backward_oracle_lookahead))
            prefetched_layers: set[int] = set()
            prefetch_accepts_distance = False
            try:
                sig = inspect.signature(adapter.prefetch_layer)
                prefetch_accepts_distance = (
                    "lookahead_distance" in sig.parameters
                    or any(
                        p.kind is inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                )
            except (TypeError, ValueError):
                prefetch_accepts_distance = False
            with phase_storage.measure():
                for layer_idx in range(num_layers - 1, first_layer - 1, -1):
                    order = orders[layer_idx]
                    anchor = store.anchor(layer_idx, first_layer)
                    if moe_cache is not None:
                        moe_cache.release(layer_idx)
                    rebuilt = None
                    if anchor != layer_idx:
                        hold = getattr(adapter, "reconstruct_layer_residency", adapter.enter_layer_residency)
                        with torch.no_grad():
                            rebuilt = [store.reload_anchor(anchor, m) for m in range(window_size)]
                            for source in range(anchor, layer_idx):
                                metrics.layer_residency_entries += 1
                                rec_bytes = [0] * num_layers if active_churn_tracker is not None else None
                                rec_scope = (
                                    capture_unique_packed_bytes(rec_bytes, source)
                                    if rec_bytes is not None
                                    else nullcontext()
                                )
                                with hold(source), (rebuild_reads[source].measure() if storage else nullcontext()), rec_scope:
                                    for m in orders[source]:
                                        device = rebuilt[m].device
                                        saved = rng_table[source][m]
                                        caller = _capture_rng_state(device) if saved is not None else None
                                        try:
                                            if saved is not None:
                                                _restore_rng_state(saved, device)
                                            cache_scope = moe_cache.bind(source, m) if moe_cache is not None else nullcontext()
                                            with packed_phase("reconstruct", source, window_start + m), cache_scope:
                                                rebuilt[m], _ = adapter.forward_layer(
                                                    source, rebuilt[m], cond_states[m], record_routing=False,
                                                    replay_routing=routing_table[source][m],
                                                )
                                            reconstructed_calls += 1
                                        finally:
                                            if caller is not None:
                                                _restore_rng_state(caller, device)
                                if active_churn_tracker is not None and rec_bytes is not None:
                                    r_bytes = int(rec_bytes[source])
                                    if r_bytes == 0 and traffic_fwd_bytes is not None:
                                        r_bytes = int(traffic_fwd_bytes[source])
                                    if r_bytes > 0:
                                        t_key = (source, window_start, "layer")
                                        active_churn_tracker.record_admission(t_key, r_bytes, layer_idx=source)
                                        active_churn_tracker.record_eviction(t_key, r_bytes, layer_idx=source)
                            if order == natural:
                                rebuilt.reverse()
                            else:
                                rebuilt = [rebuilt[m] for m in reversed(order)]
                    active_for_layer = backward_oracle.active_experts_for(layer_idx)
                    if config.scoped_weight_borrow:
                        with packed_phase("replay", layer_idx, -1):
                            adapter.prefetch_layer(layer_idx, active_for_layer)
                    else:
                        for distance, upcoming in enumerate(
                            backward_oracle.lookahead_layers(layer_idx, lookahead_depth), start=1
                        ):
                            if upcoming.layer_idx < first_layer:
                                break
                            if upcoming.layer_idx not in prefetched_layers:
                                prefetched_layers.add(upcoming.layer_idx)
                                with packed_phase("replay", upcoming.layer_idx, -1):
                                    if prefetch_accepts_distance:
                                        adapter.prefetch_layer(
                                            upcoming.layer_idx,
                                            upcoming.active_experts,
                                            lookahead_distance=distance,
                                        )
                                    else:
                                        adapter.prefetch_layer(upcoming.layer_idx, upcoming.active_experts)
                    metrics.layer_residency_entries += 1
                    scope = scoped_weight_borrow_scope() if config.scoped_weight_borrow else nullcontext()
                    with scope as borrow_scope:
                        bwd_bytes = [0] * num_layers if active_churn_tracker is not None else None
                        bwd_traffic_scope = (
                            capture_unique_packed_bytes(bwd_bytes, layer_idx)
                            if bwd_bytes is not None
                            else nullcontext()
                        )
                        try:
                            with adapter.enter_layer_residency(layer_idx, active_for_layer), bwd_traffic_scope:
                                if has_next_window and layer_idx == first_layer:
                                    prefetch_window = getattr(adapter, "prefetch_next_window", None)
                                    if callable(prefetch_window):
                                        prefetch_window()
                                for position, local_m in enumerate(order):
                                    boundary = store.pop(layer_idx, local_m) if rebuilt is None else rebuilt.pop()
                                    if config.boundary_prefetch:
                                        if position + 1 < window_size:
                                            if rebuilt is None:
                                                store.prefetch(layer_idx, order[position + 1])
                                        elif layer_idx > first_layer:
                                            previous = layer_idx - 1
                                            if store.anchor(previous, first_layer) == previous and orders[previous]:
                                                store.prefetch(previous, orders[previous][0])
                                    grad_out = grad_hidden[local_m]
                                    if grad_out is None:
                                        continue
                                    h_in = boundary.detach().requires_grad_(True)
                                    saved_rng = rng_table[layer_idx][local_m]
                                    rng_after_restore = None
                                    if saved_rng is not None:
                                        rng_after_restore = _capture_rng_state(h_in.device)
                                        _restore_rng_state(saved_rng, h_in.device)
                                    try:
                                        with torch.enable_grad():
                                            micro = window_start + local_m
                                            with packed_phase("replay", layer_idx, micro):
                                                h_out, _ = adapter.forward_layer(
                                                    layer_idx,
                                                    h_in,
                                                    cond_states[local_m],
                                                    record_routing=False,
                                                    replay_routing=routing_table[layer_idx][local_m],
                                                )
                                            with packed_phase("backward", layer_idx, micro):
                                                torch.autograd.backward(h_out, grad_out)
                                    finally:
                                        if rng_after_restore is not None:
                                            _restore_rng_state(rng_after_restore, h_in.device)
                                    grad_hidden[local_m] = None if h_in.grad is None else h_in.grad.detach()
                        finally:
                            if active_churn_tracker is not None and bwd_bytes is not None:
                                b_bytes = int(bwd_bytes[layer_idx])
                                if b_bytes == 0 and traffic_fwd_bytes is not None:
                                    b_bytes = int(traffic_fwd_bytes[layer_idx])
                                if b_bytes > 0:
                                    active_churn_tracker.record_admission(
                                        (layer_idx, window_start, "layer"),
                                        b_bytes,
                                        layer_idx=layer_idx,
                                    )
                            if borrow_scope is not None:
                                borrow_scope.assert_no_leaks(f"layerwise.phase_b.layer_{layer_idx}")
                                metrics.scoped_weight_borrows += borrow_scope.total_borrows
                                metrics.scoped_weight_generation_checks += borrow_scope.generation_checks
                                metrics.scoped_weight_peak_leases = max(
                                    metrics.scoped_weight_peak_leases, borrow_scope.peak_active_leases
                                )

                    if joint_bytes:
                        # Reconstruction of earlier layers cannot revisit a later layer.
                        saved_rng = saved = None
                        routing_table[layer_idx].clear()
                        rng_table[layer_idx].clear()
                        store.release_replay(layer_idx)

            # Phase P': replay trainable prologue/cond graph and backpropagate grad_hidden[m].
            if trainable_prologue:
                for local_m, saved_rng in enumerate(prologue_rng):
                    caller_rng = _capture_rng_state(prologue_device)
                    try:
                        _restore_rng_state(saved_rng, prologue_device)
                        with torch.enable_grad():
                            h0_live, cond_live = adapter.prologue(batches[local_m], requires_grad=True)
                            live = _condition_tensors(adapter, cond_live)
                            if len(live) != len(cond_leaves[local_m]):
                                raise RuntimeError("Layer-wise prologue changed its conditioning tensors during replay.")
                            pairs = (
                                [(h0_live, grad_hidden[local_m])]
                                if h0_live.requires_grad and grad_hidden[local_m] is not None
                                else []
                            )
                            pairs.extend(
                                (tensor, leaf.grad)
                                for tensor, leaf in zip(live, cond_leaves[local_m])
                                if tensor.requires_grad and leaf.grad is not None
                            )
                            if pairs:
                                outputs, gradients = zip(*pairs)
                                torch.autograd.backward(outputs, gradients)
                            metrics.prologue_replays += 1
                    finally:
                        _restore_rng_state(caller_rng, prologue_device)

            if callable(finish_backward_offloads):
                finish_backward_offloads()
            drain_prefetches = getattr(adapter, "_release_packed_prefetches", None)
            if callable(drain_prefetches):
                drain_prefetches()
            for local_m, loss_val in enumerate(loss_values):
                if callable(on_backward_completed):
                    on_backward_completed(loss_val)
                if callable(on_microstep_completed):
                    on_microstep_completed(window_start + local_m)

            boundary_hits += store.prefetch_hits
            async_compress_saves += store.async_compress_saves
            if store.spill:
                spill_written += store.spill.written
                spill_reserved = store.spill.reserved
            if moe_cache is not None:
                moe_hits += moe_cache.hits
                moe_mismatches += moe_cache.mismatches
                moe_peak = max(moe_peak, moe_cache.peak)
            if storage:
                # Only reconstruction adds extra passes to a sparse plan.
                # Use forward as a proxy until a layer was actually rebuilt.
                previous_replay_bytes = tuple(
                    (rebuild if rebuild.passes and (moe_cache is None or i not in moe_cache.hit_layers)
                     else forward).mean_bytes()
                    for i, (forward, rebuild) in enumerate(zip(forward_reads, rebuild_reads, strict=True))
                )
            metrics.packed_storage_bytes_forward += phase_storage.phase_bytes("forward")
            metrics.packed_storage_bytes_reconstruct += phase_storage.phase_bytes("reconstruct")
            metrics.packed_storage_bytes_replay += phase_storage.phase_bytes("replay")
            metrics.packed_storage_bytes_backward += phase_storage.phase_bytes("backward")
            metrics.packed_h2d_bytes_forward += phase_storage.phase_h2d_bytes("forward")
            metrics.packed_h2d_bytes_reconstruct += phase_storage.phase_h2d_bytes("reconstruct")
            metrics.packed_h2d_bytes_replay += phase_storage.phase_h2d_bytes("replay")
            metrics.packed_h2d_bytes_backward += phase_storage.phase_h2d_bytes("backward")
            window_start += window_size
            if joint_bytes:
                saved_rng = None
                prologue_rng.clear()
                batch = None
                batches.clear()
            store.clear()
            store = None

        diagnostics = dict(last_metrics.get("diagnostics") or {})
        diagnostics["layerwise_microbatch_windows"] = metrics.windows
        if config.moe_reconstruction_mib:
            diagnostics["layerwise_moe_reconstruction_hits"] = moe_hits
            diagnostics["layerwise_moe_reconstruction_mismatches"] = moe_mismatches
            diagnostics["layerwise_moe_reconstruction_peak_bytes"] = moe_peak
        window_metrics = getattr(adapter, "window_prefetch_metrics", None)
        if callable(window_metrics):
            diagnostics.update(window_metrics())
        if config.checkpoint_interval > 1:
            diagnostics["layerwise_reconstruction_calls"] = reconstructed_calls
            if planned is not None:
                diagnostics["layerwise_host_checkpoints"] = hosts if tiered else sorted(set(planned))
            if tiered:
                diagnostics["layerwise_window_device_checkpoints"] = device_history
            if read_cost or tiered:
                diagnostics["layerwise_window_checkpoints"] = checkpoint_history
            if read_cost:
                diagnostics["layerwise_replay_packed_bytes"] = list(previous_replay_bytes)
                if storage:
                    diagnostics["layerwise_reconstruction_passes"] = [counter.passes for counter in rebuild_reads]
        if config.skip_frozen_prefix:
            diagnostics["layerwise_skipped_prefix_layers"] = first_layer
        if getattr(adapter, "packed_reuse_hits", 0):
            diagnostics["layerwise_packed_reuse_hits"] = adapter.packed_reuse_hits
            diagnostics["layerwise_packed_reuse_bytes"] = adapter.packed_reuse_bytes
        diagnostics["layerwise_layer_residency_entries"] = metrics.layer_residency_entries
        diagnostics["layerwise_peak_boundary_host_bytes"] = metrics.peak_boundary_host_bytes
        if spill_reserved:
            diagnostics["layerwise_spill_written_bytes"] = spill_written
            diagnostics["layerwise_spill_reserved_run_bytes"] = spill_reserved
        if joint_bytes:
            diagnostics["layerwise_peak_replay_host_bytes"] = metrics.peak_replay_host_bytes
            diagnostics["layerwise_peak_route_capture_bytes"] = metrics.peak_route_capture_bytes
            diagnostics["layerwise_reserved_host_io_bytes"] = io_bytes
            diagnostics["layerwise_reserved_host_warm_bytes"] = warm_bytes
            diagnostics["layerwise_pending_snapshot_bytes"] = snapshot_bytes
            diagnostics["layerwise_dataset_host_bytes"] = dataset_bytes
            diagnostics["layerwise_peak_input_host_bytes"] = metrics.peak_input_host_bytes
        if config.boundary_prefetch:
            diagnostics["layerwise_boundary_prefetch_hits"] = boundary_hits
        if config.boundary_async_compress:
            diagnostics["layerwise_async_compress_saves"] = async_compress_saves
        if config.traffic_aware_checkpointing and traffic_penalties:
            diagnostics["layerwise_traffic_penalties"] = list(traffic_penalties)
        if config.route_local_replay:
            diagnostics["layerwise_reordered_layer_windows"] = reordered_layers
        diagnostics["layerwise_prologue_replays"] = metrics.prologue_replays
        diagnostics["backward_oracle_active_expert_reads"] = metrics.backward_oracle_active_expert_reads
        diagnostics["backward_oracle_tail_layers"] = metrics.backward_oracle_tail_layers
        if any((
            metrics.packed_storage_bytes_forward,
            metrics.packed_storage_bytes_reconstruct,
            metrics.packed_storage_bytes_replay,
            metrics.packed_storage_bytes_backward,
            metrics.packed_h2d_bytes_forward,
            metrics.packed_h2d_bytes_reconstruct,
            metrics.packed_h2d_bytes_replay,
            metrics.packed_h2d_bytes_backward,
        )):
            diagnostics["layerwise_packed_phase_bytes"] = {
                "forward": {
                    "storage_bytes": metrics.packed_storage_bytes_forward,
                    "h2d_bytes": metrics.packed_h2d_bytes_forward,
                },
                "reconstruct": {
                    "storage_bytes": metrics.packed_storage_bytes_reconstruct,
                    "h2d_bytes": metrics.packed_h2d_bytes_reconstruct,
                },
                "replay": {
                    "storage_bytes": metrics.packed_storage_bytes_replay,
                    "h2d_bytes": metrics.packed_h2d_bytes_replay,
                },
                "backward": {
                    "storage_bytes": metrics.packed_storage_bytes_backward,
                    "h2d_bytes": metrics.packed_h2d_bytes_backward,
                },
            }
        if config.scoped_weight_borrow:
            diagnostics["scoped_weight_borrows"] = metrics.scoped_weight_borrows
            diagnostics["scoped_weight_generation_checks"] = metrics.scoped_weight_generation_checks
            diagnostics["scoped_weight_peak_leases"] = metrics.scoped_weight_peak_leases
        last_metrics["diagnostics"] = diagnostics
        if all_step_losses:
            total_weight = float(sum(all_step_microbatch_sizes))
            last_metrics["loss_values"] = list(all_step_losses)
            last_metrics["loss_step_mean"] = float(
                sum(
                    raw * size
                    for raw, size in zip(all_step_raw_losses, all_step_microbatch_sizes, strict=True)
                )
                / max(1.0, total_weight)
            )
            last_metrics["timesteps_all"] = list(all_step_timesteps)
            last_metrics["loss_weights_all"] = list(all_step_loss_weights)
            last_metrics["microbatch_sizes"] = list(all_step_microbatch_sizes)
        succeeded = True
        return last_metrics, False, metrics
    finally:
        try:
            try:
                if store is not None:
                    store.clear()
            finally:
                if weight_budget is not None:
                    weight_budget(None)
        finally:
            try:
                if not succeeded and callable(finish_backward_offloads):
                    owner = getattr(finish_backward_offloads, "__self__", None)
                    flush_only = getattr(owner, "flush_runtime_offloads", None)
                    if callable(flush_only):
                        flush_only()
                    else:
                        finish_backward_offloads()
            finally:
                try:
                    try:
                        clear_tail_hook = getattr(adapter, "set_lifo_tail_layers", None)
                        if callable(clear_tail_hook):
                            clear_tail_hook(())
                    finally:
                        adapter.release_step_leases()
                except BaseException:
                    succeeded = False
                    raise
                finally:
                    if not succeeded:
                        _zero_param_grads(params)
