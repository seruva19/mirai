"""Reference block-sparse video attention and its selector/executor contract.

Algorithms: https://arxiv.org/abs/2610.39663,
https://arxiv.org/abs/2607.03012, https://arxiv.org/abs/2608.03335.
This eager implementation is intended for bounded correctness experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import uuid
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.bsa_selector_names import SELECTORS


@dataclass(frozen=True)
class BlockSparsePolicy:
    mode: str
    density: float = 0.5
    selector: str = "none"
    west_prior_path: str = ""
    execution_planner: str = "off"
    execution_profile_path: str = ""
    hva_anchor_backend: str = "torch"
    spade_mass_target: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"ab_sparse", "hva", "spade"}:
            raise ValueError("Unknown block-sparse video attention mode.")
        if not math.isfinite(self.density) or not 0 < self.density <= 1:
            raise ValueError("Block-sparse video attention density must be in (0, 1].")
        if self.selector not in ("none", *SELECTORS):
            raise ValueError("Unknown block-sparse selector.")
        if not isinstance(self.west_prior_path, str) or bool(self.west_prior_path) != (self.selector == "west"):
            raise ValueError("WEST requires exactly one offline prior path.")
        if (not isinstance(self.execution_planner, str)
                or self.execution_planner not in {"off", "wavealign", "tessera", "flex", "triton_csr"}
                or not isinstance(self.execution_profile_path, str)
                or any(ch in self.execution_profile_path for ch in "\n\r\t")
                or self.execution_profile_path and self.execution_planner != "tessera"):
            raise ValueError("Invalid block-sparse execution planner or profile.")
        if self.execution_planner == "triton_csr" and self.selector != "none":
            raise ValueError("The Triton CSR planner requires the built-in selector.")
        if not isinstance(self.hva_anchor_backend, str) or self.hva_anchor_backend not in {"torch", "triton"}:
            raise ValueError("Unknown HVA anchor assignment backend.")
        if self.hva_anchor_backend == "triton" and (self.mode != "hva" or self.selector != "none"):
            raise ValueError("Triton HVA anchors require HVA mode without a selector.")
        if (type(self.spade_mass_target) not in {int, float} or not 0 <= self.spade_mass_target <= 1
                or self.spade_mass_target and (self.mode != "spade" or self.selector != "none")):
            raise ValueError("spade_mass_target must be in [0, 1] and requires SPADE without a selector.")


@dataclass(frozen=True)
class BlockSparseRequest:
    query: torch.Tensor
    key: torch.Tensor
    layout: BasaLayout
    density: float = 1.0
    scale: float | None = None
    step: int = 0
    branch: str = "cond"
    layer: int = 0
    clip: str = ""

    def validate(self) -> None:
        q, k = self.query, self.key
        if (q.ndim != 3 or k.ndim != 3 or q.shape[0] != self.layout.tokens
                or k.shape[0] != self.layout.tokens or q.device != k.device
                or q.dtype != k.dtype or not q.is_floating_point()
                or q.shape[-1] != k.shape[-1] or not k.shape[1]
                or not q.shape[1] or q.shape[1] % k.shape[1]):
            raise ValueError("Block-sparse attention requires compatible packed THD Q/K tensors.")
        if (not math.isfinite(self.density) or not 0 < self.density <= 1
                or self.scale is not None and not math.isfinite(self.scale)
                or type(self.step) is not int or self.step < 0
                or type(self.layer) is not int or self.layer < 0 or not self.branch):
            raise ValueError("Invalid block-sparse density, scale, step, layer, or branch.")
        covered = []
        for sample in self.layout.samples:
            if (len(sample.grid) != 3 or any(type(v) is not int or v < 1 for v in sample.grid)
                    or not sample.video.numel() or math.prod(sample.grid) != sample.video.numel()):
                raise ValueError("Each sample requires a complete row-major video grid.")
            for indices in (sample.video, sample.global_queries, sample.global_keys):
                if (indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64)
                        or indices.device != q.device
                        or bool(((indices < 0) | (indices >= self.layout.tokens)).any())):
                    raise ValueError("Layout indices must be valid integers on the attention device.")
                if torch.unique(indices).numel() != indices.numel():
                    raise ValueError("Layout indices cannot contain duplicates.")
            if not bool(torch.isin(sample.global_keys, sample.global_queries).all()):
                raise ValueError("Global keys must be a subset of global queries.")
            covered.append(torch.cat((sample.video, sample.global_queries)))
        if not covered:
            raise ValueError("Block-sparse attention requires at least one sample.")
        all_queries = torch.cat(covered)
        if all_queries.numel() != self.layout.tokens or torch.unique(all_queries).numel() != self.layout.tokens:
            raise ValueError("Layout must cover each query exactly once without sharing samples.")


@dataclass(frozen=True)
class BlockSparseRow:
    sample: int
    head: int
    queries: torch.Tensor
    keys: torch.Tensor
    log_weights: torch.Tensor


@dataclass(frozen=True)
class BlockSparsePlan:
    """Rows use original token indices; reordering rows never changes output order."""

    rows: tuple[BlockSparseRow, ...]


class BlockSparsePicker(Protocol):
    def __call__(self, request: BlockSparseRequest) -> BlockSparsePlan: ...


class BlockSparseScheduler(Protocol):
    def __call__(self, plan: BlockSparsePlan) -> tuple[int, ...]: ...


@runtime_checkable
class BlockSparsePhysicalExecutor(Protocol):
    def execute_tiles(
        self, request: BlockSparseRequest, value: torch.Tensor, plan: BlockSparsePlan, *,
        attn_mask: torch.Tensor | None, is_causal: bool, sink_logits: torch.Tensor | None,
        softcap: float, query_chunk: int,
    ) -> torch.Tensor | None: ...


def _validate_plan(request: BlockSparseRequest, plan: BlockSparsePlan) -> None:
    seen = torch.zeros((request.query.shape[1], request.layout.tokens),
                       device=request.query.device, dtype=torch.int32)
    for row in plan.rows:
        if not 0 <= row.sample < len(request.layout.samples) or not 0 <= row.head < request.query.shape[1]:
            raise ValueError("Block-sparse row references an invalid sample or head.")
        sample = request.layout.samples[row.sample]
        valid_queries = torch.cat((sample.video, sample.global_queries))
        valid_keys = torch.cat((sample.video, sample.global_keys))
        for indices, valid in ((row.queries, valid_queries), (row.keys, valid_keys)):
            if (indices.ndim != 1 or indices.device != request.query.device
                    or indices.dtype not in (torch.int32, torch.int64) or not indices.numel()
                    or torch.unique(indices).numel() != indices.numel()
                    or not bool(torch.isin(indices, valid).all())):
                raise ValueError("Block-sparse row has invalid or duplicate sample-local indices.")
        if (row.log_weights.shape != row.keys.shape or row.log_weights.device != request.query.device
                or not row.log_weights.is_floating_point() or not bool(torch.isfinite(row.log_weights).all())):
            raise ValueError("Block-sparse row must have finite per-key log weights.")
        if not bool(torch.isin(sample.global_keys, row.keys).all()):
            raise ValueError("Every row must retain the sample's global keys.")
        if bool((row.log_weights[torch.isin(row.keys, sample.global_keys)] != 0).any()):
            raise ValueError("Global keys must have zero sampling correction.")
        if bool(torch.isin(row.queries, sample.global_queries).any()):
            if not bool(torch.isin(valid_keys, row.keys).all()) or bool((row.log_weights != 0).any()):
                raise ValueError("Global queries must attend all valid sample keys without correction.")
        seen[row.head, row.queries.long()] += 1
    if not bool((seen == 1).all()):
        raise ValueError("Block-sparse plan must cover every query once per head.")


def _row(sample: int, head: int, queries: torch.Tensor, keys: torch.Tensor,
         weights: torch.Tensor | None = None) -> BlockSparseRow:
    if weights is None:
        weights = torch.zeros(keys.numel(), device=keys.device, dtype=torch.float32)
    return BlockSparseRow(sample, head, queries.long(), keys.long(), weights)


def _global_row(sample_id: int, head: int, sample: BasaSample) -> list[BlockSparseRow]:
    if not sample.global_queries.numel():
        return []
    return [_row(sample_id, head, sample.global_queries, torch.cat((sample.video, sample.global_keys)))]


def _blocks(video: torch.Tensor, grid: tuple[int, int, int],
            shape: tuple[int, int, int]) -> list[torch.Tensor]:
    if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("Block shape must contain three positive integers.")
    lattice = video.reshape(grid)
    return [lattice[t:t + shape[0], h:h + shape[1], w:w + shape[2]].reshape(-1)
            for t in range(0, grid[0], shape[0])
            for h in range(0, grid[1], shape[1])
            for w in range(0, grid[2], shape[2])]


def inclusion_probabilities(scores: torch.Tensor, budget: int) -> torch.Tensor:
    """Positive PPS inclusion probabilities whose sum is the integer budget."""
    if (scores.ndim != 1 or not scores.numel() or type(budget) is not int
            or not 1 <= budget <= scores.numel() or not bool(torch.isfinite(scores).all())
            or bool((scores < 0).any())):
        raise ValueError("Sampling requires finite nonnegative scores and a valid integer budget.")
    weights = scores.to(torch.float64).clamp_min(1e-30)
    probabilities = torch.zeros_like(weights)
    active = torch.ones_like(weights, dtype=torch.bool)
    remaining = budget
    while bool(active.any()):
        candidates = weights[active] * (remaining / weights[active].sum())
        saturated = candidates >= 1
        if not bool(saturated.any()):
            probabilities[active] = candidates
            break
        indices = torch.nonzero(active, as_tuple=False).flatten()[saturated]
        probabilities[indices] = 1
        active[indices] = False
        remaining -= indices.numel()
        if not remaining:
            break
    return probabilities


def systematic_sample(probabilities: torch.Tensor, offset: float) -> torch.Tensor:
    """Draw a fixed-size sample with the stated first-order inclusion probabilities."""
    if (probabilities.ndim != 1 or not probabilities.numel() or not math.isfinite(offset)
            or not 0 <= offset < 1 or not bool(torch.isfinite(probabilities).all())
            or bool(((probabilities <= 0) | (probabilities > 1)).any())):
        raise ValueError("Systematic sampling needs probabilities in (0, 1] and offset in [0, 1).")
    p = probabilities.to(torch.float64)
    budget = round(float(p.sum()))
    if not math.isclose(float(p.sum()), budget, rel_tol=0, abs_tol=1e-7):
        raise ValueError("Inclusion probabilities must sum to an integer.")
    points = torch.arange(budget, device=p.device, dtype=p.dtype) + offset
    return torch.searchsorted(p.cumsum(0), points, right=True).clamp_max(p.numel() - 1)


def _centroids(query: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One farthest-first intra-block assignment and mean update."""
    x = query.float()
    chosen = [0]
    for _ in range(1, min(count, x.shape[0])):
        distance = torch.cdist(x, x[chosen]).square().amin(dim=1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    labels = torch.cdist(x, x[chosen]).argmin(dim=1)
    centers, weights = [], []
    for label in range(len(chosen)):
        members = x[labels == label]
        if members.numel():
            centers.append(members.mean(0))
            weights.append(members.shape[0] / x.shape[0])
    return torch.stack(centers), torch.tensor(weights, device=x.device)


@dataclass(frozen=True)
class ABPicker:
    query_block: int = 128
    key_block: int = 4
    clusters: int = 4
    offset: float | None = None
    generator: torch.Generator | None = None

    def __call__(self, request: BlockSparseRequest) -> BlockSparsePlan:
        request.validate()
        if min(self.query_block, self.key_block, self.clusters) < 1:
            raise ValueError("AB block and cluster sizes must be positive.")
        rows = []
        scale = request.scale if request.scale is not None else request.query.shape[-1] ** -0.5
        for sample_id, sample in enumerate(request.layout.samples):
            keys = list(sample.video.split(self.key_block))
            budget = max(1, math.ceil(request.density * len(keys)))
            if budget == len(keys):
                full_keys = torch.cat((sample.video, sample.global_keys))
                for head in range(request.query.shape[1]):
                    for queries in sample.video.split(self.query_block):
                        rows.append(_row(sample_id, head, queries, full_keys))
                    rows.extend(_global_row(sample_id, head, sample))
                continue
            block_offsets = torch.arange(self.key_block, device=sample.video.device)
            for head in range(request.query.shape[1]):
                kh = head // (request.query.shape[1] // request.key.shape[1])
                pools = [(block_id, group) for block_id, block in enumerate(keys) for group in block.split(2)]
                pooled = torch.stack([request.key[index, kh].float().mean(0) for _, index in pools])
                pool_owners = torch.tensor([block_id for block_id, _ in pools], device=pooled.device)
                lengths = torch.tensor([index.numel() for _, index in pools], device=pooled.device)
                for queries in sample.video.split(self.query_block):
                    centers, weights = _centroids(request.query[queries, head], self.clusters)
                    logits = centers @ pooled.T * scale + lengths.float().log()
                    masses = (logits.softmax(-1) * weights[:, None]).sum(0)
                    scores = masses.new_zeros(len(keys)).index_add_(0, pool_owners, masses)
                    probabilities = inclusion_probabilities(scores, budget)
                    if self.offset is None and self.generator is None:
                        raise ValueError("AB sampling requires an explicit generator or systematic offset.")
                    offset = (self.offset if self.offset is not None else
                              float(torch.rand((), device=pooled.device, generator=self.generator)))
                    selected = systematic_sample(probabilities, offset)
                    positions = (selected[:, None] * self.key_block + block_offsets).reshape(-1)
                    correction = (-probabilities[selected].log())[:, None].expand(-1, self.key_block).reshape(-1)
                    if sample.video.numel() % self.key_block:
                        valid = positions < sample.video.numel()
                        positions, correction = positions[valid], correction[valid]
                    selected_keys = sample.video[positions]
                    correction = correction.float()
                    rows.append(_row(sample_id, head, queries, torch.cat((selected_keys, sample.global_keys)),
                                     torch.cat((correction, correction.new_zeros(sample.global_keys.numel())))))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows))


@dataclass(frozen=True)
class SpadeHeadPolicy:
    local_blocks: int = 0
    keep_fraction: float = 1.0


class SpadePolicyFunction(Protocol):
    def __call__(self, *, head: int, score: float, request: BlockSparseRequest) -> SpadeHeadPolicy: ...


def spade_mass_rows(blocks, shape, grid, query_summary, key_summary, *, scale, density, target):
    """Reserve 3-D neighbors, then fill a bounded prefix by estimated visual mass."""
    count = len(blocks)
    budget = math.ceil(density * count)
    if density == 1 or budget == 1:
        for i in range(count):
            yield range(count) if density == 1 else [i]
        return
    sizes = key_summary.new_tensor([b.numel() for b in blocks]).log_()
    _, height, width = (math.ceil(n / tile) for n, tile in zip(grid, shape, strict=True))
    ids = torch.arange(count, device=key_summary.device)
    coords = (ids // (height * width), ids // width % height, ids % width)
    local_limit = min(7, (budget + 1) // 2)
    # Bound score workspace even when the spatial grid is large.
    chunk = max(1, min(128, 262144 // count))
    for start in range(0, count, chunk):
        part = slice(start, start + chunk)
        q = query_summary[part]
        mass = ((q @ key_summary.T) * scale + sizes).softmax(-1)
        distance = sum((axis[part, None] - axis).abs() for axis in coords)
        priority = mass.masked_fill(distance > 1, -1).masked_fill_(distance == 0, 2)
        neighbors = priority.argsort(descending=True, stable=True)[:, :local_limit]
        local = torch.zeros_like(mass, dtype=torch.bool)
        local.scatter_(1, neighbors, priority.gather(1, neighbors) >= 0)
        ranked = (mass + 2 * local).argsort(descending=True, stable=True)[:, :budget]
        ordered = mass.gather(1, ranked)
        keep = local.gather(1, ranked)
        keep[:, 1:] |= ordered.cumsum(1)[:, :-1] < target
        for row in ranked.masked_fill(~keep, -1).tolist():
            yield sorted(j for j in row if j >= 0)


@dataclass(frozen=True)
class SPADEPicker:
    candidates: tuple[tuple[int, int, int], ...] = ((1, 4, 4), (2, 2, 4), (4, 2, 2))
    policy: SpadePolicyFunction | None = None
    mass_target: float = 0.0

    def __call__(self, request: BlockSparseRequest) -> BlockSparsePlan:
        request.validate()
        if not self.candidates:
            raise ValueError("SPADE requires at least one 3-D blocking candidate.")
        if (type(self.mass_target) not in {int, float} or not 0 <= self.mass_target <= 1
                or self.mass_target and self.policy is not None):
            raise ValueError("Adaptive SPADE requires a valid mass target and no custom head policy.")
        rows = []
        for sample_id, sample in enumerate(request.layout.samples):
            candidates = [_blocks(sample.video, sample.grid, shape) for shape in self.candidates]
            for head in range(request.query.shape[1]):
                scores = []
                for blocks in candidates:
                    score = sum(float(F.normalize(request.query[b, head].float(), dim=-1).sum(0).square().sum())
                                for b in blocks)
                    scores.append(score)
                winner = max(range(len(scores)), key=scores.__getitem__)
                blocks = candidates[winner]
                policy = (self.policy(head=head, score=scores[winner], request=request) if self.policy
                          else SpadeHeadPolicy(keep_fraction=request.density))
                if (not isinstance(policy, SpadeHeadPolicy) or type(policy.local_blocks) is not int
                        or policy.local_blocks < 0 or not math.isfinite(policy.keep_fraction)
                        or not 0 < policy.keep_fraction <= 1):
                    raise ValueError("SPADE policy must return a valid per-head sparsity scheme.")
                kh = head // (request.query.shape[1] // request.key.shape[1])
                key_summary = torch.stack([request.key[b, kh].float().mean(0) for b in blocks])
                if self.mass_target:
                    q_summary = torch.stack([request.query[b, head].float().mean(0) for b in blocks])
                    selections = spade_mass_rows(
                        blocks, self.candidates[winner], sample.grid, q_summary, key_summary,
                        scale=request.scale if request.scale is not None else request.query.shape[-1] ** -0.5,
                        density=request.density, target=self.mass_target,
                    )
                    for queries, indices in zip(blocks, selections, strict=True):
                        video_keys = torch.cat([blocks[j] for j in indices])
                        rows.append(_row(sample_id, head, queries, torch.cat((video_keys, sample.global_keys))))
                    rows.extend(_global_row(sample_id, head, sample))
                    continue
                for i, queries in enumerate(blocks):
                    q_summary = request.query[queries, head].float().mean(0)
                    importance = key_summary @ q_summary
                    keep = max(1, math.ceil(policy.keep_fraction * len(blocks)))
                    selected = set(importance.topk(keep).indices.tolist())
                    selected.update(range(max(0, i - policy.local_blocks), min(len(blocks), i + policy.local_blocks + 1)))
                    video_keys = torch.cat([blocks[j] for j in sorted(selected)])
                    rows.append(_row(sample_id, head, queries, torch.cat((video_keys, sample.global_keys))))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows))


@dataclass
class _ClusterState:
    signature: tuple
    step: int
    labels: torch.Tensor
    subset: torch.Tensor
    centers: torch.Tensor


def _dispatch_hva_anchor_triton(
    data: torch.Tensor,
    centers: torch.Tensor,
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _require_hva_triton_device(data.device)
    if centers.device != data.device:
        raise ValueError("Triton HVA anchors require matching CUDA tensors.")
    if (data.dtype != torch.float32 or centers.dtype != torch.float32
            or not data.is_contiguous() or not centers.is_contiguous()):
        raise ValueError("Triton HVA anchors require contiguous FP32 tensors.")
    hva_anchor_assign = _load_hva_anchor_assign()
    result = hva_anchor_assign(data, centers, grid=grid, block=block)
    if not isinstance(result, tuple) or len(result) != 3:
        raise ValueError("Triton HVA anchors returned an invalid result tuple.")
    labels, nearest_distance, second_distance = result
    expected_shape = (data.shape[0],)
    if (not isinstance(labels, torch.Tensor) or labels.shape != expected_shape
            or labels.dtype != torch.long or labels.device != data.device):
        raise ValueError("Triton HVA anchors returned invalid labels.")
    if any(not isinstance(distance, torch.Tensor) or distance.shape != expected_shape
           or distance.dtype != torch.float32 or distance.device != data.device
           for distance in (nearest_distance, second_distance)):
        raise ValueError("Triton HVA anchors returned invalid distances.")
    if labels.numel() and bool(((labels < 0) | (labels >= centers.shape[0])).any()):
        raise ValueError("Triton HVA anchors returned a label outside the center range.")
    if any(bool((torch.isnan(distance) | (distance < 0)).any())
           for distance in (nearest_distance, second_distance)):
        raise ValueError("Triton HVA anchors returned an invalid distance value.")
    return labels, nearest_distance, second_distance


def _require_hva_triton_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise ValueError("Triton HVA anchors require CUDA tensors.")
    if torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("Triton HVA anchors require CUDA SM80 or newer.")


def _load_hva_anchor_assign():
    try:
        from mirai.core.models.hva_anchor_triton import hva_anchor_assign
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Triton HVA anchor assignment is unavailable.") from exc
    return hva_anchor_assign


class HVAState:
    """Transient, bounded assignments for a single explicitly identified clip."""

    def __init__(self, clip: str, *, max_entries: int, max_tokens: int, max_bytes: int = 64 * 1024 * 1024):
        if (not clip or type(max_entries) is not int or max_entries < 1 or type(max_tokens) is not int
                or max_tokens < 1 or type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("HVA requires a clip identifier and positive state limits.")
        self.clip, self.max_entries, self.max_tokens, self.max_bytes = clip, max_entries, max_tokens, max_bytes
        self._states: dict[tuple, _ClusterState] = {}

    def clear(self) -> None:
        self._states.clear()

    def __getstate__(self):
        raise TypeError("HVA clip state is transient and cannot be serialized.")

    def update(self, x: torch.Tensor, grid: tuple[int, int, int], block: tuple[int, int, int],
               *, key: tuple, step: int, anchor_interval: int, subset_fraction: float,
               indices: torch.Tensor, lineage: tuple = (), anchor_backend: str = "torch") -> torch.Tensor:
        if type(lineage) is not tuple:
            raise ValueError("HVA state lineage must be a tuple.")
        if not isinstance(anchor_backend, str) or anchor_backend not in {"torch", "triton"}:
            raise ValueError("Unknown HVA anchor assignment backend.")
        signature = (grid, block, tuple(x.shape), str(x.dtype), str(x.device), tuple(indices.tolist()),
                     lineage, anchor_backend)
        old = self._states.get(key)
        if old is not None and (old.signature != signature or step <= old.step):
            raise ValueError("HVA state lineage changed or the step did not advance.")
        if old is None:
            if len(self._states) >= self.max_entries:
                raise ValueError("HVA state entry limit exceeded.")
            used = sum(int(state.labels.numel()) for state in self._states.values())
            if used + x.shape[0] > self.max_tokens:
                raise ValueError("HVA state token limit exceeded.")
        anchor = old is None or step % anchor_interval == 0 or step != old.step + 1
        data = x.detach().float()
        if anchor:
            lattice = torch.arange(x.shape[0], device=x.device).reshape(grid)
            blocks = _blocks(lattice.reshape(-1), grid, block)
            centers = torch.stack([data[index].mean(0) for index in blocks])
            if anchor_backend == "triton":
                labels, nearest_distance, second_distance = _dispatch_hva_anchor_triton(
                    data.contiguous(), centers.contiguous(), grid=grid, block=block)
                ratio = nearest_distance / second_distance.clamp_min(1e-12)
                ratio = torch.nan_to_num(ratio, nan=0.0)
            else:
                dims = tuple(math.ceil(grid[i] / block[i]) for i in range(3))
                axes = [torch.arange(size, device=x.device) for size in dims]
                center_coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
                axes = [torch.arange(size, device=x.device) for size in grid]
                token_coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
                home = torch.div(token_coords, torch.tensor(block, device=x.device), rounding_mode="floor")
                local = (home[:, None, :] - center_coords[None, :, :]).abs().amax(-1) <= 1
                distances = torch.cdist(data, centers).masked_fill(~local, float("inf"))
                labels = distances.argmin(-1)
                if centers.shape[0] > 1:
                    nearest = distances.topk(2, largest=False).values
                    ratio = nearest[:, 0] / nearest[:, 1].clamp_min(1e-12)
                    ratio = torch.nan_to_num(ratio, nan=0.0)
                else:
                    ratio = data.new_zeros(x.shape[0])
            count = min(x.shape[0], max(1, math.ceil(subset_fraction * x.shape[0])))
            subset = ratio.topk(count).indices
        else:
            labels, centers, subset = old.labels.clone(), old.centers, old.subset
            labels[subset] = torch.cdist(data[subset], centers).argmin(-1)
        sums = torch.zeros_like(centers).index_add_(0, labels, data)
        counts = torch.bincount(labels, minlength=centers.shape[0]).to(sums.dtype)
        centers = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], centers)
        state = _ClusterState(signature, step, labels.detach(), subset.detach(), centers.detach())
        states = (entry for existing_key, entry in self._states.items() if existing_key != key)
        size = sum(tensor.numel() * tensor.element_size() for entry in states
                   for tensor in (entry.labels, entry.subset, entry.centers))
        size += sum(tensor.numel() * tensor.element_size() for tensor in (state.labels, state.subset, state.centers))
        if size > self.max_bytes:
            raise ValueError("HVA state byte limit exceeded.")
        self._states[key] = state
        return labels


@dataclass(frozen=True)
class HVAPicker:
    state: HVAState
    block: tuple[int, int, int] = (1, 4, 4)
    anchor_interval: int = 4
    subset_fraction: float = 0.25
    query_tile: int = 128
    key_tile: int = 128
    merge_work_limit: int | None = None
    anchor_backend: str = "torch"

    def __call__(self, request: BlockSparseRequest) -> BlockSparsePlan:
        saved = self.state._states.copy()
        try:
            return self._plan(request)
        except Exception:
            self.state._states = saved
            raise

    def _plan(self, request: BlockSparseRequest) -> BlockSparsePlan:
        request.validate()
        if (request.clip != self.state.clip or not request.clip or type(self.anchor_interval) is not int
                or self.anchor_interval < 1 or not 0 < self.subset_fraction <= 1
                or type(self.query_tile) is not int or type(self.key_tile) is not int
                or min(self.query_tile, self.key_tile) < 1
                or not isinstance(self.anchor_backend, str) or self.anchor_backend not in {"torch", "triton"}
                or self.merge_work_limit is not None and (type(self.merge_work_limit) is not int
                                                          or self.merge_work_limit < 1)):
            raise ValueError("HVA requires matching clip lineage and valid refresh, subset, and tile settings.")
        _blocks(request.layout.samples[0].video, request.layout.samples[0].grid, self.block)
        rows = []
        merge_work = 0
        query_heads = request.query.shape[1]
        kv_heads = request.key.shape[1]
        heads_per_kv = query_heads // kv_heads
        for sample_id, sample in enumerate(request.layout.samples):
            k_clusters: dict[int, tuple[list[torch.Tensor], torch.Tensor]] = {}
            for head in range(query_heads):
                kh = head // heads_per_kv
                kwargs = dict(
                    grid=sample.grid,
                    block=self.block,
                    step=request.step,
                    anchor_interval=self.anchor_interval,
                    subset_fraction=self.subset_fraction,
                    indices=sample.video,
                    anchor_backend=self.anchor_backend,
                    lineage=(query_heads, kv_heads, heads_per_kv, kh),
                )
                prefix = (request.branch, request.layer, sample_id)
                q_labels = self.state.update(request.query[sample.video, head],
                                             key=(*prefix, head, "q"), **kwargs)
                cached = k_clusters.get(kh)
                if cached is None:
                    k_labels = self.state.update(request.key[sample.video, kh],
                                                 key=(*prefix, kh, "k"), **kwargs)
                    k_groups = [sample.video[k_labels == i] for i in k_labels.unique().tolist()]
                    k_means = torch.stack([request.key[group, kh].float().mean(0) for group in k_groups])
                    cached = (k_groups, k_means)
                    k_clusters[kh] = cached
                k_groups, k_centers = cached
                q_groups = [sample.video[q_labels == i] for i in q_labels.unique().tolist()]
                keep = max(1, math.ceil(request.density * len(k_groups)))
                groups = []
                for q_group in q_groups:
                    q_center = request.query[q_group, head].float().mean(0)
                    selected = set((k_centers @ q_center).topk(keep).indices.tolist())
                    groups.append((q_group, selected))

                sizes = tuple(group.numel() for group in k_groups)
                global_size = sample.global_keys.numel()

                def cost(queries: torch.Tensor, selected: set[int], sizes=sizes, global_size=global_size) -> int:
                    size = sum(sizes[i] for i in selected) + global_size
                    return math.ceil(queries.numel() / self.query_tile) * math.ceil(size / self.key_tile)

                # Merge only when CTA-aligned work is reduced; union preserves all prior keys.
                changed = True
                while changed:
                    changed = False
                    for i in range(len(groups)):
                        for j in range(i + 1, len(groups)):
                            qi, ki = groups[i]
                            qj, kj = groups[j]
                            if self.merge_work_limit is not None:
                                merge_work += qi.numel() + qj.numel() + 4 * (len(ki) + len(kj)) + 1
                                if merge_work > self.merge_work_limit:
                                    raise ValueError("Flex sparse selector exceeds its bounded merge work.")
                            merged_q, merged_k = torch.cat((qi, qj)), ki | kj
                            if cost(merged_q, merged_k) < cost(qi, ki) + cost(qj, kj):
                                groups[i] = (merged_q, merged_k)
                                groups.pop(j)
                                changed = True
                                break
                        if changed:
                            break
                for queries, selected in groups:
                    keys = torch.cat([k_groups[i] for i in sorted(selected)] + [sample.global_keys])
                    rows.append(_row(sample_id, head, queries, keys))
                rows.extend(_global_row(sample_id, head, sample))
        return BlockSparsePlan(tuple(rows))


def _block_sparse_scores(
    request: BlockSparseRequest, row: BlockSparseRow, queries: torch.Tensor,
    keys: torch.Tensor, log_weights: torch.Tensor, *, dtype: torch.dtype,
    attn_mask: torch.Tensor | None, is_causal: bool, softcap: float,
) -> torch.Tensor:
    q, k = request.query, request.key
    kh = row.head // (q.shape[1] // k.shape[1])
    scale = request.scale if request.scale is not None else q.shape[-1] ** -0.5
    scores = q[queries, row.head].to(dtype) @ k[keys, kh].to(dtype).T * scale
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    scores = scores + log_weights.to(dtype)[None, :]
    if attn_mask is not None:
        mask = attn_mask if attn_mask.ndim == 2 else attn_mask[0 if attn_mask.shape[0] == 1 else row.head]
        selected = mask[queries[:, None], keys[None, :]]
        scores = scores.masked_fill(~selected, float("-inf")) if selected.dtype == torch.bool else scores + selected
    if is_causal:
        scores = scores.masked_fill(keys[None, :] > queries[:, None], float("-inf"))
    return scores


def _validate_attention_modifiers(query: torch.Tensor, sink_logits: torch.Tensor | None, softcap: float) -> None:
    if not math.isfinite(softcap) or softcap < 0:
        raise ValueError("Invalid causal or softcap setting.")
    if sink_logits is not None and (sink_logits.ndim != 2 or sink_logits.shape[1] != query.shape[1]
                                    or sink_logits.device != query.device or not sink_logits.is_floating_point()):
        raise ValueError("Sink logits must have shape [sinks, query_heads] on the attention device.")


def block_sparse_attention(
    request: BlockSparseRequest, value: torch.Tensor, picker: BlockSparsePicker, *,
    attn_mask: torch.Tensor | None = None, is_causal: bool = False,
    sink_logits: torch.Tensor | None = None, softcap: float = 0.0,
    scheduler: BlockSparseScheduler | None = None, query_chunk: int = 128,
) -> torch.Tensor:
    """Execute a selector plan in original token order with sample-local visibility.

    Sink logits have shape [sinks, query_heads] and contribute to the softmax
    denominator with zero values. SIP's inverse probabilities are added after
    softcap; its normalized output is a ratio estimator and can be biased.
    """
    flex = csr = False
    if scheduler is not None:
        from mirai.core.models.bsa_execution_planner import BSAExecutionPlanner

        flex = isinstance(scheduler, BSAExecutionPlanner) and scheduler.mode == "flex"
        csr = isinstance(scheduler, BSAExecutionPlanner) and scheduler.mode == "triton_csr"
        if csr and request.layout.tokens > 1024:
            from mirai.core.models.bsa_execution_planner import (
                _require_triton_csr_device, _triton_csr_shape_capacity,
            )

            _triton_csr_shape_capacity(request, sink_logits=sink_logits)
            _require_triton_csr_device(request.query.device)
    request.validate()
    q, k = request.query, request.key
    if value.shape != k.shape or value.device != k.device or value.dtype != k.dtype:
        raise ValueError("Block-sparse attention requires matching K/V shape, device, and dtype.")
    if type(is_causal) is not bool or type(query_chunk) is not int or query_chunk < 1:
        raise ValueError("Invalid causal or softcap setting.")
    _validate_attention_modifiers(q, sink_logits, softcap)
    if attn_mask is not None and (attn_mask.device != q.device or attn_mask.ndim not in (2, 3)
                                  or attn_mask.shape[-2:] != (q.shape[0], k.shape[0])
                                  or attn_mask.ndim == 3 and attn_mask.shape[0] not in (1, q.shape[1])
                                  or attn_mask.dtype != torch.bool and not attn_mask.is_floating_point()):
        raise ValueError("Attention mask must be bool or additive [tokens, tokens] or [heads, tokens, tokens].")
    if flex:
        from mirai.core.models.bsa_execution_planner import _flex_shape_capacity

        _flex_shape_capacity(request)
    plan = picker(request)
    if flex:
        from mirai.core.models.bsa_execution_planner import _flex_plan_capacity

        _flex_plan_capacity(request, plan)
    elif csr and request.layout.tokens > 1024:
        from mirai.core.models.bsa_execution_planner import _triton_csr_plan_capacity

        _triton_csr_plan_capacity(request, plan)
    _validate_plan(request, plan)
    if isinstance(scheduler, BlockSparsePhysicalExecutor):
        tiled = scheduler.execute_tiles(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                        sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)
        if tiled is not None:
            return tiled
    order = tuple(range(len(plan.rows))) if scheduler is None else scheduler(plan)
    if tuple(sorted(order)) != tuple(range(len(plan.rows))):
        raise ValueError("Block-sparse scheduler must return a permutation of all row indices.")
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    result = torch.empty_like(q)
    for row_index in order:
        row = plan.rows[row_index]
        kh = row.head // (q.shape[1] // k.shape[1])
        for queries in row.queries.split(query_chunk):
            scores = _block_sparse_scores(request, row, queries, row.keys, row.log_weights, dtype=dtype,
                                          attn_mask=attn_mask, is_causal=is_causal, softcap=softcap)
            key_count = scores.shape[1]
            if sink_logits is not None and sink_logits.numel():
                sinks = sink_logits[:, row.head].to(dtype).expand(scores.shape[0], -1)
                scores = torch.cat((scores, sinks), dim=-1)
            fully_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
            safe_scores = torch.where(fully_masked, torch.zeros_like(scores), scores)
            probabilities = torch.softmax(safe_scores, dim=-1).masked_fill(fully_masked, 0)[:, :key_count]
            result[queries, row.head] = (probabilities @ value[row.keys, kh].to(probabilities.dtype)).to(q.dtype)
    return result


def _admit_flex_selector(request: BlockSparseRequest, mode: str) -> None:
    """Bound built-in selector construction before creating a large logical plan."""
    from mirai.core.models.bsa_execution_planner import (
        _MAX_FLEX_BUILD_WORK, _MAX_PLAN_MEMBERSHIPS, _MAX_PLAN_ROWS, _flex_shape_capacity,
    )

    _flex_shape_capacity(request)
    request.validate()
    if request.query.shape[-1] not in (16, 32, 64, 128, 256):
        raise ValueError("Flex sparse execution requires head dimension 16, 32, 64, 128 or 256.")
    rows = keys = work = 0
    heads = request.query.shape[1]
    kv_heads = request.key.shape[1]
    ab = ABPicker()
    spade = SPADEPicker()
    for sample in request.layout.samples:
        video = sample.video.numel()
        globals_ = sample.global_keys.numel()
        global_row = bool(sample.global_queries.numel())
        if mode == "ab_sparse":
            groups = (video + ab.query_block - 1) // ab.query_block
            blocks = (video + ab.key_block - 1) // ab.key_block
            budget = math.ceil(request.density * blocks)
            selected = min(video, ab.key_block * budget)
            # PPS saturation can visit every key block once per iteration.
            work += heads * groups * (blocks * blocks if budget < blocks else 1)
        elif mode == "hva":
            block = HVAPicker.block
            groups = math.prod((size + tile - 1) // tile for size, tile in zip(sample.grid, block))
            selected = video
            if video * groups > _MAX_PLAN_MEMBERSHIPS:
                raise ValueError("Flex sparse HVA token-center capacity exceeded.")
            work += (heads + kv_heads) * video * groups + heads * groups * groups
        else:
            groups = max(math.prod((size + tile - 1) // tile for size, tile in zip(sample.grid, shape))
                         for shape in spade.candidates)
            selected = video
            work += heads * (groups * groups + len(spade.candidates) * video)
        rows += heads * (groups + global_row)
        keys += heads * (groups * (selected + globals_) + global_row * (video + globals_))
        if rows > _MAX_PLAN_ROWS or keys > _MAX_PLAN_MEMBERSHIPS or work > _MAX_FLEX_BUILD_WORK:
            raise ValueError("Flex sparse selector exceeds its bounded plan or build work capacity.")


def _admit_triton_csr_selector(
    request: BlockSparseRequest, mode: str, *, sink_logits: torch.Tensor | None = None,
) -> None:
    """Bound built-in CSR selector work and compact metadata before selector mutation."""
    from mirai.core.models.bsa_csr_triton import _MAX_CSR_MEMBERSHIPS, _MAX_CSR_ROWS
    from mirai.core.models.bsa_execution_planner import (
        _MAX_CSR_METADATA_BYTES, _MAX_CSR_SELECTOR_WORK, _require_triton_csr_device,
        _triton_csr_shape_capacity,
    )

    tokens, heads, _ = _triton_csr_shape_capacity(request, sink_logits=sink_logits)
    query_memberships = tokens * heads

    kv_heads = request.key.shape[1]
    rows = keys = work = 0
    max_query_row = max_key_row = 0
    ab = ABPicker()
    hva = HVAPicker.block
    spade = SPADEPicker()
    for sample in request.layout.samples:
        video = sample.video.numel()
        global_queries = sample.global_queries.numel()
        global_keys = sample.global_keys.numel()
        global_row = bool(global_queries)
        if video < 1:
            raise ValueError("Triton CSR selector requires nonempty video samples.")
        if mode == "ab_sparse":
            groups = math.ceil(video / ab.query_block)
            blocks = math.ceil(video / ab.key_block)
            budget = max(1, math.ceil(request.density * blocks))
            selected = min(video, ab.key_block * budget)
            # PPS saturation may revisit every key block once per iteration.
            work += heads * groups * (blocks * blocks if budget < blocks else 1)
            largest_query = max(min(video, ab.query_block), global_queries)
            largest_key = max(selected + global_keys, video + global_keys if global_row else 0)
        elif mode == "hva":
            groups = math.prod(math.ceil(size / tile) for size, tile in zip(sample.grid, hva))
            selected = video
            # Keep the Flex selector's assignment/scoring bound and reserve the
            # worst-case restart-and-merge comparisons made by HVAPicker.
            work += (heads + kv_heads) * video * groups + heads * groups * groups
            merge_work = (
                video * groups * (groups - 1) // 2
                + 4 * groups * groups * (groups * groups - 1) // 3
                + groups * (groups + 1) * (groups - 1) // 6
            )
            work += heads * merge_work
            largest_query = max(video, global_queries)
            largest_key = video + global_keys
        elif mode == "spade":
            groups = max(math.prod(math.ceil(size / tile) for size, tile in zip(sample.grid, shape))
                         for shape in spade.candidates)
            selected = video
            work += heads * (groups * groups + len(spade.candidates) * video)
            largest_query = max(video, global_queries)
            largest_key = video + global_keys
        else:
            raise ValueError("Unknown built-in block-sparse selector mode.")

        rows += heads * (groups + global_row)
        keys += heads * (groups * (selected + global_keys) + global_row * (video + global_keys))
        max_query_row = max(max_query_row, largest_query)
        max_key_row = max(max_key_row, largest_key)
        if (rows > _MAX_CSR_ROWS or keys > _MAX_CSR_MEMBERSHIPS
                or work > _MAX_CSR_SELECTOR_WORK):
            raise ValueError("Triton CSR selector exceeds its bounded row, membership, or build-work capacity.")

    metadata_bytes = 4 * (query_memberships + rows + 1 + keys * 2)
    max_row_temporary_bytes = max(8 * max_query_row, 4 * max_key_row)
    if (query_memberships > _MAX_CSR_MEMBERSHIPS
            or metadata_bytes + max_row_temporary_bytes > _MAX_CSR_METADATA_BYTES):
        raise ValueError("Triton CSR selector exceeds its bounded metadata capacity.")
    _require_triton_csr_device(request.query.device)
    request.validate()


class BlockSparseRun:
    """Clip-scoped selector, RNG and execution-planner state."""

    def __init__(self, policy, seed):
        self.policy = policy
        self.seed = int(seed)
        self.clip = uuid.uuid4().hex
        self.state = HVAState(self.clip, max_entries=8192, max_tokens=2_000_000)
        self.selector = None
        self.scheduler = None
        self.scheduler_device = None
        self.west_adapter_guard = None
        self.generators = {}
        self.branch = None
        self.step = None
        self.allot_densities = None
        self.allot_step = None

    def set_allot_step(self, step):
        expected = 0 if self.allot_step is None else self.allot_step + 1
        if (self.allot_densities is None or self.branch is not None or step != expected
                or not 0 <= step < len(self.allot_densities)):
            raise ValueError("ALLOT block-sparse steps must advance through the calibrated schedule.")
        self.allot_step = step

    def configure_timesteps(self, timesteps):
        if self.selector is not None:
            self.selector.configure_schedule(tuple(float(value) for value in timesteps.detach().cpu().tolist()))

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        prior = self.selector.prior if self.selector is not None else None
        if prior is not None and prior.branches:
            from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver

            if (sampler, tuple(geometry), float(cfg_scale)) != (prior.sampler, prior.geometry, prior.cfg_scale):
                raise ValueError("WEST sampler, geometry or CFG scale differs from calibration.")
            if type(solver) is not {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}[prior.sampler]:
                raise ValueError("WEST requires the calibrated built-in sampler implementation.")

    def begin_branch(self, step, branch):
        if self.branch is not None or type(step) is not int or step < 0 or branch not in {"cond", "uncond"}:
            raise ValueError("Block-sparse inference requires a non-overlapping step and CFG branch.")
        if self.allot_densities is not None and step != self.allot_step:
            raise ValueError("ALLOT block-sparse CFG branch does not match the calibrated step.")
        self.step, self.branch = step, branch

    def end_branch(self):
        self.step, self.branch = None, None

    def attention(self, query, key, value, *, layout, layer, sink_logits=None, softcap=0.0):
        if self.branch is None or self.step is None:
            raise ValueError("Block-sparse attention requires a clip-scoped step and CFG branch.")
        builtin_flex = (self.policy.execution_planner == "flex" and self.policy.selector == "none"
                        and self.selector is None)
        builtin_csr = (self.policy.execution_planner == "triton_csr" and self.policy.selector == "none"
                       and self.selector is None)
        builtin_transaction = (self.policy.execution_planner in {"flex", "triton_csr"}
                               and self.policy.selector == "none" and self.selector is None)
        large_csr = layout.tokens > 1024 and builtin_csr
        large_psa_flex = (layout.tokens > 1024 and self.policy.execution_planner == "flex"
                          and self.policy.selector == "psa" and self.selector is not None)
        if large_psa_flex:
            from mirai.core.models.bsa_selectors import SelectorRun

            large_psa_flex = isinstance(self.selector, SelectorRun) and self.selector.selector == "psa"
        if layout.tokens > 1024 and not builtin_flex and not large_psa_flex and not large_csr:
            raise ValueError("Block-sparse eager reference is limited to 1024 packed tokens.")
        density = self.policy.density
        if self.allot_densities is not None:
            if (self.step != self.allot_step or type(layer) is not int
                    or not 0 <= layer < len(self.allot_densities[self.step])):
                raise ValueError("ALLOT block-sparse attention is outside its calibrated step or layer.")
            density = self.allot_densities[self.step][layer]
        request = BlockSparseRequest(query, key, layout, density=density,
                                     step=self.step, branch=self.branch, layer=layer, clip=self.clip)
        if builtin_flex and layout.tokens > 1024:
            _admit_flex_selector(request, self.policy.mode)
        elif large_csr:
            _admit_triton_csr_selector(request, self.policy.mode, sink_logits=sink_logits)
        elif large_psa_flex:
            from mirai.core.models.bsa_selectors import _psa_flex_capacity

            request.validate()
            _psa_flex_capacity(request)
        if self.policy.execution_planner != "off" and self.scheduler is None:
            from mirai.core.models.bsa_execution_planner import (
                BSAExecutionPlanner, CalibrationProfile, execution_architecture,
            )

            profile = (CalibrationProfile.load(self.policy.execution_profile_path)
                       if self.policy.execution_profile_path else None)
            self.scheduler = BSAExecutionPlanner(self.policy.execution_planner,
                                                 execution_architecture(query.device), profile=profile)
            self.scheduler_device = query.device
        if self.scheduler is not None and query.device != self.scheduler_device:
            raise ValueError("Block-sparse execution planner cannot change devices during a clip.")
        if layout.tokens > 1024:
            from mirai.core.models.bsa_execution_planner import BSAExecutionPlanner

            large_executor = (
                type(self.scheduler) is BSAExecutionPlanner
                and ((self.scheduler.mode == "flex" and (builtin_flex or large_psa_flex))
                     or (self.scheduler.mode == "triton_csr" and large_csr))
            )
            if not large_executor:
                raise ValueError("Large block-sparse plans require a supported built-in executor.")
        if self.selector is not None:
            if self.west_adapter_guard is not None:
                self.west_adapter_guard()
            if sink_logits is None and not softcap:
                return self.selector.attention(request, value, scheduler=self.scheduler)
            return self.selector.attention(request, value, scheduler=self.scheduler,
                                           sink_logits=sink_logits, softcap=softcap)
        saved_states = self.state._states.copy() if builtin_transaction else None
        generator_key = None
        generator_state = None
        generator_existed = False
        if self.policy.mode == "ab_sparse":
            generator_key = (self.branch, layer, str(query.device))
            generator_existed = generator_key in self.generators
            if generator_key not in self.generators:
                digest = hashlib.sha256(f"{self.seed}:{self.branch}:{layer}".encode()).digest()
                generator = torch.Generator(device=query.device)
                generator.manual_seed(int.from_bytes(digest[:8], "little"))
                self.generators[generator_key] = generator
            if builtin_transaction:
                generator_state = self.generators[generator_key].get_state()
            picker = ABPicker(generator=self.generators[generator_key])
        elif self.policy.mode == "hva":
            if builtin_flex and layout.tokens > 1024:
                from mirai.core.models.bsa_execution_planner import _MAX_FLEX_BUILD_WORK

                picker = HVAPicker(self.state, merge_work_limit=_MAX_FLEX_BUILD_WORK,
                                   anchor_backend=self.policy.hva_anchor_backend)
            elif large_csr:
                from mirai.core.models.bsa_execution_planner import _MAX_CSR_SELECTOR_WORK

                picker = HVAPicker(self.state, merge_work_limit=_MAX_CSR_SELECTOR_WORK,
                                   anchor_backend=self.policy.hva_anchor_backend)
            else:
                picker = HVAPicker(self.state, anchor_backend=self.policy.hva_anchor_backend)
        else:
            picker = SPADEPicker(mass_target=self.policy.spade_mass_target)
        try:
            return block_sparse_attention(request, value, picker, scheduler=self.scheduler,
                                          sink_logits=sink_logits, softcap=softcap)
        except Exception:
            if builtin_transaction:
                self.state._states = saved_states
                if generator_key is not None:
                    if generator_existed:
                        self.generators[generator_key].set_state(generator_state)
                    else:
                        del self.generators[generator_key]
            raise

    def clear(self):
        self.state.clear()
        if self.selector is not None:
            self.selector.clear()
        if self.scheduler is not None:
            self.scheduler.clear()
        self.west_adapter_guard = None
        self.generators.clear()
        self.end_branch()


@dataclass(frozen=True)
class SparseVideoAttentionTrainPolicy:
    mode: str = "none"
    density: float = 0.25
    sla_linear_weight: float = 0.05
    block_size: int = 128

    def __post_init__(self):
        if self.mode not in ("none", "sla", "radial", "vsa_flex") or not 0 < self.density <= 1:
            raise ValueError("Invalid sparse video training mode or density")
        if not 0 <= self.sla_linear_weight <= 1 or self.block_size < 1:
            raise ValueError("Invalid SLA weight or attention block size")


# Radial Attention (github.com/mit-han-lab/radial-attention). Rank blocks by
# decreasing radial energy, keeping mutual neighbors for transpose traversal.
@lru_cache(maxsize=16)
def _radial_neighbors(grid, size, block, density, device):
    t, h, w = grid
    video = t * h * w
    if min(grid) < 1 or video > size:
        raise ValueError("grid_thw must describe the video prefix of each sample")
    n = math.ceil(size / block)
    m = math.ceil(video / block)
    indices = torch.arange(video)
    coords = torch.stack((indices // (h * w) / t, indices // w % h / h, indices % w / w), 1)
    centers = torch.zeros(m, 3).index_add_(0, indices // block, coords)
    centers /= torch.bincount(indices // block)[:, None]
    dist = torch.cdist(centers, centers)
    dist.fill_diagonal_(-1)
    keep = math.ceil(m * density)
    nearest = torch.zeros(m, m, dtype=torch.bool).scatter_(
        1, dist.topk(keep, largest=False).indices, True
    )
    allowed = torch.ones(n, n, dtype=torch.bool)
    count = m if video == size else video // block
    allowed[:count, :count] = (nearest & nearest.T)[:count, :count]
    lengths = allowed.sum(1, dtype=torch.int32)
    cols = allowed.int().topk(int(lengths.max()), dim=1).indices.int()
    return cols.to(device), lengths.to(device), allowed.to(device)


def _sla_linear(q, k, v, mask):
    # SLA (github.com/thu-ml/SLA), normalized positive kernel attention.
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    x, y = (F.elu(z.to(dtype)) + 1 for z in (q, k))
    z = v.to(dtype)
    if mask is not None:
        weights = mask.to(dtype) if mask.dtype == torch.bool else mask.to(dtype).exp()
        if weights.size(-2) == 1:
            y = y * weights.transpose(-1, -2)
        else:
            features = (x @ y.transpose(-1, -2)) * weights
            return ((features @ z) / features.sum(-1, keepdim=True).clamp_min(1e-12)).to(q.dtype)
    denom = x @ y.sum(-2, keepdim=True).transpose(-1, -2)
    return ((x @ (y.transpose(-1, -2) @ z)) / denom.clamp_min(1e-12)).to(q.dtype)


def sparse_video_attention_train(
    query,
    key,
    value,
    *,
    policy: SparseVideoAttentionTrainPolicy,
    grid_thw=None,
    attn_mask=None,
    cu_seqlens=None,
    use_triton=None,
):
    """BSHD joint attention. Each packed sample starts with its own THW video grid."""
    size = query.size(1)
    if (
        attn_mask is not None
        and attn_mask.ndim == 2
        and attn_mask.shape == (query.size(0), key.size(1))
    ):
        attn_mask = attn_mask[:, None, None, :]
    if cu_seqlens is not None:
        bounds = cu_seqlens.tolist()
        if (
            query.size(0) != 1
            or bounds[0] != 0
            or bounds[-1] != size
            or any(a >= b for a, b in zip(bounds, bounds[1:]))
        ):
            raise ValueError("Invalid packed self-attention boundaries")
        parts = []
        for a, b in zip(bounds, bounds[1:]):
            mask = None if attn_mask is None else attn_mask[..., a:b]
            if mask is not None and mask.size(-2) > 1:
                mask = mask[..., a:b, :]
            parts.append(
                sparse_video_attention_train(
                    query[:, a:b],
                    key[:, a:b],
                    value[:, a:b],
                    policy=policy,
                    grid_thw=grid_thw,
                    attn_mask=mask,
                    use_triton=use_triton,
                )
            )
        return torch.cat(parts, dim=1)
    q, k, v = (x.transpose(1, 2) for x in (query, key, value))
    if policy.mode == "none":
        return F.scaled_dot_product_attention(q, k, v, attn_mask).transpose(1, 2)
    if grid_thw is None or q.shape != k.shape or k.shape != v.shape:
        raise ValueError("Sparse video self-attention requires grid_thw and equal Q/K/V shapes")
    block = policy.block_size
    if policy.mode == "vsa_flex":
        return _vsa_attention(q, k, v, tuple(grid_thw), policy, attn_mask, use_triton).transpose(1, 2)
    cols, lengths, allowed = _radial_neighbors(
        tuple(grid_thw), size, block, policy.density, q.device
    )
    supported = (
        q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.size(-1) in (32, 64, 128)
        and block in (64, 128)
        and attn_mask is None
    )
    if use_triton and not supported:
        raise RuntimeError("Unsupported Triton radial attention layout or mask")
    if supported and use_triton is not False:
        from .radial_attention_triton import RadialAttention

        out = RadialAttention.apply(
            q.contiguous(), k.contiguous(), v.contiguous(), cols, lengths, block
        )
    else:
        pieces = []
        for i in range(0, size, block):
            ids = allowed[i // block].repeat_interleave(block)[:size].nonzero().flatten()
            mask = attn_mask
            if mask is not None:
                if mask.size(-2) > 1:
                    mask = mask[..., i : i + block, :]
                mask = mask.index_select(-1, ids)
            pieces.append(
                F.scaled_dot_product_attention(
                    q[:, :, i : i + block], k.index_select(2, ids), v.index_select(2, ids), mask
                )
            )
        out = torch.cat(pieces, 2)
    if policy.mode == "sla":
        out = torch.lerp(out, _sla_linear(q, k, v, attn_mask), policy.sla_linear_weight)
    return out.transpose(1, 2)


@lru_cache(maxsize=16)
def _vsa_order(grid, size, block, device):
    t, h, w = grid
    video = t * h * w
    if min(grid) < 1 or video > size:
        raise ValueError("grid_thw must describe the video prefix of each sample")
    # Prefer compact THW tiles. Boundary tiles share physical blocks without padding.
    dt = min(t, max(1, round(block ** (1 / 3))))
    dh = min(h, max(1, round(math.sqrt(block / dt))))
    dw = min(w, max(1, block // (dt * dh)))
    ids = torch.arange(video, device=device)
    tile = ((ids // (h * w) // dt) * math.ceil(h / dh) + ids // w % h // dh)
    tile = tile * math.ceil(w / dw) + ids % w // dw
    order = torch.cat((tile.argsort(stable=True), torch.arange(video, size, device=device)))
    return order, order.argsort()


@torch.no_grad()
def _vsa_blocks(q, k, video, block, density):
    size = q.size(2)
    n = math.ceil(size / block)
    m = math.ceil(video / block)

    def pool(x):
        x = F.pad(x[:, :, :video].float(), (0, 0, 0, m * block - video))
        sums = x.unflatten(2, (m, block)).sum(3)
        lengths = (video - torch.arange(m, device=x.device) * block).clamp_max(block)
        return sums / lengths[:, None]

    scores = pool(q) @ pool(k).transpose(-1, -2)
    scores.diagonal(dim1=-2, dim2=-1).fill_(float("inf"))
    ids = scores.topk(math.ceil(m * density), dim=-1).indices
    allowed = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, ids, True)
    if video < size:
        # Keep the entire mixed boundary block global so text is never pruned.
        count = video // block
        allowed = F.pad(allowed[..., :count, :count], (0, n - count, 0, n - count), value=True)
    return allowed


def _vsa_mask(allowed, block, size):
    from torch.nn.attention.flex_attention import BlockMask

    lengths = allowed.sum(-1, dtype=torch.int32)
    indices = allowed.int().argsort(dim=-1, descending=True, stable=True).int()
    return BlockMask.from_kv_blocks(lengths, indices, BLOCK_SIZE=block, seq_lengths=(size, size))


@lru_cache(maxsize=1)
def _vsa_mask_supported():
    import inspect

    try:
        from torch.nn.attention.flex_attention import BlockMask
    except ImportError:
        return False
    return (hasattr(BlockMask, "from_kv_blocks")
            and "seq_lengths" in inspect.signature(BlockMask.from_kv_blocks).parameters)


@lru_cache(maxsize=16)
def _compiled_vsa(device, dtype, shape, block):
    if not _vsa_mask_supported():
        return None
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


def _vsa_attention(q, k, v, grid, policy, mask, use_triton):
    size, block = q.size(2), policy.block_size
    order, inverse = _vsa_order(grid, size, block, q.device)
    q, k, v = (x.index_select(2, order) for x in (q, k, v))
    allowed = _vsa_blocks(q, k, math.prod(grid), block, policy.density)
    if (q.is_cuda and mask is None and use_triton is not False and block == 128
            and q.dtype in (torch.float16, torch.bfloat16) and q.size(-1) in (32, 64, 128)):
        attention = _compiled_vsa(q.device, q.dtype, tuple(q.shape), block)
        if attention is not None:
            layout = _vsa_mask(allowed, block, size)
            return attention(q, k, v, block_mask=layout).index_select(2, inverse)
    # Bound reference mask storage to one query tile, including on masked CUDA inputs.
    if mask is not None:
        mask = mask.index_select(-1, order)
        if mask.size(-2) > 1:
            mask = mask.index_select(-2, order)
    chunks = []
    for i in range(0, size, block):
        keep = allowed[:, :, i // block, None].repeat_interleave(block, -1)[..., :size]
        if mask is not None:
            extra = mask if mask.size(-2) == 1 else mask[..., i:i + block, :]
            keep = keep & extra if extra.dtype == torch.bool else torch.where(keep, extra, -torch.inf)
        chunks.append(F.scaled_dot_product_attention(q[:, :, i:i + block], k, v, keep))
    return torch.cat(chunks, 2).index_select(2, inverse)
