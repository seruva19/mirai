"""Per-clip LoSA masks and RECAP prediction refinement.

LoSA: https://arxiv.org/abs/2608.12032
RECAP: https://arxiv.org/abs/2610.26244
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Callable

import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.basa_attention import BasaLayout


@dataclass(frozen=True)
class SparseCachePolicy:
    mode: str = "off"
    mass: float = 0.99
    block_size: int = 128
    max_age: int = 2
    drift_threshold: float = 0.1
    residual_decay: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in {"off", "losa", "recap"}:
            raise ValueError("sparse_cache_coupling must be 'off', 'losa', or 'recap'.")
        if type(self.mass) not in {int, float} or not math.isfinite(self.mass) or not 0 < self.mass <= 1:
            raise ValueError("sparse_cache_mass must be in (0, 1].")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("sparse_cache_block_size must be a positive integer.")
        if type(self.max_age) is not int or self.max_age < 1:
            raise ValueError("sparse_cache_max_age must be a positive integer.")
        if (type(self.drift_threshold) not in {int, float} or not math.isfinite(self.drift_threshold)
                or self.drift_threshold < 0):
            raise ValueError("sparse_cache_drift_threshold must be finite and nonnegative.")
        if (type(self.residual_decay) not in {int, float} or not math.isfinite(self.residual_decay)
                or not 0 <= self.residual_decay <= 1):
            raise ValueError("sparse_cache_residual_decay must be in [0, 1].")

    def state_dict(self) -> dict:
        """Export policy only; clip masks and predictions are never persisted."""
        return {"version": 1, "policy": asdict(self)}

    @classmethod
    def from_state_dict(cls, state: dict) -> SparseCachePolicy:
        if (not isinstance(state, dict) or set(state) != {"version", "policy"}
                or type(state["version"]) is not int or state["version"] != 1):
            raise ValueError("Unsupported sparse-cache policy state.")
        fields = {"mode", "mass", "block_size", "max_age", "drift_threshold", "residual_decay"}
        if not isinstance(state["policy"], dict) or set(state["policy"]) != fields:
            raise ValueError("Invalid sparse-cache policy state.")
        return cls(**state["policy"])


@dataclass(frozen=True)
class _Block:
    queries: torch.Tensor
    keys: tuple[torch.Tensor, ...]
    selected: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class _Bucket:
    query_length: int
    key_length: int
    rows: torch.Tensor
    selected: torch.Tensor


@dataclass(frozen=True)
class _Mask:
    metadata: tuple
    indices: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    selections: tuple[tuple[_Bucket, ...], ...]
    block_size: int

    @property
    def blocks(self) -> tuple[_Block, ...]:
        """Materialize the per-head diagnostic view only on explicit inspection."""
        blocks = []
        for (q, k), plan in zip(self.indices, self.selections, strict=True):
            keys = k.split(self.block_size)
            choices = {}
            for bucket in plan:
                choices.update(zip(bucket.rows.tolist(), bucket.selected.tolist(), strict=True))
            queries = q.split(self.block_size)
            heads = len(choices) // len(queries)
            for i, rows in enumerate(queries):
                selected = tuple(tuple(choices[i * heads + h]) for h in range(heads))
                blocks.append(_Block(rows, keys, selected))
        return tuple(blocks)


@dataclass
class _Branch:
    masks: dict[int, _Mask] = field(default_factory=dict)
    statistics: dict[int, torch.Tensor] = field(default_factory=dict)
    residual: torch.Tensor | None = None
    age: int = 0
    anchored: bool = False


class SparseCacheCoupling:
    """Own masks and residuals for one serialized denoise run, never a checkpoint."""

    def __init__(self, policy: SparseCachePolicy) -> None:
        if policy.mode == "off":
            raise ValueError("An inactive sparse-cache policy must not create runtime state.")
        self.policy = policy
        self.reset()

    def reset(self) -> None:
        self._branches: dict[str, _Branch] = {}
        self._branch: str | None = None
        self._phase: str | None = None
        self._observed: dict[int, torch.Tensor] = {}

    def __getstate__(self):
        raise TypeError("Sparse-cache clip state is transient and cannot be serialized.")

    @property
    def exact_dense(self) -> bool:
        return self.policy.mass == 1.0

    def tick(self) -> None:
        for state in self._branches.values():
            if state.anchored:
                state.age += 1

    def needs_anchor(self, branch: str) -> bool:
        state = self._branches.get(branch)
        return state is None or not state.anchored or (
            self.policy.mode == "recap" and state.age >= self.policy.max_age
        )

    def _begin(self, branch: str, phase: str) -> _Branch:
        if branch not in {"cond", "uncond"}:
            raise ValueError("Sparse-cache branch must be cond or uncond.")
        self._branch, self._phase, self._observed = branch, phase, {}
        state = self._branches.setdefault(branch, _Branch())
        if phase == "anchor":
            state.masks.clear()
        return state

    def predict(self, branch: str, forward: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Run one branch; a requested refresh cannot return an old prediction."""
        if self.exact_dense:
            return forward()
        state = self._branches.setdefault(branch, _Branch())
        if self.needs_anchor(branch):
            return self._anchor(branch, forward)
        self._begin(branch, "sparse")
        sparse = forward()
        self._validate_observations(state)
        if self.policy.mode == "losa":
            return sparse
        drift = torch.stack([
            (self._observed[layer] - reference).abs() / reference.abs().clamp_min(1e-6)
            for layer, reference in state.statistics.items()
        ]).amax()
        if bool(drift > self.policy.drift_threshold):
            return self._anchor(branch, forward)
        if (state.residual is None or state.residual.shape != sparse.shape
                or state.residual.dtype != sparse.dtype or state.residual.device != sparse.device):
            raise ValueError("RECAP residual does not match the current prediction.")
        return sparse + state.residual * (self.policy.residual_decay ** state.age)

    def _anchor(self, branch: str, forward: Callable[[], torch.Tensor]) -> torch.Tensor:
        state = self._begin(branch, "anchor")
        dense = forward()
        if not state.masks:
            raise ValueError("Sparse-cache provider did not execute its attention capability.")
        if self.policy.mode == "recap":
            self._begin(branch, "sparse")
            sparse = forward()
            self._validate_observations(state)
            if sparse.shape != dense.shape or sparse.dtype != dense.dtype or sparse.device != dense.device:
                raise ValueError("RECAP anchor predictions have incompatible lineage.")
            state.residual = (dense - sparse).detach().clone()
            state.statistics = {layer: value.detach().clone() for layer, value in self._observed.items()}
        state.anchored = True
        state.age = 0
        return dense

    def _validate_observations(self, state: _Branch) -> None:
        if not self._observed or self._observed.keys() != state.masks.keys():
            raise ValueError("Sparse-cache attention layers changed during the denoise run.")
        if state.statistics and self._observed.keys() != state.statistics.keys():
            raise ValueError("RECAP statistics changed during the denoise run.")
        if any(not bool(torch.isfinite(value)) for value in self._observed.values()):
            raise ValueError("Sparse-cache attention statistics must be finite.")

    def attention(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                  layout: BasaLayout, layer: int, backend: str) -> torch.Tensor | None:
        if self._branch is None or self._phase not in {"anchor", "sparse"}:
            raise RuntimeError("Sparse attention must execute within an active CFG branch.")
        if (query.ndim != 3 or key.ndim != 3 or key.shape != value.shape
                or query.shape[0] != layout.tokens or key.shape[0] != layout.tokens
                or query.shape[-1] != key.shape[-1] or not key.shape[1]
                or not query.shape[1] or query.shape[1] % key.shape[1]):
            raise ValueError("Sparse-cache attention requires compatible packed self-attention tensors.")
        state = self._branches[self._branch]
        if layer in self._observed:
            raise ValueError("A sparse-cache attention layer executed more than once in a branch.")
        indices = tuple((torch.cat((sample.video, sample.global_queries)),
                         torch.cat((sample.video, sample.global_keys))) for sample in layout.samples)
        metadata = (tuple(query.shape), tuple(key.shape), query.dtype, key.dtype, value.dtype,
                    query.device, key.device, value.device, backend)
        if self._phase == "anchor":
            mask = _select_mask(query, key, indices, metadata, self.policy)
            state.masks[layer] = mask
            self._observed[layer] = query.new_zeros((), dtype=torch.float32)
            return None
        else:
            mask = state.masks.get(layer)
            if (mask is None or mask.metadata != metadata or len(mask.indices) != len(indices)
                    or any(not torch.equal(a, c) or not torch.equal(b, d)
                           for (a, b), (c, d) in zip(mask.indices, indices))):
                raise ValueError("Sparse-cache attention layout or tensor lineage changed.")
            result = _sparse_attention(query, key, value, mask, backend)
        self._observed[layer] = result.detach().float().abs().mean()
        return result


def _select_mask(query, key, indices, metadata, policy):
    all_queries = torch.cat([q for q, _ in indices]) if indices else query.new_empty((0,), dtype=torch.long)
    if (all_queries.numel() != query.shape[0] or torch.unique(all_queries).numel() != query.shape[0]
            or bool((all_queries < 0).any()) or bool((all_queries >= query.shape[0]).any())):
        raise ValueError("Sparse-cache layout must partition all queries exactly once.")
    blocks = []
    for q_indices, k_indices in indices:
        if (not k_indices.numel() or torch.unique(k_indices).numel() != k_indices.numel()
                or bool((k_indices < 0).any()) or bool((k_indices >= key.shape[0]).any())
                or not bool(torch.isin(k_indices, q_indices).all())):
            raise ValueError("Sparse-cache keys must be distinct legal keys from their sample.")
        blocks.append(_select_sample(query, key, q_indices, k_indices, policy))
    saved = tuple((q.detach().clone(), k.detach().clone()) for q, k in indices)
    return _Mask(metadata, saved, tuple(blocks), policy.block_size)


# Bound temporary scores and expanded KV rows independently of clip length.
_TILE_ELEMENTS = 16 * 1024 * 1024


@torch.no_grad()
def _select_sample(query, key, queries, keys, policy):
    size = policy.block_size
    heads, width = query.shape[1:]
    group = heads // key.shape[1]
    rows = torch.arange(math.ceil(len(queries) / size) * heads, device=query.device)
    offsets = torch.arange(min(size, len(queries)), device=query.device)
    tile = max(1, _TILE_ELEMENTS // (len(keys) * max(len(offsets), width)))
    orders, lengths = [], []
    finite = []
    for batch in rows.split(tile):
        positions = (batch // heads)[:, None] * size + offsets
        head = batch % heads
        q = query[queries[positions.clamp_max(len(queries) - 1)], head[:, None]].float()
        k = key[keys[None, :], (head // group)[:, None]].float()
        scores = torch.bmm(q, k.transpose(1, 2)) * (width ** -0.5)
        probs = scores.softmax(-1).masked_fill_((positions >= len(queries)).unsqueeze(-1), 0)
        if len(keys) % size and len(keys) > size:
            probs = torch.nn.functional.pad(probs, (0, -len(keys) % size))
        mass = probs.unflatten(-1, (-1, min(size, len(keys)))).sum((1, 3))
        finite.append(torch.isfinite(mass).all())
        mass = mass / mass.sum(-1, keepdim=True)
        order = mass.argsort(dim=-1, descending=True, stable=True)
        cumulative = mass.gather(1, order).cumsum(-1)
        counts = ((cumulative < policy.mass).sum(-1) + 1).clamp_max(order.size(1))
        # A partial last KV block can occur anywhere in the retained prefix.
        padding = -len(keys) % size
        length = counts * size
        if padding:
            tail_rank = (order == order.size(1) - 1).long().argmax(-1)
            length = length - padding * (tail_rank < counts)
        lengths.append(length)
        orders.append(order.int())
    if not bool(torch.stack(finite).all()):
        raise ValueError("Sparse-cache dense attention probabilities must be finite.")

    # Group exact sequence lengths so even mask-free backends see only legal tokens.
    q_lengths = (len(queries) - (rows // heads) * size).clamp_max(size)
    stride = len(keys) + 1
    codes, rows = (q_lengths * stride + torch.cat(lengths)).sort()
    unique, frequencies = codes.unique_consecutive(return_counts=True)
    order = torch.cat(orders)
    buckets = []
    start = 0
    for code, count in torch.stack((unique, frequencies), 1).tolist():
        q_len, k_len = divmod(code, stride)
        batch = rows[start:start + count]
        selected = order[:, :math.ceil(k_len / size)].index_select(0, batch)
        buckets.append(_Bucket(q_len, k_len, batch, selected))
        start += count
    return tuple(buckets)


def _sparse_attention(query, key, value, mask, backend):
    heads, width = query.shape[1:]
    output = torch.empty_like(query)
    group = heads // key.shape[1]
    size = mask.block_size
    for (queries, keys), plan in zip(mask.indices, mask.selections, strict=True):
        for bucket in plan:
            length = bucket.key_length
            tile = max(1, _TILE_ELEMENTS // (max(length, bucket.query_length) * width))
            columns = torch.arange(length, device=query.device)
            offsets = torch.arange(bucket.query_length, device=query.device)
            for start in range(0, len(bucket.rows), tile):
                batch = bucket.rows[start:start + tile]
                head = batch % heads
                q_ids = queries[(batch // heads)[:, None] * size + offsets]
                order = bucket.selected[start:start + tile].long()
                slots = columns.expand(len(batch), -1)
                padding = -length % size
                if padding:
                    # Skip the missing tokens without moving the short block out of mass order.
                    tail = (order == (len(keys) - 1) // size).long().argmax(-1, keepdim=True)
                    slots = slots + padding * (slots >= (tail + 1) * size - padding)
                k_ids = keys[order.gather(1, slots // size) * size + slots % size]
                kv = (head // group)[:, None]
                result = dispatch_attention(
                    query[q_ids, head[:, None]].unsqueeze(2),
                    key[k_ids, kv].unsqueeze(2), value[k_ids, kv].unsqueeze(2), backend=backend,
                ).squeeze(2)
                output[q_ids, head[:, None]] = result
    return output
