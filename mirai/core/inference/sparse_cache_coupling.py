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
class _Mask:
    metadata: tuple
    indices: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    blocks: tuple[_Block, ...]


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
        key_blocks = tuple(block.detach().clone() for block in k_indices.split(policy.block_size))
        for q_block in q_indices.split(policy.block_size):
            chosen = []
            for head in range(query.shape[1]):
                kv_head = head // (query.shape[1] // key.shape[1])
                q = query.index_select(0, q_block)[:, head].float()
                k = key.index_select(0, k_indices)[:, kv_head].float()
                probabilities = torch.softmax(q @ k.T * (query.shape[-1] ** -0.5), dim=-1)
                if not bool(torch.isfinite(probabilities).all()):
                    raise ValueError("Sparse-cache dense attention probabilities must be finite.")
                masses = torch.stack([part.sum() for part in probabilities.split(
                    [int(block.numel()) for block in key_blocks], dim=-1)])
                masses = masses / masses.sum()
                order = torch.argsort(masses, descending=True, stable=True)
                count = min(len(key_blocks), int(torch.searchsorted(
                    masses[order].cumsum(0), masses.new_tensor(policy.mass)).item()) + 1)
                chosen.append(tuple(int(index) for index in order[:count].tolist()))
            blocks.append(_Block(q_block.detach().clone(), key_blocks, tuple(chosen)))
    saved = tuple((q.detach().clone(), k.detach().clone()) for q, k in indices)
    return _Mask(metadata, saved, tuple(blocks))


def _sparse_attention(query, key, value, mask, backend):
    output = torch.empty_like(query)
    for block in mask.blocks:
        for head, selected in enumerate(block.selected):
            keys = torch.cat([block.keys[index] for index in selected])
            kv_head = head // (query.shape[1] // key.shape[1])
            result = dispatch_attention(query[block.queries, head:head + 1].unsqueeze(0),
                                        key[keys, kv_head:kv_head + 1].unsqueeze(0),
                                        value[keys, kv_head:kv_head + 1].unsqueeze(0),
                                        backend=backend).squeeze(0).squeeze(1)
            output[block.queries, head] = result
    return output
