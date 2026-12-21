"""Cache-aware routing primitives and their explicit state boundaries.

MaskCoFT's sampled straight-through mask and evaluation prior follow
https://arxiv.org/abs/2609.34077. The cache coverage objectives follow
https://arxiv.org/abs/2609.04895. The cache-resident, reuse-weighted logit
bonus follows https://arxiv.org/abs/2611.20119; route pruning and the paper's
learned cache replacement policy are not implied by this selection primitive.

These primitives do not acquire, evict, or load cache entries. A provider must
capture availability before routing, execute the chosen experts, and make any
cache-policy decision only after execution, using the same cache generation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import uuid

import torch
import torch.nn as nn
import torch.nn.functional as F


PhysicalKey = tuple[str, int, str]


@dataclass(frozen=True)
class ReadySurrogatePolicy:
    """Redirect whole unavailable groups with a per-token routed mass ceiling."""

    max_mass: float
    minimum_cosine: float

    def __post_init__(self):
        if (any(type(n) not in (int, float) for n in (self.max_mass, self.minimum_cosine))
                or not 0 < self.max_mass <= 1 or not 0 <= self.minimum_cosine <= 1):
            raise ValueError("inference_ready_surrogate requires mass in (0,1] and cosine in [0,1].")

    def substitute(self, gate, available, probs, ids):
        if (not torch.is_inference_mode_enabled() or gate.ndim != 3 or ids.ndim != 3
                or gate.shape[:2] != available.shape or gate.shape[0] != ids.shape[0]
                or available.dtype != torch.bool or probs.shape != ids.shape):
            raise ValueError("Ready substitution requires compatible inference gates and routes.")
        heads, experts = available.shape
        with torch.autocast(ids.device.type, enabled=False):
            gate = gate.float()
            unit = torch.nn.functional.normalize(gate, dim=-1)
            valid = gate.norm(dim=-1) > 0
            scores = torch.bmm(unit, unit.transpose(1, 2))
            similarity, nearest = scores.masked_fill(~(available & valid)[:, None], -torch.inf).max(-1)
            eligible = ~available & valid & (similarity >= self.minimum_cosine)
            flat = ids.flatten(1).long()
            candidate = eligible.gather(1, flat).view_as(ids)
            mass = probs.float().abs()
            # Spend the per-token budget on the lightest eligible slots first.
            ordered, order = mass.masked_fill(~candidate, torch.inf).sort(stable=True)
            within = ordered.cumsum(-1) <= self.max_mass * mass.sum(-1, keepdim=True)
            allowed = torch.zeros_like(candidate).scatter_(-1, order, within) & candidate
            # Keep a group unchanged if even one protected token still needs it.
            counts = torch.zeros_like(nearest).scatter_add_(1, flat, torch.ones_like(flat))
            moved = torch.zeros_like(nearest).scatter_add_(1, flat, allowed.flatten(1).long())
            replace = (counts == moved) & (counts > 0)
            metrics = torch.stack((counts.masked_fill(~replace, 0).sum(), replace.sum()))
            mapping = torch.where(replace, nearest, torch.arange(experts, device=ids.device))
            return mapping.gather(1, flat).view_as(ids).to(ids.dtype), metrics


@dataclass(frozen=True)
class ExpertCacheLayout:
    """Map each logical router expert to its physical projections."""

    namespace: str
    projections: tuple[str, ...]
    logical_to_physical: tuple[int | None, ...]

    def __post_init__(self) -> None:
        if not self.namespace or not self.projections or not self.logical_to_physical:
            raise ValueError("An expert cache layout requires a namespace, projections and experts.")
        if (len(set(self.projections)) != len(self.projections)
                or any(not isinstance(p, str) or not p for p in self.projections)):
            raise ValueError("Projection names must be nonempty and unique.")
        if any(value is not None and (type(value) is not int or value < 0)
               for value in self.logical_to_physical):
            raise ValueError("Logical experts must map to nonnegative physical ids or None.")

    def keys(self, physical: int, device: str) -> tuple[PhysicalKey, ...]:
        return tuple((f"{self.namespace}:{projection}", physical, device)
                     for projection in self.projections)


@dataclass(frozen=True)
class CacheAvailability:
    generation: int
    ready_keys: frozenset[PhysicalKey]
    device: str
    layout: ExpertCacheLayout

    def logical_residency(self) -> tuple[bool, ...]:
        return tuple(
            physical is not None and all(
                key in self.ready_keys for key in self.layout.keys(physical, self.device)
            )
            for physical in self.layout.logical_to_physical
        )


def capture_cache_availability(cache: Any, layout: ExpertCacheLayout, device: Any) -> CacheAvailability:
    """Capture ready entries without updating recency or waiting for transfers."""
    generation, ready = cache.availability_snapshot()
    if type(generation) is not int or generation < 0 or not isinstance(ready, frozenset):
        raise ValueError("Invalid expert cache availability snapshot.")
    return CacheAvailability(generation, ready, str(device), layout)


def require_same_generation(before: CacheAvailability, after: CacheAvailability) -> None:
    if (before.generation != after.generation or before.device != after.device
            or before.layout != after.layout):
        raise ValueError("Expert cache generation or layout changed across the route.")


@dataclass(frozen=True)
class ResidentFirstRouterPolicy:
    """Deterministic inference-only resident-first route substitution without wall-clock timing."""

    max_dropped_mass: float
    min_score_ratio: float = 0.0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if (
            any(type(v) not in (int, float) for v in (self.max_dropped_mass, self.min_score_ratio, self.eps))
            or not math.isfinite(float(self.max_dropped_mass))
            or not 0.0 <= float(self.max_dropped_mass) <= 1.0
            or not math.isfinite(float(self.min_score_ratio))
            or not 0.0 <= float(self.min_score_ratio) <= 1.0
            or not math.isfinite(float(self.eps))
            or float(self.eps) <= 0.0
        ):
            raise ValueError(
                "ResidentFirstRouterPolicy requires finite max_dropped_mass and min_score_ratio in [0, 1]."
            )

    def substitute(
        self,
        scores: torch.Tensor,
        native_indices: torch.Tensor,
        native_weights: torch.Tensor,
        availability: CacheAvailability,
        *,
        after_availability: CacheAvailability | None = None,
    ) -> tuple[CacheAwareRoutes, dict[str, float]]:
        """Replace evicted low-weight native slots with resident candidates within strict bounds."""
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("ResidentFirstRouterPolicy is inference-only and requires inference_mode.")
        if after_availability is not None:
            require_same_generation(availability, after_availability)
        if scores.ndim != 2 or native_indices.ndim != 2 or native_weights.shape != native_indices.shape:
            raise ValueError("Resident-first routing expects [tokens, experts] scores and [tokens, top_k] routes.")
        if scores.shape[0] != native_indices.shape[0]:
            raise ValueError("Scores and native routes must have matching token counts.")
        if native_indices.dtype not in {torch.int32, torch.int64}:
            raise ValueError("Native route indices must be integer tensors.")
        residency = availability.logical_residency()
        tokens, num_experts = scores.shape
        if len(residency) != num_experts:
            raise ValueError("CacheAvailability layout expert count does not match router score width.")
        top_k = native_indices.shape[1]
        if (
            tokens == 0
            or top_k == 0
            or float(self.max_dropped_mass) == 0.0
            or not any(residency)
            or not bool(torch.isfinite(scores).all())
            or not bool(torch.isfinite(native_weights).all())
        ):
            metrics = {
                "evicted_extents_saved": 0.0,
                "dropped_mass_p95": 0.0,
                "route_kl_div": 0.0,
                "jaccard_overlap": 1.0,
            }
            return CacheAwareRoutes(native_indices.clone(), native_weights.clone()), metrics

        resident_mask = torch.tensor(residency, dtype=torch.bool, device="cpu")
        scores_cpu = scores.detach().cpu().tolist()
        idx_cpu = native_indices.detach().long().cpu().tolist()
        w_cpu = native_weights.detach().cpu().tolist()

        out_indices = [list(row) for row in idx_cpu]
        out_weights = [list(row) for row in w_cpu]
        evicted_saved = 0
        dropped_masses: list[float] = []
        jaccards: list[float] = []
        kls: list[float] = []
        eps = float(self.eps)

        for t in range(tokens):
            native_row = idx_cpu[t]
            w_row = w_cpu[t]
            s_row = scores_cpu[t]
            total_mass = sum(max(0.0, float(v)) for v in w_row)
            if total_mass <= 0.0 or not math.isfinite(total_mass):
                dropped_masses.append(0.0)
                jaccards.append(1.0)
                kls.append(0.0)
                continue
            selected = set(native_row)
            evicted_slots = [
                slot for slot, e in enumerate(native_row) if not bool(resident_mask[e])
            ]
            # Process lowest native weight first; break ties by descending expert index.
            evicted_slots.sort(key=lambda slot: (float(w_row[slot]), -int(native_row[slot])))
            dropped_mass = 0.0
            for slot in evicted_slots:
                j = int(native_row[slot])
                slot_mass = max(0.0, float(w_row[slot])) / total_mass
                if dropped_mass + slot_mass > float(self.max_dropped_mass):
                    continue
                evicted_score = float(s_row[j])
                floor = float(self.min_score_ratio) * evicted_score
                best_e: int | None = None
                best_score = -math.inf
                for e in range(num_experts):
                    if not bool(resident_mask[e]) or e in selected:
                        continue
                    cand_score = float(s_row[e])
                    if not math.isfinite(cand_score) or cand_score < floor:
                        continue
                    # Deterministic lowest-index tie-break.
                    if cand_score > best_score:
                        best_score = cand_score
                        best_e = e
                if best_e is None:
                    continue
                selected.remove(j)
                selected.add(best_e)
                out_indices[t][slot] = best_e
                dropped_mass += slot_mass
                evicted_saved += 1
            row_sum = sum(out_weights[t])
            if row_sum != 0.0 and math.isfinite(row_sum):
                scale = sum(w_row) / row_sum
                out_weights[t] = [v * scale for v in out_weights[t]]
            else:
                out_indices[t] = list(native_row)
                out_weights[t] = list(w_row)
                dropped_mass = 0.0
            dropped_masses.append(dropped_mass)
            nat_set = set(native_row)
            mod_set = set(out_indices[t])
            union = len(nat_set | mod_set)
            jaccards.append(len(nat_set & mod_set) / union if union else 1.0)
            # Smoothed finite KL divergence over the union support.
            support = sorted(nat_set | mod_set)
            p_raw = {e: 0.0 for e in support}
            q_raw = {e: 0.0 for e in support}
            for e, w in zip(native_row, w_row, strict=True):
                p_raw[e] += max(0.0, float(w))
            for e, w in zip(out_indices[t], out_weights[t], strict=True):
                q_raw[e] += max(0.0, float(w))
            p_tot = sum(p_raw[e] + eps for e in support)
            q_tot = sum(q_raw[e] + eps for e in support)
            kl = 0.0
            for e in support:
                p = (p_raw[e] + eps) / p_tot
                q = (q_raw[e] + eps) / q_tot
                kl += p * math.log(p / q)
            kls.append(max(0.0, kl))

        dropped_sorted = sorted(dropped_masses)
        p95_idx = min(len(dropped_sorted) - 1, int(math.ceil(0.95 * len(dropped_sorted))) - 1)
        metrics = {
            "evicted_extents_saved": float(evicted_saved),
            "dropped_mass_p95": float(dropped_sorted[p95_idx]),
            "route_kl_div": float(sum(kls) / len(kls)),
            "jaccard_overlap": float(sum(jaccards) / len(jaccards)),
        }
        res_indices = torch.tensor(out_indices, dtype=native_indices.dtype, device=native_indices.device)
        res_weights = torch.tensor(out_weights, dtype=native_weights.dtype, device=native_weights.device)
        return CacheAwareRoutes(res_indices, res_weights), metrics


@dataclass(frozen=True)
class CacheAwareRoutes:
    indices: torch.Tensor
    weights: torch.Tensor

    @property
    def top_indices(self) -> torch.Tensor:
        return self.indices

    @property
    def top_weights(self) -> torch.Tensor:
        return self.weights


def _stable_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]


def _gather_weights(scores: torch.Tensor, indices: torch.Tensor, *,
                    normalize: bool, route_scale: float) -> torch.Tensor:
    result = scores.gather(-1, indices)
    if normalize:
        result = result / result.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return result * route_scale


class MaskCoFT(nn.Module):
    """One learned concentration mask shared by the tokens in a batch."""

    def __init__(self, num_experts: int, working_set: int, *, device: Any = None) -> None:
        super().__init__()
        if type(num_experts) is not int or type(working_set) is not int or not 1 <= working_set <= num_experts:
            raise ValueError("working_set must be in [1, num_experts].")
        self.num_experts = num_experts
        self.working_set = working_set
        self.mask_logits = nn.Parameter(torch.zeros(num_experts, device=device, dtype=torch.float32))
        self.register_buffer("fixed_mask", torch.zeros(num_experts, device=device, dtype=torch.bool))
        self.register_buffer("mask_is_fixed", torch.tensor(False, device=device))
        self.observed_training = False

    def fix_mask(self, indices: Sequence[int]) -> None:
        ids = tuple(indices)
        if (len(ids) != self.working_set or len(set(ids)) != len(ids)
                or any(type(i) is not int or not 0 <= i < self.num_experts for i in ids)):
            raise ValueError("A fixed mask requires working_set distinct expert ids.")
        with torch.no_grad():
            self.fixed_mask.zero_()
            self.fixed_mask[list(ids)] = True
            self.mask_is_fixed.fill_(True)
        self.mask_logits.requires_grad_(False)

    def select(self, probabilities: torch.Tensor, *, top_k: int, training: bool,
               normalize: bool, route_scale: float = 1.0,
               generator: torch.Generator | None = None) -> CacheAwareRoutes:
        if probabilities.ndim != 2 or probabilities.shape[-1] != self.num_experts:
            raise ValueError("MaskCoFT requires [tokens, experts] probabilities.")
        if type(top_k) is not int or not 1 <= top_k <= self.working_set:
            raise ValueError("top_k must fit in the concentration set.")
        if training and normalize and top_k == 1 and not bool(self.mask_is_fixed):
            raise ValueError("Normalized top-1 cancels the MaskCoFT search gradient.")
        if not math.isfinite(float(route_scale)):
            raise ValueError("route_scale must be finite.")
        prior = self.mask_logits.float().softmax(dim=-1)
        if training:
            if bool(self.mask_is_fixed):
                hard = self.fixed_mask.to(dtype=probabilities.dtype)
                mask = hard
            else:
                ids = torch.multinomial(prior, self.working_set, replacement=False, generator=generator)
                hard = torch.zeros_like(prior).scatter_(0, ids, 1.0)
                mask = hard + (prior - prior.detach())
            choice = probabilities.float().masked_fill(~hard.bool(), -torch.inf)
            indices = _stable_topk(choice, top_k)
            weights = _gather_weights(probabilities.float() * mask, indices,
                                      normalize=normalize, route_scale=float(route_scale))
        else:
            if bool(self.mask_is_fixed):
                choice = probabilities.float().masked_fill(~self.fixed_mask.bool(), -torch.inf)
                indices = _stable_topk(choice, top_k)
            else:
                indices = _stable_topk(probabilities.float() * prior, top_k)
            weights = _gather_weights(probabilities.float(), indices,
                                      normalize=normalize, route_scale=float(route_scale))
        return CacheAwareRoutes(indices, weights.to(probabilities.dtype))


class TemporalCacheRouter(nn.Module):
    """Auxiliary router for teacher-forced same-sequence coverage."""

    def __init__(self, native_weight: torch.Tensor, *, capacity: int | None = None,
                 temperature: float = 0.1, loss_weight: float = 1.0) -> None:
        super().__init__()
        if native_weight.ndim != 2 or not native_weight.is_floating_point():
            raise ValueError("Native router weight must be floating [experts, hidden].")
        capacity = int(native_weight.shape[0]) if capacity is None else capacity
        if (type(capacity) is not int or not 1 <= capacity <= native_weight.shape[0]
                or not math.isfinite(float(temperature)) or temperature <= 0
                or not math.isfinite(float(loss_weight)) or loss_weight < 0):
            raise ValueError("Coverage capacity, temperature or weight is invalid.")
        self.capacity = capacity
        self.temperature = float(temperature)
        self.loss_weight = float(loss_weight)
        self.weight = nn.Parameter(native_weight.detach().float().clone())

    def packed_coverage_loss(self, tokens: torch.Tensor, native_logits: torch.Tensor,
                             predecessors: torch.Tensor,
                             successors: torch.Tensor) -> torch.Tensor:
        """Use explicit token offsets for same-sample video successor pairs."""
        if (tokens.ndim != 2 or native_logits.ndim != 2
                or tokens.shape[0] != native_logits.shape[0]
                or tokens.shape[1] != self.weight.shape[1]
                or native_logits.shape[1] != self.weight.shape[0]
                or predecessors.ndim != 1 or successors.shape != predecessors.shape
                or predecessors.dtype != torch.long or successors.dtype != torch.long
                or predecessors.device != tokens.device or successors.device != tokens.device
                or native_logits.device != tokens.device):
            raise ValueError("Packed coverage tensors and pair offsets do not match.")
        zero = tokens.float().sum() * 0.0 + native_logits.float().sum() * 0.0 + self.weight.sum() * 0.0
        if self.loss_weight == 0.0 or predecessors.numel() == 0:
            return zero
        with torch.amp.autocast(tokens.device.type, enabled=False):
            previous = native_logits.index_select(0, predecessors).float().softmax(dim=-1)
            following = native_logits.index_select(0, successors).float().softmax(dim=-1)
            temporal = F.linear(tokens.index_select(0, predecessors).float(), self.weight.float()).softmax(dim=-1)
            priority = previous + temporal
            threshold = torch.sort(priority, dim=-1, descending=True, stable=True).values[
                ..., self.capacity - 1:self.capacity
            ]
            membership = torch.sigmoid((priority - threshold) / self.temperature)
            return (following * (1.0 - membership)).sum(dim=-1).mean() * self.loss_weight

    def coverage_loss(self, tokens: torch.Tensor, native_logits: torch.Tensor, *,
                      valid: torch.Tensor, capacity: int, temperature: float,
                      weight: float = 1.0) -> torch.Tensor:
        """Mean soft top-B miss mass over valid same-sample successor pairs."""
        if tokens.ndim != 3 or native_logits.ndim != 3 or valid.ndim != 2:
            raise ValueError("Coverage requires [batch, time, hidden/experts] and [batch, time] validity.")
        if (tokens.shape[:2] != native_logits.shape[:2] or tokens.shape[:2] != valid.shape
                or tokens.shape[-1] != self.weight.shape[-1]
                or native_logits.shape[-1] != self.weight.shape[0] or valid.dtype != torch.bool):
            raise ValueError("Coverage token, router and validity shapes must match.")
        if (type(capacity) is not int or not 1 <= capacity <= self.weight.shape[0]
                or not math.isfinite(float(temperature)) or temperature <= 0
                or not math.isfinite(float(weight)) or weight < 0):
            raise ValueError("Coverage capacity, temperature or weight is invalid.")
        zero = native_logits.float().sum() * 0.0 + self.weight.sum() * 0.0
        if weight == 0 or tokens.shape[1] < 2:
            return zero
        mask = valid[:, :-1] & valid[:, 1:]
        if not bool(mask.any()):
            return zero
        native = native_logits.float().softmax(dim=-1)
        temporal = F.linear(tokens.float(), self.weight).softmax(dim=-1)
        priority = native[:, :-1] + temporal[:, :-1]
        threshold = torch.sort(priority, dim=-1, descending=True, stable=True).values[..., capacity - 1:capacity]
        membership = torch.sigmoid((priority - threshold) / float(temperature))
        loss = (native[:, 1:] * (1.0 - membership)).sum(dim=-1)
        return loss[mask].mean() * float(weight)


class SpatialCacheRouter(nn.Module):
    """Predict the next MoE layer's expert distribution from this layer's input."""

    def __init__(self, target_weight: torch.Tensor, *, target_layer: str) -> None:
        super().__init__()
        if (target_weight.ndim != 2 or not target_weight.is_floating_point()
                or not isinstance(target_layer, str) or not target_layer):
            raise ValueError("Spatial router requires a target layer and floating router weight.")
        self.target_layer = target_layer
        self.weight = nn.Parameter(target_weight.detach().float().clone())

    def packed_coverage_loss(
        self, temporal: TemporalCacheRouter, target_tokens: torch.Tensor,
        target_logits: torch.Tensor, source_tokens: torch.Tensor,
        predecessors: torch.Tensor, successors: torch.Tensor, *, wrap: bool,
    ) -> torch.Tensor:
        """Train on previous-frame carryover and the causal source-layer state."""
        if (not isinstance(temporal, TemporalCacheRouter)
                or target_tokens.ndim != 2 or target_logits.ndim != 2
                or source_tokens.ndim != 2 or target_tokens.shape[0] != target_logits.shape[0]
                or source_tokens.shape[0] != target_tokens.shape[0]
                or target_tokens.shape[1] != temporal.weight.shape[1]
                or target_logits.shape[1] != temporal.weight.shape[0]
                or source_tokens.shape[1] != self.weight.shape[1]
                or self.weight.shape[0] != target_logits.shape[1]
                or predecessors.ndim != 1 or successors.shape != predecessors.shape
                or predecessors.dtype != torch.long or successors.dtype != torch.long
                or target_logits.device != target_tokens.device
                or source_tokens.device != target_tokens.device
                or predecessors.device != target_tokens.device
                or successors.device != target_tokens.device or type(wrap) is not bool):
            raise ValueError("Spatiotemporal coverage tensors and pair offsets do not match.")
        zero = (target_tokens.float().sum() * 0.0 + target_logits.float().sum() * 0.0
                + source_tokens.float().sum() * 0.0 + temporal.weight.sum() * 0.0
                + self.weight.sum() * 0.0)
        if temporal.loss_weight == 0.0 or predecessors.numel() == 0:
            return zero
        with torch.amp.autocast(target_tokens.device.type, enabled=False):
            previous = target_logits.index_select(0, predecessors).float().softmax(dim=-1)
            following = target_logits.index_select(0, successors).float().softmax(dim=-1)
            temporal_scores = F.linear(
                target_tokens.index_select(0, predecessors).float(), temporal.weight.float()
            ).softmax(dim=-1)
            source_indices = predecessors if wrap else successors
            spatial_scores = F.linear(
                source_tokens.index_select(0, source_indices).float(), self.weight.float()
            ).softmax(dim=-1)
            priority = previous + temporal_scores + spatial_scores
            threshold = torch.sort(priority, dim=-1, descending=True, stable=True).values[
                ..., temporal.capacity - 1:temporal.capacity
            ]
            membership = torch.sigmoid((priority - threshold) / temporal.temperature)
            return (following * (1.0 - membership)).sum(dim=-1).mean() * temporal.loss_weight


TEMPORAL_CACHE_STATE_PREFIX = "cache_aware_joint_aux."
SPATIAL_CACHE_STATE_PREFIX = "cache_aware_joint_spatial."


def _temporal_cache_topology(modules: Mapping[str, TemporalCacheRouter]) -> dict[str, Any]:
    return {
        name: (tuple(module.weight.shape), module.capacity, module.temperature, module.loss_weight)
        for name, module in sorted(modules.items())
    }


def export_temporal_cache_state(root: nn.Module) -> dict[str, Any]:
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, TemporalCacheRouter)}
    if not modules:
        return {}
    result: dict[str, Any] = {
        TEMPORAL_CACHE_STATE_PREFIX + "schema_version": 1,
        TEMPORAL_CACHE_STATE_PREFIX + "topology": _temporal_cache_topology(modules),
    }
    for name, module in sorted(modules.items()):
        result[f"{TEMPORAL_CACHE_STATE_PREFIX}modules.{name}.weight"] = module.weight.detach().cpu().clone()
    return result


def load_temporal_cache_state(root: nn.Module, state: Mapping[str, Any]) -> None:
    supplied = {str(key): value for key, value in state.items()
                if str(key).startswith(TEMPORAL_CACHE_STATE_PREFIX)}
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, TemporalCacheRouter)}
    if not modules:
        if supplied:
            raise ValueError("Adapter contains joint auxiliary state but the feature is disabled.")
        return
    if (supplied.get(TEMPORAL_CACHE_STATE_PREFIX + "schema_version") != 1
            or supplied.get(TEMPORAL_CACHE_STATE_PREFIX + "topology") != _temporal_cache_topology(modules)):
        raise ValueError("Joint auxiliary checkpoint schema or topology does not match the model.")
    expected = {TEMPORAL_CACHE_STATE_PREFIX + "schema_version", TEMPORAL_CACHE_STATE_PREFIX + "topology"}
    for name, module in sorted(modules.items()):
        key = f"{TEMPORAL_CACHE_STATE_PREFIX}modules.{name}.weight"
        value = supplied.get(key)
        if (not isinstance(value, torch.Tensor) or value.shape != module.weight.shape
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Invalid joint auxiliary checkpoint weight for '{name}'.")
        expected.add(key)
    if set(supplied) != expected:
        raise ValueError("Joint auxiliary checkpoint contains unknown keys.")
    with torch.no_grad():
        for name, module in sorted(modules.items()):
            module.weight.copy_(supplied[f"{TEMPORAL_CACHE_STATE_PREFIX}modules.{name}.weight"])


def _spatial_cache_topology(modules: Mapping[str, SpatialCacheRouter]) -> dict[str, Any]:
    return {name: (tuple(module.weight.shape), module.target_layer)
            for name, module in sorted(modules.items())}


def export_spatial_cache_state(root: nn.Module) -> dict[str, Any]:
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, SpatialCacheRouter)}
    if not modules:
        return {}
    result: dict[str, Any] = {
        SPATIAL_CACHE_STATE_PREFIX + "schema_version": 1,
        SPATIAL_CACHE_STATE_PREFIX + "topology": _spatial_cache_topology(modules),
    }
    for name, module in sorted(modules.items()):
        result[f"{SPATIAL_CACHE_STATE_PREFIX}modules.{name}.weight"] = module.weight.detach().cpu().clone()
    return result


def load_spatial_cache_state(root: nn.Module, state: Mapping[str, Any]) -> None:
    supplied = {str(key): value for key, value in state.items()
                if str(key).startswith(SPATIAL_CACHE_STATE_PREFIX)}
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, SpatialCacheRouter)}
    if not modules:
        if supplied:
            raise ValueError("Adapter contains spatial auxiliary state but the feature is disabled.")
        return
    if (supplied.get(SPATIAL_CACHE_STATE_PREFIX + "schema_version") != 1
            or supplied.get(SPATIAL_CACHE_STATE_PREFIX + "topology") != _spatial_cache_topology(modules)):
        raise ValueError("Spatial auxiliary checkpoint schema or topology does not match the model; "
                         "a temporal-only checkpoint requires joint_aux mode.")
    expected = {SPATIAL_CACHE_STATE_PREFIX + "schema_version", SPATIAL_CACHE_STATE_PREFIX + "topology"}
    for name, module in sorted(modules.items()):
        key = f"{SPATIAL_CACHE_STATE_PREFIX}modules.{name}.weight"
        value = supplied.get(key)
        if (not isinstance(value, torch.Tensor) or value.shape != module.weight.shape
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f"Invalid spatial auxiliary checkpoint weight for '{name}'.")
        expected.add(key)
    if set(supplied) != expected:
        raise ValueError("Spatial auxiliary checkpoint contains unknown keys.")
    with torch.no_grad():
        for name, module in sorted(modules.items()):
            module.weight.copy_(supplied[f"{SPATIAL_CACHE_STATE_PREFIX}modules.{name}.weight"])


def cecar_logit_selection(logits: torch.Tensor, gate_scores: torch.Tensor,
                          native_indices: torch.Tensor, native_weights: torch.Tensor, *,
                          availability: CacheAvailability, expected_generation: int,
                          eviction_scores: torch.Tensor, margin_index: int,
                          strength: float, normalize: bool,
                          route_scale: float = 1.0,
                          choice_transform: Callable[[torch.Tensor], torch.Tensor] | None = None) -> CacheAwareRoutes:
    """Select with CECAR's resident bonus and preserve native gating scores.

    ``eviction_scores`` must come from a separately trained reuse predictor.
    The operation retains all selected slots; CECAR's optional pruning is not
    performed here. A zero strength or empty snapshot returns native routes.
    """
    if logits.ndim != 2 or gate_scores.shape != logits.shape:
        raise ValueError("CECAR requires matching [tokens, experts] logits and gates.")
    if (native_indices.ndim != 2 or native_weights.shape != native_indices.shape
            or native_indices.shape[0] != logits.shape[0]):
        raise ValueError("CECAR requires matching native token-major routes.")
    experts = logits.shape[-1]
    mapping = availability.layout.logical_to_physical
    physical_count = max((i for i in mapping if i is not None), default=-1) + 1
    if (len(mapping) != experts or eviction_scores.shape != (physical_count,)
            or eviction_scores.device != logits.device):
        raise ValueError("CECAR score and cache layouts must match the router.")
    if (availability.generation != expected_generation or type(expected_generation) is not int
            or type(margin_index) is not int or not 1 <= margin_index <= experts
            or not math.isfinite(float(strength)) or strength < 0
            or not math.isfinite(float(route_scale))):
        raise ValueError("CECAR generation, margin or strength is invalid.")
    if not bool(torch.isfinite(eviction_scores).all()) or bool((eviction_scores < 0).any()):
        raise ValueError("Predicted eviction scores must be finite and nonnegative.")
    resident = torch.tensor(availability.logical_residency(), device=logits.device, dtype=torch.bool)
    if strength == 0 or not bool(resident.any()):
        return CacheAwareRoutes(native_indices, native_weights)
    physical_ids = torch.tensor([i if i is not None else 0 for i in mapping],
                                device=logits.device, dtype=torch.long)
    predicted = eviction_scores.detach().float().index_select(0, physical_ids)
    max_score = predicted[resident].max()
    relative = torch.where(max_score > 0, predicted / max_score.clamp_min(1e-20),
                           torch.zeros_like(predicted))
    bonus = (1.0 - relative).clamp(min=0.0, max=1.0) * resident
    ordered = torch.sort(logits.float(), dim=-1, descending=True, stable=True).values
    margin = ordered[:, :1] - ordered[:, margin_index - 1:margin_index]
    if not bool((margin != 0).any()) or not bool((bonus != 0).any()):
        return CacheAwareRoutes(native_indices, native_weights)
    adjusted = logits.float() + float(strength) * margin * bonus
    if choice_transform is not None:
        adjusted = choice_transform(adjusted)
        if adjusted.shape != logits.shape:
            raise ValueError("CECAR choice transform changed the router shape.")
    deleted = torch.tensor([i is None for i in mapping], device=logits.device, dtype=torch.bool)
    adjusted = adjusted.masked_fill(deleted, -torch.inf)
    indices = _stable_topk(adjusted, int(native_indices.shape[-1]))
    weights = _gather_weights(gate_scores.float(), indices, normalize=normalize,
                              route_scale=float(route_scale))
    return CacheAwareRoutes(indices, weights.to(native_weights.dtype))


MASKCOFT_STATE_PREFIX = "cache_aware_maskcoft."


def export_maskcoft_state(root: nn.Module) -> dict[str, Any]:
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, MaskCoFT)}
    if not modules:
        return {}
    result: dict[str, Any] = {
        MASKCOFT_STATE_PREFIX + "schema_version": 1,
        MASKCOFT_STATE_PREFIX + "topology": {
            name: (module.num_experts, module.working_set)
            for name, module in sorted(modules.items())
        },
    }
    for name, module in sorted(modules.items()):
        for key, value in module.state_dict().items():
            result[f"{MASKCOFT_STATE_PREFIX}modules.{name}.{key}"] = value.detach().cpu().clone()
    return result


def load_maskcoft_state(root: nn.Module, state: Mapping[str, Any]) -> None:
    supplied = {str(key): value for key, value in state.items()
                if str(key).startswith(MASKCOFT_STATE_PREFIX)}
    modules = {name: module for name, module in root.named_modules()
               if isinstance(module, MaskCoFT)}
    if not modules:
        if supplied:
            raise ValueError("Adapter contains MaskCoFT state but the feature is disabled.")
        return
    expected_topology = {name: (module.num_experts, module.working_set)
                         for name, module in sorted(modules.items())}
    if (supplied.get(MASKCOFT_STATE_PREFIX + "schema_version") != 1
            or supplied.get(MASKCOFT_STATE_PREFIX + "topology") != expected_topology):
        raise ValueError("MaskCoFT checkpoint schema or topology does not match the model.")
    consumed = {MASKCOFT_STATE_PREFIX + "schema_version", MASKCOFT_STATE_PREFIX + "topology"}
    for name, module in sorted(modules.items()):
        prefix = f"{MASKCOFT_STATE_PREFIX}modules.{name}."
        values = {key[len(prefix):]: value for key, value in supplied.items()
                  if key.startswith(prefix)}
        if set(values) != set(module.state_dict()):
            raise ValueError(f"MaskCoFT checkpoint tensor keys do not match '{name}'.")
        fixed = values["fixed_mask"]
        is_fixed = values["mask_is_fixed"]
        logits = values["mask_logits"]
        if (not all(isinstance(value, torch.Tensor) for value in (fixed, is_fixed, logits))
                or fixed.dtype != torch.bool or fixed.shape != module.fixed_mask.shape
                or is_fixed.dtype != torch.bool or is_fixed.shape != module.mask_is_fixed.shape
                or logits.shape != module.mask_logits.shape or not bool(torch.isfinite(logits).all())
                or (bool(is_fixed) and int(fixed.sum()) != module.working_set)
                or (not bool(is_fixed) and bool(fixed.any()))):
            raise ValueError(f"Invalid MaskCoFT checkpoint state for '{name}'.")
        module.load_state_dict(values, strict=True)
        module.observed_training = True
        module.mask_logits.requires_grad_(not bool(module.mask_is_fixed))
        consumed.update(prefix + key for key in values)
    if set(supplied) != consumed:
        raise ValueError("MaskCoFT checkpoint contains unknown keys.")


class ReuseDistanceScorer(nn.Module):
    """Expert-independent hot/cold eviction predictors from CECAR."""

    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("The reuse predictor hidden size must be positive.")
        def network() -> nn.Sequential:
            return nn.Sequential(nn.Linear(2, hidden_size), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size), nn.SiLU(),
                                 nn.Linear(hidden_size, 1))
        self.hot = network()
        self.cold = network()

    def forward(self, features: torch.Tensor, *, capacity: int, capacity_scale: int) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != 2:
            raise ValueError("Reuse features must have shape [physical_experts, 2].")
        if type(capacity) is not int or capacity < 0 or type(capacity_scale) is not int or capacity_scale < 1:
            raise ValueError("Reuse predictor capacity and capacity scale are invalid.")
        cold_weight = min(0.5, 0.5 * capacity / capacity_scale)
        # A nonnegative prediction gives the paper's relative eviction bonus a
        # well-defined scale even before the regressors are fully converged.
        hot = F.softplus(self.hot(features.float()).squeeze(-1))
        cold = F.softplus(self.cold(features.float()).squeeze(-1))
        return (1.0 - cold_weight) * hot + cold_weight * cold


def _cecar_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_cecar_execution_signature(value: Any) -> None:
    """Validate the versioned execution settings affecting cache observations."""
    if (not isinstance(value, dict)
            or set(value) != {"format", "version", "dispatch", "preprocess", "batched_dequant",
                              "pair_dequant", "batched_gather", "gemm_forward", "layers"}
            or value["format"] != "mirai.cecar.execution" or type(value["version"]) is not int
            or value["version"] != 1 or not isinstance(value["dispatch"], str)
            or value["dispatch"] not in {"vectorized", "legacy"} or value["preprocess"] != "host"
            or any(type(value[key]) is not bool for key in ("batched_dequant", "pair_dequant", "batched_gather"))
            or not isinstance(value["gemm_forward"], str) or value["gemm_forward"] not in {"auto", "bmm"}
            or not isinstance(value["layers"], dict) or not 1 <= len(value["layers"]) <= 4096):
        raise ValueError("Invalid CECAR trace execution signature.")
    for name, layer in value["layers"].items():
        if (not isinstance(name, str) or not name or not isinstance(layer, dict)
                or set(layer) != {"access", "chunk_size"} or not isinstance(layer["access"], str)
                or layer["access"] not in {"active_dequant", "chunked_dequant"}
                or type(layer["chunk_size"]) is not int or layer["chunk_size"] < 0
                or (layer["access"] == "chunked_dequant" and layer["chunk_size"] < 1)):
            raise ValueError("Invalid CECAR trace expert execution settings.")


@dataclass(frozen=True)
class ReusePredictorArtifact:
    """Trained predictor and the exact model and inference scope of its traces."""

    lineage: dict[str, Any]
    hidden_size: int
    capacity: int
    capacity_scale: int
    margin_index: int
    strength: float
    training: dict[str, Any]
    weights: dict[str, list[Any]]

    def _payload(self) -> dict[str, Any]:
        return {"format": "mirai.cecar.reuse_predictor", "version": 1,
                "lineage": self.lineage, "hidden_size": self.hidden_size,
                "capacity": self.capacity, "capacity_scale": self.capacity_scale,
                "margin_index": self.margin_index, "strength": self.strength,
                "training": self.training, "weights": self.weights}

    def validate(self, expected_lineage: Mapping[str, Any] | None = None) -> ReuseDistanceScorer:
        if (not isinstance(self.lineage, dict) or set(self.lineage) != {"model_sha256", "adapter_sha256", "scope"}
                or any(not isinstance(self.lineage[k], str) or len(self.lineage[k]) != 64
                       or any(c not in "0123456789abcdef" for c in self.lineage[k])
                       for k in ("model_sha256", "adapter_sha256"))
                or not isinstance(self.lineage["scope"], dict) or not self.lineage["scope"]
                or expected_lineage is not None and _cecar_digest(self.lineage) != _cecar_digest(dict(expected_lineage))
                or type(self.hidden_size) is not int or not 1 <= self.hidden_size <= 512
                or type(self.capacity) is not int or self.capacity < 1
                or type(self.capacity_scale) is not int or self.capacity_scale < 1
                or type(self.margin_index) is not int or self.margin_index < 1
                or type(self.strength) not in (int, float) or not math.isfinite(self.strength)
                or self.strength < 0):
            raise ValueError("CECAR artifact lineage or predictor parameters are invalid.")
        legacy_keys = {"examples", "steps", "data_sha256"}
        trace_keys = legacy_keys | {"seed", "epochs", "batch_size", "learning_rate",
                                    "censored", "trace_sha256", "held_out_sha256", "execution"}
        if (not isinstance(self.training, dict)
                or set(self.training) not in (legacy_keys, trace_keys)
                or type(self.training["examples"]) is not int or self.training["examples"] < 1
                or type(self.training["steps"]) is not int or self.training["steps"] < 1
                or not isinstance(self.training["data_sha256"], str)
                or len(self.training["data_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in self.training["data_sha256"])):
            raise ValueError("CECAR artifact requires trained predictor provenance.")
        if set(self.training) == trace_keys and (
                any(type(self.training[key]) is not int or self.training[key] < 0
                    for key in ("seed", "censored"))
                or any(type(self.training[key]) is not int or self.training[key] < 1
                       for key in ("epochs", "batch_size"))
                or type(self.training["learning_rate"]) not in (int, float)
                or not math.isfinite(self.training["learning_rate"])
                or self.training["learning_rate"] <= 0
                or any(not isinstance(self.training[key], str) or len(self.training[key]) != 64
                       or any(c not in "0123456789abcdef" for c in self.training[key])
                       for key in ("trace_sha256", "held_out_sha256"))):
            raise ValueError("CECAR trace training provenance is invalid.")
        if set(self.training) == trace_keys:
            validate_cecar_execution_signature(self.training["execution"])
            layers = self.lineage["scope"].get("layers")
            if (not isinstance(layers, list) or any(not isinstance(layer, dict) or not isinstance(layer.get("name"), str)
                                                    for layer in layers)
                    or {layer["name"] for layer in layers} != set(self.training["execution"]["layers"])):
                raise ValueError("CECAR execution signature does not match artifact topology.")
        _cecar_digest(self.lineage)
        with torch.random.fork_rng(devices=[]):
            scorer = ReuseDistanceScorer(self.hidden_size)
        expected = scorer.state_dict()
        if not isinstance(self.weights, dict) or set(self.weights) != set(expected):
            raise ValueError("CECAR predictor tensor keys do not match its topology.")
        state = {}
        for key, reference in expected.items():
            try:
                value = torch.tensor(self.weights[key], dtype=reference.dtype)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError("Invalid CECAR predictor tensor.") from exc
            if value.shape != reference.shape or not bool(torch.isfinite(value).all()):
                raise ValueError("CECAR predictor tensor shape or values are invalid.")
            state[key] = value
        scorer.load_state_dict(state, strict=True)
        return scorer.eval()

    def save(self, path: str | Path) -> None:
        self.validate()
        payload = self._payload()
        envelope = {"payload": payload, "sha256": _cecar_digest(payload)}
        target = Path(path)
        staged = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        with staged.open("x", encoding="utf-8") as output:
            json.dump(envelope, output, sort_keys=True, separators=(",", ":"), allow_nan=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(staged, target)

    @classmethod
    def load(cls, path: str | Path, *, expected_lineage: Mapping[str, Any]) -> ReusePredictorArtifact:
        source = Path(path)
        if source.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("CECAR predictor artifact is too large.")
        try:
            envelope = json.loads(source.read_text(encoding="utf-8"))
            payload = envelope["payload"]
            if (set(envelope) != {"payload", "sha256"} or envelope["sha256"] != _cecar_digest(payload)
                    or set(payload) != {"format", "version", "lineage", "hidden_size", "capacity",
                                        "capacity_scale", "margin_index", "strength", "training", "weights"}
                    or payload["format"] != "mirai.cecar.reuse_predictor" or payload["version"] != 1):
                raise ValueError("CECAR artifact envelope or version mismatch.")
            result = cls(**{k: v for k, v in payload.items() if k not in {"format", "version"}})
            result.validate(expected_lineage)
            return result
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid CECAR predictor artifact.") from exc


def train_reuse_predictor(*, features: torch.Tensor, hot_targets: torch.Tensor,
                          cold_targets: torch.Tensor, lineage: dict[str, Any],
                          capacity: int, capacity_scale: int, margin_index: int,
                          strength: float, hidden_size: int = 32, steps: int = 100,
                          learning_rate: float = 0.001, seed: int = 0) -> ReusePredictorArtifact:
    """Fit regressors to measured physical reuse-distance observations.

    Features use the inverse-recency and normalized-frequency columns returned
    by ``ReuseHistory.features``. Targets must be collected for the stated
    model and scope; this API does not infer a future distance from a cache miss.
    """
    if (features.ndim != 2 or features.shape[1] != 2 or features.shape[0] < 1
            or hot_targets.shape != (features.shape[0],) or cold_targets.shape != hot_targets.shape
            or type(steps) is not int or steps < 1 or not math.isfinite(float(learning_rate))
            or learning_rate <= 0 or type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("Invalid CECAR training observations or optimizer settings.")
    values = tuple(t.detach().to(device="cpu", dtype=torch.float32).contiguous()
                   for t in (features, hot_targets, cold_targets))
    if (any(not bool(torch.isfinite(t).all()) for t in values)
            or bool((values[1] < 0).any()) or bool((values[2] < 0).any())):
        raise ValueError("CECAR observations must be finite with nonnegative targets.")
    digest = hashlib.sha256()
    for value in values:
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        scorer = ReuseDistanceScorer(hidden_size)
    optimizer = torch.optim.Adam(scorer.parameters(), lr=float(learning_rate))
    for _ in range(steps):
        optimizer.zero_grad()
        hot = F.softplus(scorer.hot(values[0]).squeeze(-1))
        cold = F.softplus(scorer.cold(values[0]).squeeze(-1))
        loss = F.mse_loss(hot, values[1]) + F.mse_loss(cold, values[2])
        if not bool(torch.isfinite(loss)):
            raise ValueError("CECAR training produced a non-finite loss.")
        loss.backward()
        optimizer.step()
    artifact = ReusePredictorArtifact(
        lineage=dict(lineage), hidden_size=hidden_size, capacity=capacity,
        capacity_scale=capacity_scale, margin_index=margin_index, strength=float(strength),
        training={"examples": len(values[0]), "steps": steps, "data_sha256": digest.hexdigest()},
        weights={k: v.detach().cpu().tolist() for k, v in scorer.state_dict().items()},
    )
    artifact.validate()
    return artifact


def post_access_retention(before: CacheAvailability, after: CacheAvailability, *,
                          selected_logical: Sequence[int], priorities: Sequence[float],
                          capacity: int) -> tuple[int, ...]:
    """Plan physical retention from ready post-access entries without loading.

    A selected expert is protected only when all of its projections actually
    remain ready after execution. Actual admission and eviction stay with the
    cache owner; this function never pretends that a rejected load succeeded.
    """
    require_same_generation(before, after)
    mapping = after.layout.logical_to_physical
    physical_count = max((i for i in mapping if i is not None), default=-1) + 1
    if (type(capacity) is not int or capacity < 0 or len(priorities) != physical_count
            or any(not math.isfinite(float(value)) for value in priorities)):
        raise ValueError("Retention requires finite physical priorities and a nonnegative capacity.")
    if any(type(i) is not int or not 0 <= i < len(mapping) or mapping[i] is None
           for i in selected_logical):
        raise ValueError("Retention received an invalid logical route.")
    residents = {physical for physical in mapping if physical is not None
                 and all(key in after.ready_keys for key in after.layout.keys(physical, after.device))}
    protected = {mapping[i] for i in selected_logical} & residents
    if len(protected) > capacity:
        raise ValueError("Capacity cannot protect all resident selected experts.")
    others = sorted(residents - protected, key=lambda i: (-float(priorities[i]), i))
    return tuple(sorted(protected | set(others[:capacity - len(protected)])))


class ReuseHistory:
    """Prompt-bound physical access counts, advanced only after a route executes."""

    def __init__(self, *, sequence: str, generation: int, physical_experts: int) -> None:
        if (not isinstance(sequence, str) or not sequence or type(generation) is not int
                or generation < 0 or type(physical_experts) is not int or physical_experts < 1):
            raise ValueError("Reuse history requires sequence, generation and expert count.")
        self.sequence = sequence
        self.generation = generation
        self.step = 0
        self.counts = [0] * physical_experts
        self.last = [-1] * physical_experts

    def features(self) -> torch.Tensor:
        maximum = max(self.counts, default=0)
        return torch.tensor([
            (0.0 if last < 0 else 1.0 / (self.step - last),
             0.0 if maximum == 0 else count / maximum)
            for count, last in zip(self.counts, self.last)
        ], dtype=torch.float32)

    def record_executed(self, logical_ids: Sequence[int], *, before: CacheAvailability,
                        after: CacheAvailability, sequence: str) -> None:
        require_same_generation(before, after)
        if sequence != self.sequence or before.generation != self.generation:
            raise ValueError("Reuse history sequence or cache generation changed.")
        mapping = before.layout.logical_to_physical
        if any(type(i) is not int or not 0 <= i < len(mapping) or mapping[i] is None
               for i in logical_ids):
            raise ValueError("Executed logical expert is invalid or deleted.")
        physical = {mapping[i] for i in logical_ids}
        if any(i is None or i >= len(self.counts) for i in physical):
            raise ValueError("Executed physical expert is outside the history layout.")
        self.step += 1
        for i in physical:
            assert i is not None
            self.counts[i] += 1
            self.last[i] = self.step - 1

    def state_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "sequence": self.sequence, "generation": self.generation,
                "step": self.step, "counts": list(self.counts), "last": list(self.last)}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any], *, sequence: str,
                        generation: int, physical_experts: int) -> ReuseHistory:
        result = cls(sequence=sequence, generation=generation, physical_experts=physical_experts)
        if (state.get("schema_version") != 1 or state.get("sequence") != sequence
                or state.get("generation") != generation):
            raise ValueError("Reuse history checkpoint lineage mismatch.")
        step, counts, last = state.get("step"), state.get("counts"), state.get("last")
        if (type(step) is not int or step < 0 or not isinstance(counts, list)
                or not isinstance(last, list) or len(counts) != physical_experts
                or len(last) != physical_experts
                or any(type(c) is not int or not 0 <= c <= step for c in counts)
                or any(type(t) is not int or not -1 <= t < step for t in last)
                or any((c == 0) != (t == -1) for c, t in zip(counts, last))):
            raise ValueError("Invalid reuse history checkpoint.")
        result.step, result.counts, result.last = step, list(counts), list(last)
        return result
