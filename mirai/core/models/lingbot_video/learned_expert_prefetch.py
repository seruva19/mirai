"""Causal, bounded use of the joint cache scorers in native LingBot inference.

The scorer objective follows https://arxiv.org/abs/2609.04895. Prefetch only
changes physical weight placement; the native router still selects every route.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mirai.core.moe.adaptation.cache_aware_router import SpatialCacheRouter, TemporalCacheRouter
from mirai.core.moe.runtime.dynamic_expert_folding import module_version_signature

_PAIR_CHUNK = 1024


def _temporal_priority(tokens, logits, predecessors, weight):
    result = torch.zeros(weight.shape[0], dtype=torch.float32, device=tokens.device)
    with torch.amp.autocast(tokens.device.type, enabled=False):
        for start in range(0, predecessors.numel(), _PAIR_CHUNK):
            offsets = predecessors[start:start + _PAIR_CHUNK]
            previous = logits.index_select(0, offsets).float().softmax(dim=-1)
            temporal = F.linear(tokens.index_select(0, offsets).float(), weight.float()).softmax(dim=-1)
            result.add_((previous + temporal).sum(dim=0))
    return result


def _spatial_priority(tokens, successors, weight):
    result = torch.zeros(weight.shape[0], dtype=torch.float32, device=tokens.device)
    with torch.amp.autocast(tokens.device.type, enabled=False):
        for start in range(0, successors.numel(), _PAIR_CHUNK):
            offsets = successors[start:start + _PAIR_CHUNK]
            scores = F.linear(tokens.index_select(0, offsets).float(), weight.float()).softmax(dim=-1)
            result.add_(scores.sum(dim=0))
    return result


def _mean_pairs(values: torch.Tensor, offsets: torch.Tensor, *, probabilities: bool = False) -> torch.Tensor:
    """Pool paired video tokens without retaining token-sized intermediates."""
    result = torch.zeros(values.shape[1], dtype=torch.float32, device=values.device)
    for start in range(0, offsets.numel(), _PAIR_CHUNK):
        chunk = values.index_select(0, offsets[start:start + _PAIR_CHUNK]).float()
        result.add_((chunk.softmax(dim=-1) if probabilities else chunk).sum(dim=0))
    return result / offsets.numel()


def _rank_scores(scores: torch.Tensor, count: int, *, base: int) -> tuple[tuple[int, int], ...]:
    """Use deterministic expert-id tie breaking and integer cache priorities."""
    if scores.ndim != 1 or type(count) is not int or count < 0:
        raise ValueError("Invalid learned expert prediction shape or bound.")
    values = scores.detach().float().cpu()
    if not bool(torch.isfinite(values).all()):
        raise ValueError("Learned expert prediction must be finite.")
    order = torch.argsort(values, descending=True, stable=True)[:count].tolist()
    return tuple((int(expert), base - rank) for rank, expert in enumerate(order))


class LearnedExpertPrefetchRun:
    """One generation's branch-local predictions and router-hook lifetime."""

    def __init__(self, transformer: torch.nn.Module, residency: Any, *,
                 predictor: tuple[torch.Tensor, torch.Tensor] | None = None,
                 pair_observer: Any = None) -> None:
        self.transformer = transformer
        self.residency = residency
        self._signature = module_version_signature(transformer)
        self._handles: list[Any] = []
        self._branch = ""
        self._last_steps: dict[str, int] = {}
        self._layout = None
        self._next_index = 0
        self._ahead = None
        self._predictor = predictor
        self._pair_observer = pair_observer
        self._carry: dict[str, tuple[Any, ...]] = {}
        self._matched = None
        self._produced = None
        self._observation = None
        self._routers = []
        modules = dict(transformer.named_modules())
        for layer in residency.layers:
            if not layer.name.endswith(".experts"):
                raise ValueError("Learned prefetch needs native expert layer identities.")
            router_name = layer.name.removesuffix(".experts") + ".router"
            router = modules.get(router_name)
            temporal = getattr(router, "cache_aware_joint_aux", None)
            spatial = getattr(router, "cache_aware_joint_spatial", None)
            if not isinstance(temporal, TemporalCacheRouter):
                raise ValueError("Learned prefetch needs every checkpointed temporal scorer.")
            if spatial is not None and not isinstance(spatial, SpatialCacheRouter):
                raise ValueError("Learned prefetch has an invalid spatial scorer.")
            self._routers.append((router_name, router, temporal, spatial))
        if not self._routers or residency.prefetch_limit < 1:
            raise ValueError("Learned prefetch requires bounded temporal weight residency.")
        spatial_present = [entry[3] is not None for entry in self._routers]
        if any(spatial_present) and not all(spatial_present):
            raise ValueError("Learned spatial scorer checkpoint is incomplete.")
        if all(spatial_present):
            for index, (_, _router, _temporal, spatial) in enumerate(self._routers):
                if spatial.target_layer != self._routers[(index + 1) % len(self._routers)][0]:
                    raise ValueError("Learned spatial scorer target topology does not match.")
        if predictor is not None:
            weight, bias = predictor
            first = self._routers[0][2]
            last = self._routers[-1][2]
            if (weight.shape != (first.weight.shape[0], last.weight.shape[1])
                    or bias.shape != (first.weight.shape[0],)
                    or weight.device != residency.device or bias.device != residency.device
                    or not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(bias).all())):
                raise ValueError("Cross-step predictor does not match the expert topology.")

    def attach(self) -> None:
        if self._handles or getattr(self.transformer, "_mirai_learned_prefetch_run", None) is not None:
            raise RuntimeError("Learned prefetch is already bound.")
        try:
            for index, (_name, router, _temporal, _spatial) in enumerate(self._routers):
                def hook(_module, inputs, output, index=index):
                    self._observe(index, inputs, output)

                self._handles.append(router.register_forward_hook(hook))
            self.transformer._mirai_learned_prefetch_run = self
        except BaseException:
            self.close()
            raise

    def _check_version(self) -> None:
        if module_version_signature(self.transformer) != self._signature:
            raise RuntimeError("Model or scorer state changed during learned prefetch.")

    def begin_branch(self, step: int, branch: str) -> None:
        if (self._branch or branch not in {"cond", "uncond"} or type(step) is not int
                or step != self._last_steps.get(branch, -1) + 1):
            raise ValueError("Learned prefetch branch and step lineage is invalid.")
        self._check_version()
        self.residency.begin_branch(step, branch)
        self._branch = branch
        self._step = step
        self._layout = None
        self._next_index = 0
        self._ahead = None
        self._matched = None
        self._produced = None
        self._observation = None

    def set_layout(self, token_count: int, predecessors: torch.Tensor, successors: torch.Tensor) -> None:
        if (not self._branch or self._layout is not None or type(token_count) is not int or token_count < 1
                or predecessors.ndim != 1 or successors.shape != predecessors.shape
                or predecessors.dtype != torch.long or successors.dtype != torch.long
                or predecessors.device != self.residency.device or successors.device != self.residency.device):
            raise ValueError("Learned prefetch received an invalid or repeated native token layout.")
        self._layout = (token_count, predecessors, successors)
        prior = self._carry.pop(self._branch, None)
        if prior is None:
            return
        previous_step, previous_layout, generation, features, scores = prior
        same_layout = (previous_layout[0] == token_count
                       and torch.equal(previous_layout[1], predecessors)
                       and torch.equal(previous_layout[2], successors))
        if (previous_step != self._step - 1 or not same_layout or predecessors.numel() == 0
                or generation != self.residency.prediction_generation()):
            return
        self._matched = features
        if scores is not None:
            projections = self.residency.layers[0].owner.expert_mlp_spec.tensor_names
            budget = self.residency.prefetch_limit // len(projections)
            if budget < 1:
                raise ValueError("The prefetch bound cannot hold one complete expert.")
            count = min(budget, self._routers[0][2].capacity, int(scores.numel()))
            lineage = self.residency.active_lineage(self.residency.layers[0].name)
            self.residency.schedule_predictions({lineage: _rank_scores(scores, count, base=2 * budget + 1)})

    def _observe(self, index: int, inputs: tuple[Any, ...], output: Any) -> None:
        if (not self._branch or self._layout is None or index != self._next_index
                or torch.is_grad_enabled() or not inputs or not isinstance(output, tuple) or len(output) < 3):
            raise RuntimeError("Learned prefetch requires one ordered inference visit per layer and branch.")
        tokens, logits = inputs[0], output[2]
        token_count, predecessors, successors = self._layout
        _name, _router, temporal, spatial = self._routers[index]
        if (not isinstance(tokens, torch.Tensor) or not isinstance(logits, torch.Tensor)
                or tokens.ndim != 2 or logits.ndim != 2 or tokens.shape[0] != token_count
                or logits.shape != (token_count, temporal.weight.shape[0])
                or tokens.shape[1] != temporal.weight.shape[1]
                or tokens.device != self.residency.device or logits.device != tokens.device):
            raise ValueError("Learned prefetch router tensors do not match the native token layout.")
        self._next_index += 1
        if predecessors.numel() == 0:
            self._ahead = None
            return

        if index == 0 and self._matched is not None and self._pair_observer is not None:
            self._observation = (self._branch, self._step, self._matched,
                                 _mean_pairs(logits, successors, probabilities=True), self._layout)
        if index == len(self._routers) - 1 and (self._predictor is not None or self._pair_observer is not None):
            features = _mean_pairs(tokens, predecessors)
            scores = None
            if self._predictor is not None:
                weight, bias = self._predictor
                with torch.amp.autocast(tokens.device.type, enabled=False):
                    scores = F.linear(features, weight, bias)
            layout = (token_count, predecessors.clone(), successors.clone())
            self._produced = (self._step, layout, self.residency.prediction_generation(), features, scores)

        current = _temporal_priority(tokens, logits, predecessors, temporal.weight)
        if self._ahead is not None:
            current = current + self._ahead
        next_scores = None
        if spatial is not None and index + 1 < len(self._routers):
            next_scores = _spatial_priority(tokens, successors, spatial.weight)
        self._ahead = next_scores

        projections = self.residency.layers[index].owner.expert_mlp_spec.tensor_names
        budget = self.residency.prefetch_limit // len(projections)
        if budget < 1:
            raise ValueError("The prefetch bound cannot hold one complete expert.")
        current_budget = budget if next_scores is None else max(1, budget // 2)
        next_budget = 0 if next_scores is None else budget - current_budget
        current_count = min(current_budget, temporal.capacity, int(current.numel()))
        current_layer = self.residency.layers[index]
        predictions = {
            self.residency.active_lineage(current_layer.name):
                _rank_scores(current, current_count, base=2 * budget + 1),
        }
        if next_scores is not None and next_budget:
            next_layer = self.residency.layers[index + 1]
            next_capacity = self._routers[index + 1][2].capacity
            next_count = min(next_budget, next_capacity, int(next_scores.numel()))
            predictions[self.residency.active_lineage(next_layer.name)] = _rank_scores(
                next_scores, next_count, base=budget + 1,
            )
        self.residency.schedule_predictions(predictions)

    def end_branch(self) -> None:
        if not self._branch or self._layout is None or self._next_index != len(self._routers):
            raise RuntimeError("Learned prefetch did not visit every native expert layer.")
        self._check_version()
        self.residency.end_branch()
        if self._observation is not None:
            self._pair_observer(*self._observation)
        if self._produced is not None:
            self._carry[self._branch] = self._produced
        self._last_steps[self._branch] = self._step
        self._branch = ""
        self._layout = None
        self._ahead = None
        self._matched = None
        self._produced = None
        self._observation = None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if getattr(self.transformer, "_mirai_learned_prefetch_run", None) is self:
            del self.transformer._mirai_learned_prefetch_run
        self._layout = None
        self._ahead = None
        self._carry.clear()
        self._matched = None
        self._produced = None
        self._observation = None
        self._branch = ""


__all__ = ["LearnedExpertPrefetchRun"]
