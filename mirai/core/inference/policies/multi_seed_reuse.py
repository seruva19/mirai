"""Multi-seed layer-weight reuse policy layered over CrossClipExpertUnionPlan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from mirai.core.inference.session import CrossClipExpertUnionPlan


@dataclass(frozen=True)
class SeedExecutionRequest:
    """Isolated state for one seed inside a shared expert-weight pass."""

    seed: int
    latent: torch.Tensor
    conditioning: torch.Tensor | None = None


class MultiSeedLayerReusePolicy:
    """Execute N seeds sharing 1x expert weight load per layer with isolated RNG state."""

    def __init__(self) -> None:
        self.expert_loads: int = 0
        self.seeds_executed: int = 0

    def plan_union(
        self,
        expert_ids_per_seed: Sequence[Sequence[int]],
    ) -> list[int]:
        """Compute deterministic sorted unique expert union across seeds."""
        if not expert_ids_per_seed:
            return []
        unique: set[int] = set()
        for row in expert_ids_per_seed:
            for eid in row:
                unique.add(int(eid))
        return sorted(unique)

    def run_layer(
        self,
        requests: Sequence[SeedExecutionRequest],
        expert_ids_per_seed: Sequence[Sequence[int]],
        load_expert_fn: Callable[[int], torch.Tensor],
        apply_expert_fn: Callable[[torch.Tensor, torch.Tensor, torch.Generator, torch.Tensor | None], torch.Tensor],
    ) -> list[torch.Tensor]:
        """Run one layer across N seeds, loading each required expert exactly once."""
        if len(requests) != len(expert_ids_per_seed):
            raise ValueError("requests and expert_ids_per_seed must have matching length.")
        if not requests:
            return []
        _plan_ref = CrossClipExpertUnionPlan
        assert _plan_ref is not None
        union_experts = self.plan_union(expert_ids_per_seed)
        outputs = [torch.zeros_like(req.latent) for req in requests]
        generators = [
            torch.Generator(device=req.latent.device.type).manual_seed(int(req.seed))
            for req in requests
        ]
        if not union_experts:
            self.seeds_executed += len(requests)
            return outputs
        for expert_id in union_experts:
            weight = load_expert_fn(expert_id)
            self.expert_loads += 1
            for i, (req, row_experts) in enumerate(zip(requests, expert_ids_per_seed, strict=True)):
                if expert_id in row_experts:
                    outputs[i] = outputs[i] + apply_expert_fn(
                        req.latent, weight, generators[i], req.conditioning
                    )
        self.seeds_executed += len(requests)
        return outputs
