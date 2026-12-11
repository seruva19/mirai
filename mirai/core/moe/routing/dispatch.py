"""Model-agnostic host contract for Expert-Choice routed execution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ExpertStageCost:
    """Two-stage flow-shop cost model for one expert group (transfer vs compute)."""

    expert_id: int
    transfer_time: float
    compute_time: float


def _validate_stage_cost(cost: ExpertStageCost) -> tuple[float, float]:
    a_e = float(cost.transfer_time)
    b_e = float(cost.compute_time)
    if not (math.isfinite(a_e) and math.isfinite(b_e)) or a_e < 0.0 or b_e < 0.0:
        raise ValueError("Expert transfer_time and compute_time must be finite and >= 0.")
    return a_e, b_e


def johnson_two_stage_expert_order(items: Sequence[ExpertStageCost]) -> tuple[int, ...]:
    """Order expert groups by Johnson's 2-stage flow-shop rule (Johnson, 1954).

    Partition experts into ``S1 = {e : a_e <= b_e}`` sorted ascending by transfer
    time ``a_e`` and ``S2 = {e : a_e > b_e}`` sorted descending by compute time
    ``b_e``. Minimizes two-stage transfer/compute makespan without changing per-token
    reduction semantics when outputs are accumulated in canonical route order.
    """
    if not items:
        return ()
    s1: list[ExpertStageCost] = []
    s2: list[ExpertStageCost] = []
    for item in items:
        a_e, b_e = _validate_stage_cost(item)
        if a_e <= b_e:
            s1.append(item)
        else:
            s2.append(item)
    s1.sort(key=lambda item: (float(item.transfer_time), -float(item.compute_time), int(item.expert_id)))
    s2.sort(key=lambda item: (-float(item.compute_time), float(item.transfer_time), int(item.expert_id)))
    return tuple(int(item.expert_id) for item in (*s1, *s2))


def estimate_two_stage_makespan(
    order: Sequence[int],
    costs: Mapping[int, ExpertStageCost],
) -> float:
    """Compute exact 2-stage flow-shop makespan C_max for a given expert dispatch order."""
    stage1_done = 0.0
    stage2_done = 0.0
    for expert_id in order:
        a_e, b_e = _validate_stage_cost(costs[int(expert_id)])
        stage1_done += a_e
        stage2_done = max(stage1_done, stage2_done) + b_e
    return stage2_done


@runtime_checkable
class ExpertChoiceDispatchHost(Protocol):
    """Sparse expert host consuming canonical Expert-Choice route tensors."""

    logical_num_experts: int

    def run_expert_choice_routed(
        self,
        tokens: Any,
        expert_token_scores: Any,
        expert_token_indices: Any,
        *,
        tokens_per_sample: int,
    ) -> Any: ...


def validate_expert_choice_dispatch_host(
    host: Any, *, expected_experts: int
) -> ExpertChoiceDispatchHost:
    if not isinstance(host, ExpertChoiceDispatchHost):
        raise TypeError(
            "Expert-Choice host must implement logical_num_experts and "
            "run_expert_choice_routed()."
        )
    if int(host.logical_num_experts) != int(expected_experts):
        raise ValueError(
            "Expert-Choice host logical expert count does not match the router."
        )
    return host
