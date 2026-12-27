"""Sparse MoE routing primitives."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from mirai.core.moe.routing.contracts import (
    RoutingStats,
    assignment_distribution_entropy,
)
from mirai.core.moe.routing.expert_choice import ExpertChoiceRoutingPolicy

from mirai.core.moe.adaptation.router_training import record_router_logits
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


@dataclass(frozen=True)
class RoutingDecision:
    topk_indices: Any
    topk_weights: Any
    load_balance_loss: Any
    z_loss: Any
    stats: RoutingStats | None


@dataclass(frozen=True)
class ExpertChoiceRoutingDecision:
    expert_token_indices: Any
    expert_token_weights: Any
    router_probabilities: Any
    load_balance_loss: Any
    z_loss: Any
    stats: RoutingStats | None
    coverage: ExpertChoiceCoverageStats | None


@dataclass(frozen=True)
class ExpertChoiceCoverageStats:
    """Serializable token-coverage diagnostics for expert-choice routing."""

    capacity_per_expert: int
    per_sample_capacity: tuple[int, ...]
    covered_tokens: int
    uncovered_tokens: int
    multiply_selected_tokens: int
    max_experts_per_token: int
    mean_experts_per_token: float
    per_sample_covered_tokens: tuple[int, ...]

    @property
    def coverage_fraction(self) -> float:
        total = self.covered_tokens + self.uncovered_tokens
        return float(self.covered_tokens) / float(total) if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "capacity_per_expert": self.capacity_per_expert,
            "per_sample_capacity": list(self.per_sample_capacity),
            "covered_tokens": self.covered_tokens,
            "uncovered_tokens": self.uncovered_tokens,
            "coverage_fraction": self.coverage_fraction,
            "multiply_selected_tokens": self.multiply_selected_tokens,
            "max_experts_per_token": self.max_experts_per_token,
            "mean_experts_per_token": self.mean_experts_per_token,
            "per_sample_covered_tokens": list(self.per_sample_covered_tokens),
        }


def route_expert_choice_logits(
    logits: Any,
    *,
    capacity_factor: float,
    capacity_per_sample: Any | None = None,
    route_scale: float,
    layer_name: str,
    output_dtype: Any,
    z_loss_weight: float = 0.0,
    collect_stats: bool = True,
) -> ExpertChoiceRoutingDecision:
    """Build canonical per-sample Expert-Choice routes from router logits."""
    if torch is None or F is None:  # pragma: no cover
        raise RuntimeError("Expert-Choice routing requires torch.")
    if logits.ndim != 3:
        raise ValueError("Expert-Choice logits must have shape [batch, tokens, experts].")
    batch, seq_len, num_experts = logits.shape
    if int(num_experts) <= 0 or float(capacity_factor) <= 0.0:
        raise ValueError("Expert-Choice requires experts and capacity_factor > 0.")
    scores = F.softmax(logits.float(), dim=-1)
    static_capacity = min(
        int(seq_len),
        max(1, math.ceil(int(seq_len) * float(capacity_factor) / int(num_experts))),
    )
    capacity = static_capacity
    capacity_error = "capacity_per_sample values must be in [1, tokens_per_sample]."
    if capacity_per_sample is None:
        sample_capacities = torch.full((batch,), capacity, device=logits.device, dtype=torch.int64)
    else:
        capacities = torch.as_tensor(capacity_per_sample, dtype=torch.int64)
        if tuple(capacities.shape) != (int(batch),):
            raise ValueError("capacity_per_sample must have shape [batch] matching logits.")
        if capacities.device.type == "cpu":
            values = capacities.tolist()
            if min(values) < 1 or max(values) > seq_len:
                raise ValueError(capacity_error)
            capacity = max(values)
        else:
            # A device-dependent topk width requires a host read. Keep masked padding
            # until the diagnostics transfer, or throughout when stats are disabled.
            capacity = int(seq_len)
            if not collect_stats:
                torch._assert_async(((capacities >= 1) & (capacities <= seq_len)).all(), capacity_error)
        sample_capacities = capacities.to(logits.device)
    expert_scores = scores.transpose(1, 2).contiguous()
    expert_token_weights, expert_token_indices = torch.topk(
        expert_scores, k=capacity, dim=-1, sorted=True
    )
    active_slots = (
        torch.arange(capacity, device=logits.device)[None, None, :]
        < sample_capacities[:, None, None]
    )
    expert_token_weights = expert_token_weights * active_slots
    token_totals = torch.zeros(
        (batch, seq_len), device=logits.device, dtype=expert_token_weights.dtype
    )
    token_totals.scatter_add_(
        1,
        expert_token_indices.reshape(batch, -1),
        expert_token_weights.reshape(batch, -1),
    )
    expert_token_weights = expert_token_weights / torch.gather(
        token_totals, 1, expert_token_indices.reshape(batch, -1)
    ).reshape_as(expert_token_weights).clamp_min(1e-20)
    expert_token_weights = expert_token_weights * float(route_scale)
    stats = coverage = None
    if collect_stats:
        multiplicity = torch.zeros((batch, seq_len), device=logits.device, dtype=torch.int64)
        multiplicity.scatter_add_(
            1, expert_token_indices.flatten(1), active_slots.expand_as(expert_token_indices).flatten(1).long()
        )
        counts = active_slots.expand_as(expert_token_indices).sum(dim=(0, 2)).float()
        fractions = counts / counts.sum().clamp_min(1.0)
        # Pack integer counters and FP32 bit patterns without rounding large counts.
        metrics = torch.cat((fractions, scores.detach().mean(dim=(0, 1)), multiplicity.float().mean()[None]))
        packed = torch.cat((
            sample_capacities, (multiplicity > 0).sum(dim=1),
            (multiplicity > 1).sum()[None], multiplicity.max()[None],
            metrics.view(torch.int32).long(),
        )).cpu()
        capacities_host = tuple(packed[:batch].tolist())
        if capacity_per_sample is not None:
            if min(capacities_host) < 1 or max(capacities_host) > seq_len:
                raise ValueError(capacity_error)
            capacity = max(capacities_host)
            expert_token_indices = expert_token_indices[..., :capacity].contiguous()
            expert_token_weights = expert_token_weights[..., :capacity].contiguous()
        covered = tuple(packed[batch:2 * batch].tolist())
        multiple, maximum = packed[2 * batch:2 * batch + 2].tolist()
        values = packed[2 * batch + 2:].int().view(torch.float32).tolist()
        fractions_host = tuple(values[:num_experts])
        stats = RoutingStats(
            layer=str(layer_name), tokens=batch * seq_len, selected_tokens=num_experts * sum(capacities_host),
            expert_fraction=fractions_host, mean_router_probability=tuple(values[num_experts:-1]),
            dead_experts=fractions_host.count(0.0),
            routing_entropy=assignment_distribution_entropy(fractions_host),
        )
        coverage = ExpertChoiceCoverageStats(
            capacity_per_expert=capacity, per_sample_capacity=capacities_host,
            covered_tokens=sum(covered), uncovered_tokens=batch * seq_len - sum(covered),
            multiply_selected_tokens=multiple, max_experts_per_token=maximum,
            mean_experts_per_token=values[-1], per_sample_covered_tokens=covered,
        )
    zero = logits.sum() * 0.0
    log_z = torch.logsumexp(logits.float(), dim=-1)
    z_loss = (
        log_z.square().mean() * float(z_loss_weight)
        if float(z_loss_weight)
        else zero
    )
    return ExpertChoiceRoutingDecision(
        expert_token_indices=expert_token_indices,
        expert_token_weights=expert_token_weights.to(dtype=output_dtype),
        router_probabilities=scores,
        load_balance_loss=zero.to(dtype=output_dtype),
        z_loss=z_loss.to(dtype=output_dtype),
        stats=stats,
        coverage=coverage,
    )


class TokenChoiceRouter(nn.Module):
    """Top-k token-choice router with Switch-style balance diagnostics."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        experts_per_token: int,
        layer_name: str,
        z_loss_weight: float = 0.0,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("TokenChoiceRouter requires torch.")
        super().__init__()
        if int(num_experts) <= 0:
            raise ValueError("num_experts must be > 0.")
        if int(experts_per_token) <= 0 or int(experts_per_token) > int(num_experts):
            raise ValueError("experts_per_token must be in [1, num_experts].")
        self.num_experts = int(num_experts)
        self.experts_per_token = int(experts_per_token)
        self.layer_name = str(layer_name)
        self.z_loss_weight = float(z_loss_weight)
        self.gate = nn.Linear(int(hidden_size), self.num_experts, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.01)

    def forward(self, hidden_states: Any, *, collect_stats: bool = True) -> RoutingDecision:
        if torch is None or F is None:  # pragma: no cover
            raise RuntimeError("TokenChoiceRouter requires torch.")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, hidden].")
        batch, seq_len, hidden = hidden_states.shape
        flat = hidden_states.reshape(batch * seq_len, hidden)
        logits = self.gate(flat).float()
        record_router_logits(logits)
        scores = F.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(
            scores,
            k=self.experts_per_token,
            dim=-1,
            sorted=True,
        )
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        indices = topk_indices.flatten()
        counts = indices.new_zeros(self.num_experts)
        counts.scatter_add_(0, indices, torch.ones_like(indices))
        expert_fraction = counts.float() / indices.numel()
        mean_probability = scores.mean(dim=0)
        load_balance = self.num_experts * torch.sum(expert_fraction * mean_probability)
        log_z = torch.logsumexp(logits, dim=-1)
        z_loss = (log_z.square().mean() * self.z_loss_weight) if self.z_loss_weight else logits.sum() * 0.0
        stats = None
        if collect_stats:
            fractions, probabilities = torch.stack((expert_fraction, mean_probability.detach())).cpu().tolist()
            stats = RoutingStats(
                layer=self.layer_name, tokens=batch * seq_len, selected_tokens=indices.numel(),
                expert_fraction=tuple(fractions), mean_router_probability=tuple(probabilities),
                dead_experts=fractions.count(0.0),
                routing_entropy=assignment_distribution_entropy(tuple(fractions)),
            )
        return RoutingDecision(
            topk_indices=topk_indices,
            topk_weights=topk_weights.to(dtype=hidden_states.dtype),
            load_balance_loss=load_balance.to(dtype=hidden_states.dtype),
            z_loss=z_loss.to(dtype=hidden_states.dtype),
            stats=stats,
        )


class ExpertChoiceRouter(nn.Module):
    """Per-sample expert-choice router with token-normalized gate weights."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        capacity_factor: float,
        layer_name: str,
        z_loss_weight: float = 0.0,
        policy: ExpertChoiceRoutingPolicy | None = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("ExpertChoiceRouter requires torch.")
        super().__init__()
        if int(num_experts) <= 0:
            raise ValueError("num_experts must be > 0.")
        if float(capacity_factor) <= 0.0:
            raise ValueError("capacity_factor must be > 0.")
        self.num_experts = int(num_experts)
        self.capacity_factor = float(capacity_factor)
        self.layer_name = str(layer_name)
        self.z_loss_weight = float(z_loss_weight)
        self.policy = policy or ExpertChoiceRoutingPolicy()
        gate_input_size = int(hidden_size) + int(self.policy.timestep_hidden_size)
        self.gate = nn.Linear(gate_input_size, self.num_experts, bias=False)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.01)

    def forward(
        self,
        hidden_states: Any,
        *,
        timestep_embedding: Any | None = None,
        capacity_factor: float | None = None,
        capacity_per_sample: Any | None = None,
        collect_stats: bool = True,
    ) -> ExpertChoiceRoutingDecision:
        if torch is None or F is None:  # pragma: no cover
            raise RuntimeError("ExpertChoiceRouter requires torch.")
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, tokens, hidden].")
        router_input = self.policy.build_router_input(hidden_states, timestep_embedding)
        logits = self.gate(router_input).float()
        record_router_logits(logits)
        active_capacity_factor = (
            self.capacity_factor if capacity_factor is None else float(capacity_factor)
        )
        return route_expert_choice_logits(
            logits,
            capacity_factor=active_capacity_factor,
            capacity_per_sample=capacity_per_sample,
            collect_stats=collect_stats,
            route_scale=float(self.policy.route_scale),
            layer_name=self.layer_name,
            output_dtype=hidden_states.dtype,
            z_loss_weight=self.z_loss_weight,
        )
