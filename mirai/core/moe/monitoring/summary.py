"""Router diagnostics helpers."""

from __future__ import annotations

from typing import Any

from mirai.core.moe.routing.contracts import RoutingStats

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def summarize_routing_stats(
    stats: list[RoutingStats],
    *,
    include_expert_vectors: bool = True,
) -> dict[str, Any]:
    if not stats:
        return {
            "layers": 0,
            "dead_experts": 0,
            "mean_routing_entropy": 0.0,
            "mean_min_expert_fraction": 0.0,
            "mean_active_expert_fraction": 0.0,
            "mean_load_cv": 0.0,
            "max_to_mean_load": 0.0,
        }
    entropy = sum(item.routing_entropy for item in stats) / len(stats)
    min_fraction = sum(min(item.expert_fraction or (0.0,)) for item in stats) / len(stats)
    if include_expert_vectors:
        layers_detail = [item.as_dict() for item in stats]
    else:
        layers_detail = [
            {
                "layer": item.layer,
                "tokens": item.tokens,
                "selected_tokens": item.selected_tokens,
                "dead_experts": item.dead_experts,
                "routing_entropy": item.routing_entropy,
                "min_expert_fraction": min(item.expert_fraction or (0.0,)),
                "max_expert_fraction": max(item.expert_fraction or (0.0,)),
                "active_expert_fraction": item.active_expert_fraction,
                "load_cv": item.load_cv,
                "max_to_mean_load": item.max_to_mean_load,
            }
            for item in stats
        ]
    return {
        "layers": len(stats),
        "dead_experts": sum(item.dead_experts for item in stats),
        "mean_routing_entropy": float(entropy),
        "mean_min_expert_fraction": float(min_fraction),
        "mean_active_expert_fraction": float(
            sum(item.active_expert_fraction for item in stats) / len(stats)
        ),
        "mean_load_cv": float(sum(item.load_cv for item in stats) / len(stats)),
        "max_to_mean_load": float(max(item.max_to_mean_load for item in stats)),
        "layers_detail": layers_detail,
    }


def active_assignment_counts(indices: Any, num_experts: int, active_mask: Any = None, *, batch_size: int = 1):
    """Count active slots per sample without materializing a variable-length index vector."""
    ids = indices.detach().reshape(batch_size, -1).long()
    if active_mask is None:
        weights = torch.ones_like(ids)
    else:
        mask = active_mask.detach().reshape_as(ids).bool()
        ids = ids.masked_fill(~mask, 0)
        weights = mask.long()
    return ids.new_zeros((batch_size, num_experts)).scatter_add_(1, ids, weights)


def summarize_routing_by_diffusion_timestep(
    router_states: list[tuple[Any, int, int, int] | tuple[Any, int, int, int, Any]],
    timesteps: Any,
) -> dict[str, Any]:
    """Report routed assignment fractions in fixed denoising-time buckets."""
    if torch is None or not torch.is_tensor(timesteps):
        return {}
    timestep_values = timesteps.detach().float().reshape(-1).cpu()
    per_layer = []
    for state in router_states:
        indices, batch_size, tokens_per_sample, num_experts = state[:4]
        if int(batch_size) != int(timestep_values.numel()) or not batch_size:
            continue
        shaped = indices.detach().reshape(int(batch_size), int(tokens_per_sample), -1)
        active = state[4] if len(state) == 5 else None
        per_layer.append(active_assignment_counts(shaped, int(num_experts), active, batch_size=batch_size))
    if not per_layer:
        return {}
    widths = [counts.shape[1] for counts in per_layer]
    host = torch.cat(per_layer, dim=1).cpu()
    return summarize_timestep_counts(host.split(widths, dim=1), timestep_values)


def summarize_timestep_counts(per_layer, timestep_values):
    """Aggregate CPU assignment matrices with potentially different expert widths."""
    per_layer = [row for row in per_layer if row.shape[0] == timestep_values.numel()]
    if not per_layer:
        return {}
    width = max(row.shape[1] for row in per_layer)
    boundaries = (0.0, 0.25, 0.5, 0.75, 1.000001)
    bucket_counts: dict[str, Any] = {}
    for bucket_idx in range(4):
        low, high = boundaries[bucket_idx], boundaries[bucket_idx + 1]
        label = f"{low:.2f}-{min(high, 1.0):.2f}"
        total_counts = torch.zeros(width, dtype=torch.float32, device="cpu")
        mask = (timestep_values >= low) & (timestep_values < high)
        if not bool(mask.any()):
            continue
        samples = int(mask.sum()) * len(per_layer)
        for layer_counts in per_layer:
            counts = layer_counts[mask].sum(dim=0).float()
            total_counts[:counts.numel()] += counts
        if float(total_counts.sum().item()) > 0.0:
            fractions = total_counts / total_counts.sum()
            bucket_counts[label] = {
                "samples": int(samples),
                "dead_experts": int((total_counts == 0).sum().item()),
                "min_expert_fraction": float(fractions.min().item()),
                "max_expert_fraction": float(fractions.max().item()),
                "active_expert_fraction": float((total_counts > 0).float().mean().item()),
                "load_cv": float(
                    (fractions.std(unbiased=False) / fractions.mean().clamp_min(1e-20)).item()
                ),
                "max_to_mean_load": float(
                    (fractions.max() / fractions.mean().clamp_min(1e-20)).item()
                ),
            }
    return bucket_counts
