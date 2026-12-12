"""Parallel low-rank experts with a trainable adapter router."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class PerftEAdapter(nn.Module):
    """Return a routed adapter delta using only adapter-owned parameters."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        top_k: int = 1,
        rank: int = 16,
        alpha: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_experts < 1 or rank < 1:
            raise ValueError("Hidden size, expert count, and rank must be positive.")
        if not 1 <= top_k <= num_experts:
            raise ValueError("Top-k must be between one and the expert count.")
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.rank = int(rank)
        self.alpha = float(rank if alpha is None else alpha)
        self.scaling = self.alpha / self.rank
        self.runtime_scale = 1.0
        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size, device=device, dtype=dtype))
        self.lora_a = nn.Parameter(torch.empty(num_experts, rank, hidden_size, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(num_experts, hidden_size, rank, device=device, dtype=dtype))
        self.register_buffer("perft_e_top_k", torch.tensor(self.top_k, dtype=torch.int64, device=device))
        self.register_buffer("perft_e_alpha", torch.tensor(self.alpha, dtype=torch.float32, device=device))
        nn.init.normal_(self.router_weight, std=0.02)
        for weight in self.lora_a.unbind():
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

    def set_lora_scale(self, scale: float) -> None:
        self.runtime_scale = float(scale)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        top_k_key = f"{prefix}perft_e_top_k"
        alpha_key = f"{prefix}perft_e_alpha"
        if top_k_key in state_dict:
            loaded_top_k = int(state_dict[top_k_key].item())
            if loaded_top_k != self.top_k:
                raise ValueError(
                    f"PERFT-E state top_k mismatch: checkpoint has {loaded_top_k}, "
                    f"adapter expects {self.top_k}."
                )
        if alpha_key in state_dict:
            loaded_alpha = float(state_dict[alpha_key].item())
            if abs(loaded_alpha - self.alpha) > 1e-6:
                raise ValueError(
                    f"PERFT-E state alpha mismatch: checkpoint has {loaded_alpha}, "
                    f"adapter expects {self.alpha}."
                )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def _select_indices(self, probs, checkpoint_route):
        indices = checkpoint_route(self) if checkpoint_route is not None else None
        if indices is None:
            indices = torch.topk(probs.detach(), k=self.top_k, dim=-1).indices
            if checkpoint_route is not None:
                checkpoint_route(self, indices)
        return indices

    def forward(self, hidden_states: torch.Tensor, *, checkpoint_route=None) -> torch.Tensor:
        if hidden_states.ndim == 0 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden states with a final dimension of {self.hidden_size}.")
        if hidden_states.numel() == 0 or self.runtime_scale == 0.0:
            return torch.zeros_like(hidden_states)
        x_flat = hidden_states.reshape(-1, self.hidden_size)
        with torch.autocast(device_type=x_flat.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.router_weight.to(device=x_flat.device, dtype=torch.float32))
            probs = torch.softmax(logits, dim=-1)
            if checkpoint_route is None:
                topk_weights, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
            else:
                topk_indices = self._select_indices(probs, checkpoint_route)
                topk_weights = probs.gather(-1, topk_indices)
        # A single selected expert keeps its full-router probability and gradient.
        if self.top_k > 1:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        scale = self.scaling * self.runtime_scale
        out = torch.zeros_like(x_flat, dtype=torch.float32)
        for expert in topk_indices.unique().tolist():
            token_idx, slot_idx = torch.where(topk_indices == expert)
            x_expert = x_flat.index_select(0, token_idx)
            a = self.lora_a[expert].to(x_expert)
            b = self.lora_b[expert].to(x_expert)
            projected = F.linear(F.linear(x_expert, a), b)
            weights = topk_weights[token_idx, slot_idx] * scale
            out = out.index_add(0, token_idx, projected.float() * weights.unsqueeze(-1))
        return out.to(dtype=hidden_states.dtype).reshape_as(hidden_states)
