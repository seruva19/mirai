"""Parallel low-rank experts with a trainable adapter router."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.moe.runtime.gemm import grouped_mm_op, probe_backend, run_grouped_mm


@lru_cache(maxsize=32)
def _grouped_available(device: torch.device) -> bool:
    # Tensor.device always includes the concrete CUDA ordinal.
    return probe_backend("torch_grouped", device=device).available


class _WeightedRoutes(torch.autograd.Function):
    """Accumulate in router precision with one token-sized workspace per slot."""

    @staticmethod
    def forward(ctx, projection, weights, inverse):
        ctx.save_for_backward(projection, weights, inverse)
        output = weights.new_zeros((weights.size(0), projection.size(1)))
        for slot, rows in enumerate(inverse.unbind(1)):
            output.add_(projection.index_select(0, rows).float() * weights[:, slot, None])
        return output

    @staticmethod
    def backward(ctx, grad):
        projection, weights, inverse = ctx.saved_tensors
        grad_projection = torch.empty_like(projection)
        grad_weights = torch.empty_like(weights)
        for slot, rows in enumerate(inverse.unbind(1)):
            grad_projection.index_copy_(0, rows, (grad * weights[:, slot, None]).to(projection.dtype))
            grad_weights[:, slot] = (grad * projection.index_select(0, rows).float()).sum(1)
        return grad_projection, grad_weights, None


def _validate_alias_indices(
    alias_indices: Sequence[int] | torch.Tensor,
    *,
    num_logical: int,
    num_physical: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, int]:
    tensor = torch.as_tensor(alias_indices, dtype=torch.int64, device=device)
    if tensor.ndim != 1 or int(tensor.numel()) != num_logical:
        raise ValueError(
            f"expert_alias_indices must be a 1-D mapping of length {num_logical}."
        )
    if int(tensor.min().item()) < 0:
        raise ValueError("expert_alias_indices entries must be non-negative.")
    max_physical = int(tensor.max().item())
    resolved_physical = max_physical + 1 if num_physical is None else int(num_physical)
    if max_physical >= resolved_physical:
        raise ValueError(
            f"expert_alias_indices target {max_physical} exceeds physical expert count {resolved_physical}."
        )
    return tensor, resolved_physical


class PerftEAdapter(nn.Module):
    """Return a routed adapter delta using only adapter-owned parameters."""

    def __init__(
        self,
        *,
        hidden_size: int,
        moe_adapter_basis_mode: str = "per_expert",
        num_experts: int,
        top_k: int = 1,
        rank: int = 16,
        alpha: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        expert_alias_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if moe_adapter_basis_mode not in ("per_expert", "shared_a"):
            raise ValueError("moe_adapter_basis_mode must be per_expert or shared_a")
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
        if expert_alias_indices is not None:
            alias_tensor, num_physical = _validate_alias_indices(
                expert_alias_indices,
                num_logical=self.num_experts,
                device=device,
            )
            self.register_buffer("expert_alias_indices", alias_tensor, persistent=True)
        else:
            num_physical = self.num_experts
        self.num_physical_experts = int(num_physical)
        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size, device=device, dtype=dtype))
        self.lora_a = nn.Parameter(torch.empty((rank, hidden_size) if moe_adapter_basis_mode == "shared_a" else (self.num_physical_experts, rank, hidden_size), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(self.num_physical_experts, hidden_size, rank, device=device, dtype=dtype))
        self.register_buffer("perft_e_top_k", torch.tensor(self.top_k, dtype=torch.int64, device=device))
        self.register_buffer("perft_e_alpha", torch.tensor(self.alpha, dtype=torch.float32, device=device))
        nn.init.normal_(self.router_weight, std=0.02)
        for weight in ((self.lora_a,) if self.lora_a.ndim == 2 else self.lora_a.unbind()):
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

    def set_lora_scale(self, scale: float) -> None:
        self.runtime_scale = float(scale)

    def resolve_lora_scale(self) -> tuple[float, float]:
        return float(self.scaling), float(self.runtime_scale)

    def set_expert_alias_indices(
        self, alias_indices: Sequence[int] | torch.Tensor | None
    ) -> None:
        if alias_indices is None:
            if int(self.lora_b.shape[0]) != self.num_experts:
                raise ValueError(
                    "Cannot clear expert_alias_indices when num_physical_experts "
                    f"({int(self.lora_b.shape[0])}) != num_experts ({self.num_experts})."
                )
            if hasattr(self, "expert_alias_indices"):
                delattr(self, "expert_alias_indices")
            if hasattr(self, "_mirai_expert_alias_indices"):
                delattr(self, "_mirai_expert_alias_indices")
            return
        tensor, _ = _validate_alias_indices(
            alias_indices,
            num_logical=self.num_experts,
            num_physical=int(self.lora_b.shape[0]),
            device=self.lora_a.device,
        )
        self.register_buffer("expert_alias_indices", tensor, persistent=True)

    def _resolve_physical_indices(self, topk_indices: torch.Tensor) -> tuple[torch.Tensor, int]:
        num_physical = int(self.lora_b.shape[0])
        alias = getattr(self, "_mirai_expert_alias_indices", None)
        if alias is None:
            alias = getattr(self, "expert_alias_indices", None)
        if alias is None:
            return topk_indices, num_physical
        if not isinstance(alias, torch.Tensor):
            alias = torch.as_tensor(alias, dtype=torch.int64, device=topk_indices.device)
        else:
            alias = alias.to(device=topk_indices.device, dtype=torch.int64)
        if alias.ndim != 1 or int(alias.numel()) != self.num_experts:
            raise ValueError(
                f"expert_alias_indices must be a 1-D mapping of length {self.num_experts}."
            )
        physical = alias.index_select(0, topk_indices.reshape(-1).long()).reshape_as(topk_indices)
        return physical, num_physical

    def _grouped_project(
        self,
        x_sorted: torch.Tensor,
        sorted_experts: torch.Tensor,
        num_physical: int,
    ) -> torch.Tensor:
        device = x_sorted.device
        total_assignments = int(x_sorted.shape[0])
        bin_edges = torch.arange(1, num_physical + 1, device=device, dtype=sorted_experts.dtype)
        offsets_i64 = torch.searchsorted(sorted_experts, bin_edges, right=False)

        # Primary CUDA path: jagged grouped_mm without any host synchronization.
        if (
            device.type == "cuda"
            and x_sorted.dtype in (torch.bfloat16, torch.float16)
        ):
            alignment = max(1, 16 // x_sorted.element_size())
            if self.hidden_size % alignment == 0:
                op = grouped_mm_op()
                if op is not None and _grouped_available(device):
                    offsets = offsets_i64.to(torch.int32)
                    a = self.lora_a.to(device=device, dtype=x_sorted.dtype)
                    b = self.lora_b.to(device=device, dtype=x_sorted.dtype)
                    grouped_a = a.transpose(-2, -1)
                    grouped_b = b.transpose(-2, -1)
                    padded_rank = (self.rank + alignment - 1) // alignment * alignment
                    rank_padding = padded_rank - self.rank
                    if rank_padding:
                        grouped_a = F.pad(grouped_a, (0, rank_padding))
                        grouped_b = F.pad(grouped_b, (0, 0, 0, rank_padding))
                    low_rank = x_sorted @ grouped_a if a.ndim == 2 else run_grouped_mm(op, x_sorted, grouped_a, offsets)
                    return run_grouped_mm(op, low_rank, grouped_b, offsets)

        # Round each expert to whole tiles. At most E * (stride - 1)
        # padding rows are needed, independent of routing skew.
        stride = max(1, total_assignments // num_physical)
        tiles = (total_assignments + num_physical * (stride - 1)) // stride
        counts = offsets_i64.diff(prepend=offsets_i64.new_zeros(1))
        tile_ends = ((counts + stride - 1) // stride).cumsum(0)
        tile_ids = torch.arange(tiles, device=device)
        experts = torch.searchsorted(tile_ends, tile_ids, right=True).clamp_max(num_physical - 1)
        padding = F.pad((tile_ends * stride - offsets_i64)[:-1], (1, 0))
        positions = torch.arange(total_assignments, device=device) + padding.index_select(0, sorted_experts)
        packed = x_sorted.new_zeros((tiles * stride, self.hidden_size))
        packed.index_copy_(0, positions, x_sorted)
        a = self.lora_a.to(x_sorted)
        b = self.lora_b.to(x_sorted).index_select(0, experts)
        low = (F.linear(packed, a).view(tiles, stride, self.rank) if a.ndim == 2 else
               torch.bmm(packed.view(tiles, stride, self.hidden_size), a.index_select(0, experts).transpose(1, 2)))
        projected = torch.bmm(low, b.transpose(1, 2))
        return projected.flatten(0, 1).index_select(0, positions)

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
        alias_key = f"{prefix}expert_alias_indices"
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
        current_alias = getattr(self, "expert_alias_indices", None)
        loaded_alias_raw = state_dict.get(alias_key)
        identity = torch.arange(self.num_experts, dtype=torch.int64)
        if loaded_alias_raw is not None:
            loaded_alias, _ = _validate_alias_indices(
                loaded_alias_raw,
                num_logical=self.num_experts,
                num_physical=int(self.lora_b.shape[0]),
            )
            expected_alias = (
                current_alias.detach().cpu().to(torch.int64)
                if current_alias is not None
                else identity
            )
            if not torch.equal(loaded_alias.cpu(), expected_alias):
                raise ValueError(
                    "PERFT-E state expert_alias_indices mismatch between checkpoint and adapter."
                )
        elif current_alias is not None and not torch.equal(
            current_alias.detach().cpu().to(torch.int64), identity
        ):
            raise ValueError(
                "PERFT-E checkpoint is missing expert_alias_indices required by aliased adapter."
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
        num_tokens = int(x_flat.shape[0])
        k_slots = int(topk_indices.shape[1])
        physical_indices, num_physical = self._resolve_physical_indices(topk_indices)
        flat_experts = physical_indices.reshape(-1).long()
        flat_tokens = (
            torch.arange(num_tokens, device=x_flat.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(num_tokens, k_slots)
            .reshape(-1)
        )
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, order)
        sorted_tokens = flat_tokens.index_select(0, order)
        x_sorted = x_flat.index_select(0, sorted_tokens)
        proj_sorted = self._grouped_project(x_sorted, sorted_experts, num_physical)

        inv_order = torch.empty_like(order)
        inv_order.scatter_(
            0,
            order,
            torch.arange(order.numel(), device=order.device, dtype=order.dtype),
        )
        out = _WeightedRoutes.apply(proj_sorted, topk_weights * scale, inv_order.view(num_tokens, k_slots))
        return out.to(dtype=hidden_states.dtype).reshape_as(hidden_states)
