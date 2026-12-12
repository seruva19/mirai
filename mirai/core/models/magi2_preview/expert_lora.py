"""Compact factor rows for the MAGI-2 per-expert projection path."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from mirai.core.models.adapters.lora_allocation import lora_scale
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA


class Magi2ExpertLoRA(ActiveExpertLoRA):
    _expert_rows: dict[int, int] | None = None

    def set_active_experts(self, expert_ids: Iterable[int]) -> None:
        ids = sorted(set(expert_ids))
        if self._expert_rows is not None and ids != list(self._expert_rows):
            raise ValueError("MAGI-2 compact LoRA selection cannot change after optimizer binding.")
        super().set_active_experts(ids)

    def compact_selected_experts(self, ids: list[int]) -> None:
        if not ids or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= self.active_expert_mask.numel():
            raise ValueError("MAGI-2 compact LoRA requires sorted, unique, in-range expert IDs.")
        rows = {expert: row for row, expert in enumerate(ids)}
        if self._expert_rows is not None:
            if rows != self._expert_rows:
                raise ValueError("MAGI-2 compact LoRA selection cannot change after optimizer binding.")
            return
        self.set_active_experts(ids)
        a_ids = torch.tensor(ids, device=self.lora_a.device)
        b_ids = a_ids.to(self.lora_b.device)
        self.lora_a = nn.Parameter(self.lora_a.detach().index_select(0, a_ids))
        self.lora_b = nn.Parameter(self.lora_b.detach().index_select(0, b_ids))
        self._expert_rows = rows

    def _factor_row(self, expert_idx: int) -> int:
        if self._expert_rows is None:
            return expert_idx
        return self._expert_rows[expert_idx]

    def compact_expert_ids(self) -> tuple[int, ...] | None:
        return tuple(self._expert_rows) if self._expert_rows is not None else None

    def supports_grouped_update(self) -> bool:
        """Only batch independent deterministic projections without per-call hooks."""
        return not (
            self._activation_calibration_observer is not None or self._tc_gate_hypernet is not None
            or self.has_condenser() or self._lora_fa_enabled or self._forward_hooks or self._forward_pre_hooks
            or self._backward_hooks or self._backward_pre_hooks
            or (self.training and (self._rank_dropout or self._lora_parameter_dropout))
        )

    def prepare_grouped_update(self, x: torch.Tensor, groups: tuple[int, ...], indices: dict):
        """Project equal-length active groups while the frozen read is in flight."""
        def ids(rows, device):
            key = (rows, device)
            if key not in indices:
                indices[key] = torch.tensor(rows, device="cpu").to(device, non_blocking=True)
            return indices[key]

        factors = tuple(self._factor_row(i) for i in groups)
        count = len(groups)
        if factors == tuple(range(factors[0], factors[0] + count)):
            a = self.lora_a.narrow(0, factors[0], count)
            b = self.lora_b.narrow(0, factors[0], count)
        else:
            a = self.lora_a.index_select(0, ids(factors, self.lora_a.device))
            b = self.lora_b.index_select(0, ids(factors, self.lora_b.device))
        low = torch.bmm(x.reshape(count, -1, x.shape[-1]), a.to(x).transpose(1, 2))
        low = self._apply_timestep_rank_mask(low)
        if self._expert_selection_active:
            mask = self.active_expert_mask
            low = low * mask.index_select(0, ids(groups, mask.device)).to(low).view(count, 1, 1)
        scale = lora_scale(self._alpha(), self.rank, use_rslora=self.use_rslora) * self._lora_scale * self._rank_schedule_scale
        return low, b.to(x).transpose(1, 2), scale
