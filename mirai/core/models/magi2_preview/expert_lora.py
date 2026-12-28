"""Compact factor rows for the MAGI-2 per-expert projection path."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from mirai.core.models.adapters.lora_allocation import lora_scale
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA


def expert_lora_options(params):
    basis = params.get("expert_lora_basis", "independent")
    interval = params.get("expert_lora_update_interval", 1)
    if basis not in ("independent", "frozen", "shared", "shared_frozen"):
        raise ValueError("MAGI-2 expert_lora_basis must be independent, frozen, shared or shared_frozen.")
    if type(interval) is not int or interval < 1:
        raise ValueError("MAGI-2 expert_lora_update_interval must be a positive integer.")
    return basis, interval


class Magi2ExpertLoRA(ActiveExpertLoRA):
    _expert_rows: dict[int, int] | None = None
    shared_lora_a = False
    update_enabled = True

    def __init__(self, *, basis="independent", **kwargs):
        self.shared_lora_a = basis in ("shared", "shared_frozen")
        super().__init__(**kwargs)
        if basis in ("frozen", "shared_frozen"):
            self.lora_a.requires_grad_(False)

    def _initial_a_rows(self, num_experts):
        return 1 if self.shared_lora_a else num_experts

    def _projection_factors(self, row):
        a = self.lora_a if self.lora_a.ndim == 2 else self.lora_a[0 if self.shared_lora_a else row]
        b = self.lora_b[row]
        return (a, b) if self.update_enabled else (a.detach(), b.detach())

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
        if not self.shared_lora_a:
            self.lora_a = nn.Parameter(self.lora_a.detach().index_select(0, a_ids),
                                       requires_grad=self.lora_a.requires_grad)
        self.lora_b = nn.Parameter(self.lora_b.detach().index_select(0, b_ids))
        self._expert_rows = rows

    def _factor_row(self, expert_idx: int) -> int:
        if self._expert_rows is None:
            return expert_idx
        return self._expert_rows[expert_idx]

    def active_expert_ids(self) -> list[int]:
        if self._expert_rows is not None:
            return list(self._expert_rows)
        return super().active_expert_ids()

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
        contiguous = factors == tuple(range(factors[0], factors[0] + count))

        def select(factor):
            if not self.update_enabled:
                factor = factor.detach()
            if contiguous:
                return factor.narrow(0, factors[0], count)
            return factor.index_select(0, ids(factors, factor.device))

        b = select(self.lora_b)
        if self.shared_lora_a:
            a = self.lora_a if self.update_enabled else self.lora_a.detach()
            basis = a if a.ndim == 2 else a[0]
            low = torch.nn.functional.linear(x.reshape(-1, x.shape[-1]), basis.to(x)).view(count, -1, self.rank)
        else:
            a = select(self.lora_a)
            low = torch.bmm(x.reshape(count, -1, x.shape[-1]), a.to(x).transpose(1, 2))
        low = self._apply_timestep_rank_mask(low)
        if self._expert_selection_active:
            mask = self.active_expert_mask
            low = low * mask.index_select(0, ids(groups, mask.device)).to(low).view(count, 1, 1)
        scale = lora_scale(self._alpha(), self.rank, use_rslora=self.use_rslora) * self._lora_scale * self._rank_schedule_scale
        return low, b.to(x).transpose(1, 2), scale
