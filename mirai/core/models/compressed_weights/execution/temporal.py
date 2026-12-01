"""Fixed-shape routed expert execution for temporal feature reuse."""

from __future__ import annotations

import torch

from .dispatch_preprocess import DispatchPlan
from ..quantization.quant import _dequantize_weight


class PackedTemporalExpertExecutor:
    """Compute masked, pre-combine features in canonical route-slot order."""

    supports_device_masked_skip = True

    def __init__(self, owner, plan: DispatchPlan) -> None:
        self.owner = owner
        self.plan = plan

    def _project(self, inputs: torch.Tensor, mask: torch.Tensor, key: str) -> torch.Tensor:
        from mirai.core.moe.runtime.routed_gemm_triton import masked_row_grouped_mm

        owner = self.owner
        output_width = int(owner.expert_weight_shape(key)[1])
        output = inputs.new_zeros((inputs.shape[0], output_width))
        chunk_size = int(owner.expert_dequant_chunk_size)
        for start in range(0, int(owner.num_experts), chunk_size):
            stop = min(start + chunk_size, int(owner.num_experts))
            quantized = getattr(owner, f"{key}_int8")[start:stop]
            scale = getattr(owner, f"{key}_scale")[start:stop]
            if quantized.device != inputs.device or scale.device != inputs.device:
                raise RuntimeError("Temporal feature reuse requires CUDA-resident packed weights.")
            weight = _dequantize_weight(
                quantized,
                scale,
                group_size=int(getattr(owner, f"{key}_group_size")),
                rotation=owner.expert_rotation(key),
                dtype=inputs.dtype,
                device=inputs.device,
            ).contiguous()
            masked_row_grouped_mm(
                inputs, weight, self.plan.offsets, mask, output, expert_start=start
            )
        return output

    def compute_misses(
        self, inputs: torch.Tensor, expert_ids: torch.Tensor, miss_mask: torch.Tensor
    ) -> torch.Tensor:
        del expert_ids
        order = self.plan.sort_positions
        sorted_inputs = inputs.index_select(0, order).contiguous()
        sorted_mask = miss_mask.index_select(0, order).contiguous()
        owner = self.owner
        gate = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("gate"))
        up = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("up"))
        hidden = owner._combine_expert_inputs(gate, up).contiguous()
        projected = self._project(hidden, sorted_mask, owner.projection_for_role("down"))
        return projected.index_select(0, self.plan.inverse_order)


__all__ = ["PackedTemporalExpertExecutor"]
