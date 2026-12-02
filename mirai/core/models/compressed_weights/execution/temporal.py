"""Fixed-shape routed expert execution for temporal feature reuse."""

from __future__ import annotations

import torch

from .dispatch_preprocess import DispatchPlan
from ..quantization.quant import _dequantize_weight


class PackedTemporalExpertExecutor:
    """Compute masked, pre-combine features in canonical route-slot order."""

    supports_device_masked_skip = True

    def __init__(self, owner, plan: DispatchPlan, host_sources=None, cpu_max_misses: int = 0) -> None:
        self.owner = owner
        self.plan = plan
        self.host_sources = host_sources
        self.cpu_max_misses = cpu_max_misses

    def _offloaded_batch(self, key: str, start: int, stop: int, device: torch.device):
        """Gather a fixed expert range while pinning cached operands through the copy."""
        cache = self.owner._expert_device_cache
        source = self.host_sources[key]
        stream = torch.cuda.current_stream(device)
        parts = []
        leases = []
        hits = 0
        moved = 0
        fallback = False
        try:
            for expert in range(start, stop):
                cache_key = cache.key(
                    f"{self.owner._expert_device_cache_namespace}:{key}", expert, device
                )
                lease = cache.acquire(cache_key, wait_for_pending=True)
                if lease is not None:
                    hits += 1
                else:
                    host = (source[0][expert], source[1][expert])
                    moved += sum(value.numel() * value.element_size() for value in host)
                    cache.prefetch(cache_key, lambda host=host: host, device=device, stream=stream)
                    lease = cache.acquire(cache_key, wait_for_pending=True)
                    if lease is None:
                        fallback = True
                        parts.append(tuple(value.to(device=device, non_blocking=True) for value in host))
                        continue
                leases.append(lease)
                parts.append(lease.value)
            quantized = torch.stack([pair[0] for pair in parts])
            scale = torch.stack([pair[1] for pair in parts])
            cache.record_transfer_request(
                requested_rows=stop - start, hit_rows=hits, miss_rows=stop - start - hits,
                unique_transferred_rows=stop - start - hits, transferred_bytes=moved,
                coalesced=False, fallback=fallback,
            )
            return quantized, scale
        finally:
            if leases:
                fence = torch.cuda.Event()
                fence.record(stream)
                for lease in leases:
                    lease.release(fence)

    def _project(self, inputs: torch.Tensor, mask: torch.Tensor, key: str,
                 active_experts: list[int] | None = None) -> torch.Tensor:
        from mirai.core.moe.runtime.routed_gemm_triton import masked_row_grouped_mm

        owner = self.owner
        output_width = int(owner.expert_weight_shape(key)[1])
        output = inputs.new_zeros((inputs.shape[0], output_width))
        chunk_size = int(owner.expert_dequant_chunk_size)
        ranges = ((start, min(start + chunk_size, int(owner.num_experts)))
                  for start in range(0, int(owner.num_experts), chunk_size))
        if active_experts is not None:
            ranges = ((expert, expert + 1) for expert in active_experts)
        for start, stop in ranges:
            if self.host_sources is None:
                quantized = getattr(owner, f"{key}_int8")[start:stop]
                scale = getattr(owner, f"{key}_scale")[start:stop]
            else:
                quantized, scale = self._offloaded_batch(key, start, stop, inputs.device)
            if quantized.device != inputs.device or scale.device != inputs.device:
                raise RuntimeError("Temporal feature reuse requires packed weights on the compute device.")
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

    def _cpu_reference(self, inputs: torch.Tensor, mask: torch.Tensor):
        """Synchronizing reference for bounded per-expert CPU misses."""
        if self.host_sources is None or not 1 <= self.cpu_max_misses <= 10:
            raise RuntimeError("CPU temporal misses require pinned offloaded expert weights.")
        owner = self.owner
        output_width = int(owner.expert_weight_shape(owner.projection_for_role("down"))[1])
        staging_bytes = (inputs.numel() * inputs.element_size()
                         + inputs.shape[0] * output_width * inputs.element_size()
                         + mask.numel() * mask.element_size()
                         + self.plan.offsets.numel() * self.plan.offsets.element_size())
        if staging_bytes > 64 * 1024 * 1024:
            raise MemoryError("Temporal CPU reference staging exceeds 64 MiB.")
        host_inputs = torch.empty_like(inputs, device="cpu", pin_memory=True)
        host_mask = torch.empty_like(mask, device="cpu", pin_memory=True)
        host_offsets = torch.empty_like(self.plan.offsets, device="cpu", pin_memory=True)
        host_inputs.copy_(inputs, non_blocking=True)
        host_mask.copy_(mask, non_blocking=True)
        host_offsets.copy_(self.plan.offsets, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(inputs.device))
        event.synchronize()
        offsets = [0, *host_offsets.tolist()]
        output = torch.zeros((inputs.shape[0], output_width), dtype=inputs.dtype,
                             device="cpu", pin_memory=True)
        gpu_experts = []
        for expert, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
            segment = host_mask[start:stop]
            count = int(segment.sum().item())
            if not count:
                continue
            if count > self.cpu_max_misses:
                gpu_experts.append(expert)
                continue
            positions = torch.nonzero(segment, as_tuple=False).reshape(-1).add_(start)
            x = host_inputs.index_select(0, positions)

            def project(role: str, values: torch.Tensor, expert_idx: int = expert) -> torch.Tensor:
                key = owner.projection_for_role(role)
                pair = self.host_sources[key]
                weight = _dequantize_weight(
                    pair[0][expert_idx], pair[1][expert_idx],
                    group_size=int(getattr(owner, f"{key}_group_size")),
                    dtype=values.dtype, device=torch.device("cpu"),
                )
                return torch.nn.functional.linear(values, weight)

            hidden = owner._combine_expert_inputs(project("gate", x), project("up", x))
            output.index_copy_(0, positions, project("down", hidden))
        return output, gpu_experts

    def compute_misses(
        self, inputs: torch.Tensor, expert_ids: torch.Tensor, miss_mask: torch.Tensor
    ) -> torch.Tensor:
        del expert_ids
        order = self.plan.sort_positions
        sorted_inputs = inputs.index_select(0, order).contiguous()
        sorted_mask = miss_mask.index_select(0, order).contiguous()
        owner = self.owner
        host_output, active = (self._cpu_reference(sorted_inputs, sorted_mask)
                               if self.cpu_max_misses else (None, None))
        gate = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("gate"), active)
        up = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("up"), active)
        hidden = owner._combine_expert_inputs(gate, up).contiguous()
        projected = self._project(hidden, sorted_mask, owner.projection_for_role("down"), active)
        if host_output is not None:
            projected = projected + host_output.to(device=inputs.device, non_blocking=True)
        return projected.index_select(0, self.plan.inverse_order)


__all__ = ["PackedTemporalExpertExecutor"]
