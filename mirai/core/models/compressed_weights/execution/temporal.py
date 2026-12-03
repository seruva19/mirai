"""Fixed-shape routed expert execution for temporal feature reuse."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .dispatch_preprocess import DispatchPlan
from ..quantization.quant import _dequantize_weight


@dataclass(frozen=True)
class _CpuMissLayout:
    positions: torch.Tensor
    counts: torch.Tensor
    gpu_mask: torch.Tensor
    scatter_positions: torch.Tensor
    experts: torch.Tensor


@dataclass(frozen=True)
class _CpuMissTransfer:
    stream: torch.cuda.Stream
    ready: torch.cuda.Event
    inputs: torch.Tensor
    experts: torch.Tensor
    output: torch.Tensor
    layout: _CpuMissLayout


def _cpu_miss_layout(
    plan: DispatchPlan, sorted_mask: torch.Tensor, sorted_experts: torch.Tensor, limit: int,
) -> _CpuMissLayout:
    """Select sorted misses with a fixed upper bound and no host-dependent shape."""
    rows = int(sorted_mask.numel())
    experts = int(plan.offsets.numel())
    bound = min(rows, experts * limit)
    prefix = torch.cat((
        torch.zeros(1, dtype=torch.int64, device=sorted_mask.device),
        sorted_mask.to(torch.int64).cumsum(0),
    ))
    counts = prefix.index_select(0, plan.offsets.to(torch.int64)) - prefix.index_select(0, plan.starts)
    cpu_counts = torch.where(counts <= limit, counts, torch.zeros_like(counts))
    eligible = sorted_mask & (counts.index_select(0, sorted_experts.to(torch.int64)) <= limit)
    gpu_mask = (sorted_mask & ~eligible).contiguous()

    slots = torch.arange(rows, dtype=torch.int64, device=sorted_mask.device)
    ranks = eligible.to(torch.int64).cumsum(0) - 1
    destinations = torch.where(eligible, ranks, slots + bound)
    positions = torch.zeros(bound + rows, dtype=torch.int64, device=sorted_mask.device)
    positions.scatter_(0, destinations, slots)
    positions = positions[:bound]
    candidate_slots = torch.arange(bound, dtype=torch.int64, device=sorted_mask.device)
    valid = candidate_slots < cpu_counts.sum()
    scatter_positions = torch.where(valid, positions, candidate_slots + rows)
    experts_by_candidate = sorted_experts.to(torch.int64).index_select(0, positions)
    experts_by_candidate = torch.where(valid, experts_by_candidate, -1)
    return _CpuMissLayout(positions, cpu_counts, gpu_mask, scatter_positions, experts_by_candidate)


def _cpu_staging_bytes(inputs: torch.Tensor, experts: int, limit: int, output_width: int) -> int:
    bound = min(int(inputs.shape[0]), experts * limit)
    return bound * ((int(inputs.shape[1]) + output_width) * inputs.element_size() + 8)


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

    def _enqueue_cpu_transfer(
        self, inputs: torch.Tensor, mask: torch.Tensor, sorted_experts: torch.Tensor,
    ) -> _CpuMissTransfer:
        if self.host_sources is None or not 1 <= self.cpu_max_misses <= 10:
            raise RuntimeError("CPU temporal misses require pinned offloaded expert weights.")
        output_width = int(self.owner.expert_weight_shape(self.owner.projection_for_role("down"))[1])
        experts = int(self.plan.offsets.numel())
        if _cpu_staging_bytes(inputs, experts, self.cpu_max_misses, output_width) > 64 * 1024 * 1024:
            raise MemoryError("Temporal CPU reference staging exceeds 64 MiB.")
        layout = _cpu_miss_layout(self.plan, mask, sorted_experts, self.cpu_max_misses)
        bound = int(layout.positions.numel())
        host_inputs = torch.empty((bound, inputs.shape[1]), dtype=inputs.dtype, pin_memory=True)
        host_experts = torch.empty_like(layout.experts, device="cpu", pin_memory=True)
        host_output = torch.zeros((bound, output_width), dtype=inputs.dtype, pin_memory=True)
        candidates = inputs.index_select(0, layout.positions)
        stream = torch.cuda.Stream(device=inputs.device)
        stream.wait_stream(torch.cuda.current_stream(inputs.device))
        ready = torch.cuda.Event()
        candidates.record_stream(stream)
        layout.experts.record_stream(stream)
        try:
            with torch.cuda.stream(stream):
                host_inputs.copy_(candidates, non_blocking=True)
                host_experts.copy_(layout.experts, non_blocking=True)
                ready.record(stream)
        except BaseException:
            try:
                stream.synchronize()
            except BaseException:
                pass
            raise
        return _CpuMissTransfer(stream, ready, host_inputs, host_experts, host_output, layout)

    def _cpu_reference(self, transfer: _CpuMissTransfer) -> None:
        """Run the compact expert groups after their D2H event completes."""
        transfer.ready.synchronize()
        owner = self.owner
        experts = transfer.experts.tolist()
        start = 0
        while start < len(experts) and experts[start] >= 0:
            expert = experts[start]
            stop = start + 1
            while stop < len(experts) and experts[stop] == expert:
                stop += 1
            x = transfer.inputs[start:stop]

            def project(role: str, values: torch.Tensor, expert_idx: int = expert) -> torch.Tensor:
                key = owner.projection_for_role(role)
                pair = self.host_sources[key]
                weight = _dequantize_weight(
                    pair[0][expert_idx], pair[1][expert_idx],
                    group_size=int(getattr(owner, f"{key}_group_size")),
                    rotation=owner.expert_rotation(key),
                    dtype=values.dtype, device=torch.device("cpu"),
                )
                return torch.nn.functional.linear(values, weight)

            hidden = owner._combine_expert_inputs(project("gate", x), project("up", x))
            transfer.output[start:stop].copy_(project("down", hidden))
            start = stop

    @staticmethod
    def _return_cpu_output(transfer: _CpuMissTransfer, device: torch.device) -> torch.Tensor:
        """Complete the compact H2D before releasing its pinned source."""
        complete = torch.cuda.Event()
        try:
            with torch.cuda.stream(transfer.stream):
                output = torch.empty_like(transfer.output, device=device)
                output.copy_(transfer.output, non_blocking=True)
                complete.record(transfer.stream)
            complete.synchronize()
        except BaseException:
            try:
                transfer.stream.synchronize()
            except BaseException:
                pass
            raise
        compute_stream = torch.cuda.current_stream(device)
        compute_stream.wait_event(complete)
        output.record_stream(compute_stream)
        return output

    def compute_misses(
        self, inputs: torch.Tensor, expert_ids: torch.Tensor, miss_mask: torch.Tensor
    ) -> torch.Tensor:
        order = self.plan.sort_positions
        sorted_inputs = inputs.index_select(0, order).contiguous()
        sorted_mask = miss_mask.index_select(0, order).contiguous()
        owner = self.owner
        if self.cpu_max_misses and (self.host_sources is None or not 1 <= self.cpu_max_misses <= 10):
            raise RuntimeError("CPU temporal misses require pinned offloaded expert weights.")
        if self.cpu_max_misses and not sorted_inputs.shape[0]:
            width = int(owner.expert_weight_shape(owner.projection_for_role("down"))[1])
            return inputs.new_empty((0, width))
        transfer = None
        if self.cpu_max_misses:
            sorted_experts = expert_ids.index_select(0, order).contiguous()
            transfer = self._enqueue_cpu_transfer(sorted_inputs, sorted_mask, sorted_experts)
            sorted_mask = transfer.layout.gpu_mask
        try:
            gate = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("gate"))
            up = self._project(sorted_inputs, sorted_mask, owner.projection_for_role("up"))
            hidden = owner._combine_expert_inputs(gate, up).contiguous()
            projected = self._project(hidden, sorted_mask, owner.projection_for_role("down"))
        except BaseException:
            if transfer is not None:
                try:
                    transfer.ready.synchronize()
                except BaseException:
                    pass
            raise
        if transfer is not None:
            try:
                self._cpu_reference(transfer)
            except BaseException:
                try:
                    transfer.stream.synchronize()
                except BaseException:
                    pass
                raise
            host_output = self._return_cpu_output(transfer, inputs.device)
            padding = projected.new_zeros((host_output.shape[0], projected.shape[1]))
            projected = torch.cat((projected, padding), dim=0)
            projected.index_copy_(0, transfer.layout.scatter_positions, host_output)
            projected = projected[:sorted_inputs.shape[0]]
        return projected.index_select(0, self.plan.inverse_order)


__all__ = ["PackedTemporalExpertExecutor"]
