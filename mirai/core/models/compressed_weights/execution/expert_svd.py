"""Reference dispatch for physically ragged frozen SVD expert factors."""

from __future__ import annotations

from typing import Any

import torch

from mirai.core.moe.storage.physical_weights import PhysicalExpertPairSource


def _factor_pair(owner: Any, key: str, expert: int, device: torch.device):
    provider = owner._physical_weight_provider
    if not isinstance(provider, PhysicalExpertPairSource):
        raise TypeError("Expert SVD requires a physical factor-pair source.")
    cache = owner._expert_device_cache
    lease = None
    if cache.enabled:
        if cache.admission_policy != "mira_hot_stage" or device.type != "cuda":
            raise RuntimeError("Expert SVD device caching requires CUDA HOT/STAGE inference.")
        cache_key = cache.key(f"{owner._expert_device_cache_namespace}:{key}", expert, device)
        lease = cache.acquire(cache_key, wait_for_pending=True)
        if lease is not None:
            cache.record_transfer_request(requested_rows=1, hit_rows=1, miss_rows=0,
                                          unique_transferred_rows=0, transferred_bytes=0,
                                          coalesced=False, fallback=False)
            return lease.value, lease
    host = provider.physical_pair(key, expert)
    pair = tuple(t.detach().to(device=device, non_blocking=bool(t.device.type == "cpu" and t.is_pinned()))
                 for t in host)
    if cache.enabled:
        size = sum(t.numel() * t.element_size() for t in pair)
        cache.put(cache_key, pair)
        cache.record_transfer_request(requested_rows=1, hit_rows=0, miss_rows=1,
                                      unique_transferred_rows=1, transferred_bytes=size,
                                      coalesced=False, fallback=False)
    return pair, None


def _release(lease: Any, device: torch.device) -> None:
    if lease is not None:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        lease.release(event)


class _FrozenExpertSVDLinear(torch.autograd.Function):
    """Re-read frozen factors for dX rather than retaining them in autograd."""

    @staticmethod
    def forward(ctx, x, owner, key, expert):
        provider = owner._physical_weight_provider
        versions = None
        if x.requires_grad:
            sources = provider.physical_tensors(key)
            versions = tuple((id(t), t._version, t.data_ptr()) for t in sources)
        (u, vt), lease = _factor_pair(owner, key, expert, x.device)
        try:
            with torch.autocast(device_type=x.device.type, enabled=False):
                output = (x @ vt.to(dtype=x.dtype).transpose(0, 1)) @ u.to(dtype=x.dtype).transpose(0, 1)
        finally:
            _release(lease, x.device)
        ctx.owner, ctx.key, ctx.expert, ctx.input_dtype = owner, key, expert, x.dtype
        ctx.provider, ctx.versions = provider, versions
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.owner._physical_weight_provider is not ctx.provider:
            raise RuntimeError("Expert SVD provider changed between forward and backward.")
        sources = ctx.provider.physical_tensors(ctx.key)
        if tuple((id(t), t._version, t.data_ptr()) for t in sources) != ctx.versions:
            raise RuntimeError("Expert SVD factors changed between forward and backward.")
        (u, vt), lease = _factor_pair(ctx.owner, ctx.key, ctx.expert, grad_output.device)
        try:
            grad = grad_output.to(dtype=ctx.input_dtype)
            with torch.autocast(device_type=grad.device.type, enabled=False):
                dx = (grad @ u.to(dtype=ctx.input_dtype)) @ vt.to(dtype=ctx.input_dtype)
        finally:
            _release(lease, grad_output.device)
        return dx, None, None, None


def validate_expert_svd_dispatch(owner: Any, policy: Any) -> None:
    if (not owner.is_fully_loaded() or owner.has_logical_expert_aliases()
            or owner._expert_deletion_plan is not None or owner._expert_rotation_keys
            or owner._routed_adapter_gate is not None or owner._flexmoe_channel_mask is not None
            or owner._prototype_calibration_observer is not None
            or owner._whitening_calibration_observer is not None or owner._flexmoe_taylor_observer is not None
            or owner.active_routed_output_observer() is not None
            or owner.active_routed_intermediate_observer() is not None
            or getattr(owner, "_microbatch_weight_cache", None) is not None
            or not owner.expert_mlp_spec.uses_gated_product):
        raise RuntimeError("Expert SVD requires unaliased gated experts without masks or observers.")
    if (policy.moe_expert_autograd != "standard" or policy.moe_routed_gemm != "disabled"
            or policy.kernel_backend not in {"auto", "torch"}
            or policy.moe_gemm_backend not in {"auto", "bmm"}
            or any(value not in {"", "auto", "bmm"} for value in (
                policy.moe_gemm_backend_forward, policy.moe_gemm_backend_dx, policy.moe_gemm_backend_dw))
            or policy.moe_activation_backend != "torch" or policy.moe_dispatch_counting_sort
            or policy.moe_fused_gated_mlp or policy.pact_nvfp4_dataflow or policy.sharq_activation_decomp
            or policy.quant_grid_rotation_mode != "off" or policy.packed_bitplane_streaming):
        raise RuntimeError("Expert SVD requires the standard reference expert executor.")
    if owner._expert_device_cache.enabled and owner._expert_device_cache.admission_policy != "mira_hot_stage":
        raise RuntimeError("Expert SVD supports device caching only with HOT/STAGE.")


def _expert(owner: Any, x: torch.Tensor, expert: int) -> torch.Tensor:
    def project(role: str, rows: torch.Tensor) -> torch.Tensor:
        key = owner.projection_for_role(role)
        result = _FrozenExpertSVDLinear.apply(rows, owner, key, expert)
        adapter = owner.expert_lora[key] if key in owner.expert_lora else None
        return result if adapter is None else result + adapter(rows, expert_idx=expert)

    gate, up = project("gate", x), project("up", x)
    return project("down", owner._combine_expert_inputs(gate, up))


def run_expert_svd_routed(owner: Any, tokens: torch.Tensor, scores: torch.Tensor,
                          indices: torch.Tensor, policy: Any) -> torch.Tensor:
    validate_expert_svd_dispatch(owner, policy)
    if (tokens.ndim != 2 or indices.ndim != 2 or scores.shape != indices.shape
            or indices.shape[0] != tokens.shape[0] or indices.device != tokens.device or scores.device != tokens.device
            or indices.dtype not in (torch.int32, torch.int64) or indices.shape[1] < 1):
        raise ValueError("Expert SVD requires token-major scores and integer routes on the token device.")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= owner.num_experts):
        raise ValueError("Expert SVD route index is out of range.")
    anchor = tokens.reshape(-1)[:0].sum().float() + scores.reshape(-1)[:0].sum().float()
    output = torch.zeros_like(tokens, dtype=torch.float32) + anchor
    for expert in range(owner.num_experts):
        positions = torch.nonzero(indices == expert, as_tuple=False)
        if positions.numel() == 0:
            continue
        token_ids, slots = positions[:, 0], positions[:, 1]
        value = _expert(owner, tokens.index_select(0, token_ids), expert)
        output = output.index_add(0, token_ids, value.float() * scores[token_ids, slots].float().unsqueeze(1))
    return output.to(dtype=tokens.dtype)


def run_expert_svd_sorted(owner: Any, tokens: torch.Tensor, counts: torch.Tensor, policy: Any) -> torch.Tensor:
    validate_expert_svd_dispatch(owner, policy)
    count_list = [int(value) for value in counts.detach().cpu().tolist()]
    if len(count_list) != owner.num_experts or any(value < 0 for value in count_list) or sum(count_list) != len(tokens):
        raise ValueError("Expert SVD sorted counts must cover the token rows.")
    parts = torch.split(tokens, count_list)
    output = [_expert(owner, rows, expert) for expert, rows in enumerate(parts) if rows.numel()]
    return torch.cat(output, dim=0) if output else tokens.clone()
