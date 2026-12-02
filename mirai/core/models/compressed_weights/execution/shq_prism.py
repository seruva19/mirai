"""Reference expert execution over SHq/Prism frozen weight artifacts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..quantization.shq_prism_int8mx import prism_affine_int4, prism_rotate


class _FrozenSHQPrismLinear(torch.autograd.Function):
    """Reconstruct the frozen weight again for dX instead of saving it."""

    @staticmethod
    def forward(ctx, inputs, owner, key, expert):
        provider = owner._physical_weight_provider
        guard = provider.weight_guard(key) if inputs.requires_grad else None
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            if provider.activation_int4:
                rotation = provider.prism_rotation(key, device=inputs.device)
                weight = provider.materialize_rotated_expert(key, expert, dtype=inputs.dtype, device=inputs.device)
                rows = prism_affine_int4(prism_rotate(inputs, rotation), rotation.group_size)
                work_dtype = torch.float32 if inputs.dtype in (torch.float16, torch.bfloat16) else inputs.dtype
                output = (rows.to(work_dtype) @ weight.to(work_dtype).T).to(inputs.dtype)
            else:
                weight = provider.materialize_expert(key, expert, dtype=inputs.dtype, device=inputs.device)
                output = F.linear(inputs, weight)
        ctx.owner, ctx.provider = owner, provider
        ctx.key, ctx.expert, ctx.input_dtype, ctx.guard = key, expert, inputs.dtype, guard
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.owner._physical_weight_provider is not ctx.provider:
            raise RuntimeError("SHq/Prism provider changed between forward and backward.")
        if ctx.provider.weight_guard(ctx.key) != ctx.guard:
            raise RuntimeError("SHq/Prism packed weights changed between forward and backward.")
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            if ctx.provider.activation_int4:
                rotation = ctx.provider.prism_rotation(ctx.key, device=grad_output.device)
                weight = ctx.provider.materialize_rotated_expert(
                    ctx.key, ctx.expert, dtype=ctx.input_dtype, device=grad_output.device,
                )
                work_dtype = torch.float32 if ctx.input_dtype in (torch.float16, torch.bfloat16) else ctx.input_dtype
                grad_rotated = (grad_output.to(work_dtype) @ weight.to(work_dtype)).to(ctx.input_dtype)
                grad_input = prism_rotate(grad_rotated, rotation, inverse=True)
            else:
                weight = ctx.provider.materialize_expert(
                    ctx.key, ctx.expert, dtype=ctx.input_dtype, device=grad_output.device,
                )
                grad_input = grad_output.to(dtype=ctx.input_dtype) @ weight
        return grad_input, None, None, None


def _validate(owner: Any, policy: Any) -> None:
    if (not owner.is_fully_loaded() or owner._quant_format != "int8"
            or owner.expert_weight_access != "active_dequant"
            or owner.has_logical_expert_aliases() or owner._expert_deletion_plan is not None
            or owner._expert_rotation_keys or owner._routed_adapter_gate is not None
            or owner._flexmoe_channel_mask is not None or owner._prototype_calibration_observer is not None
            or owner._whitening_calibration_observer is not None or owner._flexmoe_taylor_observer is not None
            or owner.active_routed_output_observer() is not None
            or owner.active_routed_intermediate_observer() is not None
            or owner._expert_device_cache.enabled or getattr(owner, "_microbatch_weight_cache", None) is not None
            or getattr(owner, "_temporal_expert_run", None) is not None
            or not owner.expert_mlp_spec.uses_gated_product):
        raise RuntimeError("SHq/Prism requires active_dequant unaliased gated experts without caches or observers.")
    if (policy.moe_expert_autograd != "standard" or policy.moe_routed_gemm != "disabled"
            or policy.kernel_backend not in {"auto", "torch"}
            or policy.moe_gemm_backend not in {"auto", "bmm"}
            or any(value not in {"", "auto", "bmm"} for value in (
                policy.moe_gemm_backend_forward, policy.moe_gemm_backend_dx, policy.moe_gemm_backend_dw))
            or policy.moe_activation_backend != "torch" or policy.moe_dispatch_counting_sort
            or policy.moe_dispatch != "vectorized" or policy.moe_dispatch_preprocess != "host"
            or policy.pytorch_grouped_mm_dw or policy.pytorch_scaled_addmm
            or policy.moe_fused_gated_mlp or policy.pact_nvfp4_dataflow or policy.sharq_activation_decomp
            or policy.quant_grid_rotation_mode != "off" or policy.packed_bitplane_streaming):
        raise RuntimeError("SHq/Prism requires the standard reference expert executor.")


def _expert(owner: Any, inputs: torch.Tensor, expert: int) -> torch.Tensor:
    def project(role: str, rows: torch.Tensor) -> torch.Tensor:
        key = owner.projection_for_role(role)
        value = _FrozenSHQPrismLinear.apply(rows, owner, key, expert)
        adapter = owner.expert_lora[key] if key in owner.expert_lora else None
        return value if adapter is None else value + adapter(rows, expert_idx=expert)

    gate, up = project("gate", inputs), project("up", inputs)
    return project("down", owner._combine_expert_inputs(gate, up))


def run_shq_prism_routed(owner: Any, tokens: torch.Tensor, scores: torch.Tensor,
                         indices: torch.Tensor, policy: Any) -> torch.Tensor:
    _validate(owner, policy)
    if (tokens.ndim != 2 or not tokens.is_floating_point() or indices.ndim != 2
            or scores.shape != indices.shape or not scores.is_floating_point()
            or indices.shape[0] != tokens.shape[0] or indices.shape[1] < 1
            or indices.device != tokens.device or scores.device != tokens.device
            or indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("SHq/Prism requires floating tokens and scores with token-major integer routes.")
    if tokens.shape[1] != owner.expert_weight_shape("w1")[2]:
        raise ValueError("SHq/Prism input width does not match the expert topology.")
    if indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= owner.num_experts):
        raise ValueError("SHq/Prism route index is out of range.")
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


def run_shq_prism_sorted(owner: Any, tokens: torch.Tensor, counts: torch.Tensor, policy: Any) -> torch.Tensor:
    _validate(owner, policy)
    if tokens.ndim != 2 or not tokens.is_floating_point() or tokens.shape[1] != owner.expert_weight_shape("w1")[2]:
        raise ValueError("SHq/Prism sorted tokens must have the expert input width.")
    if counts.ndim != 1 or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("SHq/Prism sorted counts must be an integer vector.")
    count_list = [int(value) for value in counts.detach().cpu().tolist()]
    if len(count_list) != owner.num_experts or any(value < 0 for value in count_list) or sum(count_list) != len(tokens):
        raise ValueError("SHq/Prism sorted counts must cover the token rows.")
    parts = torch.split(tokens, count_list)
    output = [_expert(owner, rows, expert) for expert, rows in enumerate(parts) if rows.numel()]
    return torch.cat(output, dim=0) if output else tokens.clone()
