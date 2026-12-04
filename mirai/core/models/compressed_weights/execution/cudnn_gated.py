"""Bounded resident compressed-expert execution with the cuDNN gated producer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.cudnn_gated_moe import (
    _FP4_STAGING_LIMIT_BYTES,
    CudnnBf16GatedKernel,
    CudnnFP4Group,
    CudnnPackedFP4GatedKernel,
    cudnn_fp4_staging_bytes,
)
from mirai.core.moe.runtime.fused_gated_moe import GatedKernelMode, run_gated_kernel

from .flashinfer_moe import (
    _nvfp4_projection_view,
    _projection_view,
    _source_nvfp4_projection,
    _source_projection,
)


def _validate_gated_routed(
    owner,
    tokens,
    top_scores,
    top_indices,
    policy,
    *,
    backend_name: str,
    backend_values: frozenset[str],
    capabilities: frozenset[tuple[int, int]],
    capability_label: str,
    quant_formats: frozenset[str],
    residency_error: str,
    shape_error: str,
    intermediate_multiple: int,
    input_multiple: int,
):
    backend = str(policy.moe_fused_gated_mlp_backend).strip().lower()
    if backend not in backend_values:
        raise RuntimeError(f"{backend_name} gated experts received incompatible backend {backend!r}")
    if torch.is_grad_enabled():
        raise RuntimeError(f"{backend_name} gated experts require torch.no_grad() or inference_mode()")
    if tokens.device.type != "cuda" or tokens.dtype != torch.bfloat16 or tokens.ndim != 2:
        raise ValueError(f"{backend_name} gated experts require CUDA BF16 [tokens, hidden] input")
    if tuple(torch.cuda.get_device_capability(tokens.device)) not in capabilities:
        raise RuntimeError(f"{backend_name} gated experts require {capability_label}")
    with torch.cuda.device(tokens.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{backend_name} gated experts do not support CUDA graph capture")
    if (top_indices.ndim != 2 or top_scores.shape != top_indices.shape
            or top_indices.shape[0] != tokens.shape[0] or top_indices.shape[1] <= 0
            or top_indices.device != tokens.device or top_indices.dtype not in (torch.int32, torch.int64)
            or top_scores.device != tokens.device or not top_scores.is_floating_point()):
        raise ValueError(
            f"{backend_name} gated experts need integer indices and floating scores on the token device"
        )
    if top_indices.numel() and (int(top_indices.min()) < 0 or int(top_indices.max()) >= owner.num_experts):
        raise ValueError(f"{backend_name} gated expert index is out of range")
    if (owner._quant_format not in quant_formats or not owner.is_fully_loaded()
            or owner.expert_weight_access not in {"active_dequant", "chunked_dequant"}
            or owner._packed_source is not None or owner._physical_weight_provider is not None
            or owner.has_logical_expert_aliases() or owner.has_ragged_intermediate_widths()
            or owner._expert_deletion_plan is not None or owner._expert_rotation_keys
            or owner._routed_adapter_gate is not None or owner._flexmoe_channel_mask is not None
            or owner._prototype_calibration_observer is not None or owner._whitening_calibration_observer is not None
            or owner._flexmoe_taylor_observer is not None or owner.active_routed_output_observer() is not None
            or owner.active_routed_intermediate_observer() is not None
            or getattr(owner, "_temporal_expert_run", None) is not None
            or getattr(owner, "_microbatch_weight_cache", None) is not None
            or owner._expert_device_cache.enabled
            or owner._expert_device_cache.admission_policy in {"oled_temporal", "mira_hot_stage"}
            or len(owner.expert_lora)):
        raise RuntimeError(residency_error)
    if (not owner.expert_mlp_spec.uses_gated_product
            or owner.expert_mlp_spec.activation not in {"silu", "swiglu7"}
            or policy.moe_expert_autograd != "standard" or policy.moe_routed_gemm != "disabled"
            or policy.kernel_backend not in {"auto", "torch"} or policy.moe_gemm_backend != "auto"
            or any((policy.moe_gemm_backend_forward, policy.moe_gemm_backend_dx, policy.moe_gemm_backend_dw))
            or policy.moe_dispatch != "vectorized" or policy.moe_dispatch_preprocess != "host"
            or policy.moe_dispatch_counting_sort or policy.moe_activation_backend != "torch"
            or policy.pytorch_grouped_mm_dw or policy.pytorch_scaled_addmm):
        raise RuntimeError(
            f"{backend_name} gated experts require SiLU/SwiGLU7 without other expert execution overrides"
        )

    roles = ("gate", "up", "down")
    names = tuple(owner.projection_for_role(role) for role in roles)
    shapes = tuple(owner.expert_weight_shape(name) for name in names)
    if (len(shapes[0]) != 3 or shapes[0] != shapes[1] or len(shapes[2]) != 3
            or any(shape[0] != owner.num_experts for shape in shapes)
            or shapes[0][2] != tokens.shape[1] or shapes[2][1] <= 0 or shapes[2][2] != shapes[0][1]
            or shapes[0][1] <= 0 or shapes[0][1] % intermediate_multiple
            or shapes[0][2] <= 0 or shapes[0][2] % input_multiple):
        raise ValueError(shape_error)
    suffixes = ("int8", "scale") if owner._quant_format == "int8" else ("mx", "mx_scale", "mx_global")
    if any(getattr(owner, f"{name}_{suffix}").device != tokens.device for name in names for suffix in suffixes):
        raise RuntimeError(f"{backend_name} gated packed weights must be resident on the input device")
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError(f"{backend_name} gated experts do not support CUDA autocast")
    return names, shapes


def _resident_nvfp4_projection_views(owner, roles, device):
    projections = tuple(_source_nvfp4_projection(owner, role) for role in roles)
    views = tuple(
        _nvfp4_projection_view(projection, device, mode="nvfp4")
        for projection in projections
    )
    metadata = tuple(owner._microscaling_meta[owner.projection_for_role(role)] for role in roles)
    return projections, views, metadata


def run_cudnn_gated_routed(owner, tokens, top_scores, top_indices, policy):
    """Run resident gate/up projections and reduce weighted down projections."""
    roles = ("gate", "up", "down")
    names, shapes = _validate_gated_routed(
        owner,
        tokens,
        top_scores,
        top_indices,
        policy,
        backend_name="cuDNN",
        backend_values=frozenset({"cudnn", "cudnn_packed"}),
        capabilities=frozenset({(10, 0), (10, 3)}),
        capability_label="SM100 or SM103",
        quant_formats=frozenset({"int8", "mxfp4", "nvfp4"}),
        residency_error=(
            "cuDNN gated experts require resident unaliased INT8/MXFP4/NVFP4 bases "
            "without LoRA, caches, masks, or observers"
        ),
        shape_error="cuDNN gated projection shapes must have width divisible by 32 and input K by 8",
        intermediate_multiple=32,
        input_multiple=8,
    )

    packed = policy.moe_fused_gated_mlp_backend == "cudnn_packed"
    if packed:
        if owner._quant_format not in {"mxfp4", "nvfp4"}:
            raise RuntimeError("cuDNN packed gated experts require resident MXFP4 or NVFP4 storage")
        if owner._quant_format == "nvfp4" and getattr(owner, "_nvfp4_scale_rule", "standard") != "standard":
            raise RuntimeError("cuDNN packed NVFP4 supports only the standard NVFP4 scale rule")
        if shapes[0][2] % 32:
            raise ValueError("cuDNN packed FP4 requires input K divisible by 32")
        if owner._quant_format == "mxfp4":
            projections = tuple(_source_projection(owner, role) for role in roles)
            views = tuple(_projection_view(projection, tokens.device) for projection in projections)
            if any(bool((view[1] == 0xFF).any().item()) for view in views):
                raise ValueError("cuDNN packed MXFP4 rejects NaN E8M0 scale byte 255")
        else:
            projections, views, _ = _resident_nvfp4_projection_views(
                owner, roles, tokens.device
            )
            if any(bool(((view[1] & 0x7F) == 0x7F).any().item()) for view in views):
                raise ValueError("cuDNN packed NVFP4 rejects NaN E4M3 scale bytes")
        kernel = CudnnPackedFP4GatedKernel(owner.expert_mlp_spec.activation, owner._quant_format)
    else:
        kernel = CudnnBf16GatedKernel(owner.expert_mlp_spec.activation)
    output = torch.zeros((tokens.shape[0], shapes[2][1]), device=tokens.device, dtype=torch.float32)
    with torch.cuda.device(tokens.device):
        kernel.check_available()
        if packed:
            pending = []

            def execute_pending():
                groups = tuple(
                    CudnnFP4Group(
                        rows=tokens.index_select(0, assignments[:, 0]),
                        gate_codes=views[0][0][expert], up_codes=views[1][0][expert],
                        gate_scales=views[0][1][expert], up_scales=views[1][1][expert],
                        gate_global_scale=(projections[0].global_scales[expert]
                                           if owner._quant_format == "nvfp4" else None),
                        up_global_scale=(projections[1].global_scales[expert]
                                         if owner._quant_format == "nvfp4" else None),
                    ) for expert, assignments in pending
                )
                hidden_groups = kernel.run_grouped(groups=groups)
                for (expert, assignments), hidden in zip(pending, hidden_groups):
                    token_ids, slots = assignments[:, 0], assignments[:, 1]
                    down = owner._dequantize_expert(names[2], expert, dtype=torch.bfloat16, device=tokens.device)
                    value = F.linear(hidden, down)
                    weighted = value.float() * top_scores[token_ids, slots].float().unsqueeze(1)
                    output.index_add_(0, token_ids, weighted)

            for expert in range(owner.num_experts):
                assignments = torch.nonzero(top_indices == expert, as_tuple=False)
                if not assignments.numel():
                    continue
                counts = tuple(int(item.shape[0]) for _, item in pending) + (int(assignments.shape[0]),)
                if cudnn_fp4_staging_bytes(counts, shapes[0][2], shapes[0][1], kernel.block_size) > _FP4_STAGING_LIMIT_BYTES:
                    if pending:
                        execute_pending()
                        pending.clear()
                    counts = (int(assignments.shape[0]),)
                    if cudnn_fp4_staging_bytes(counts, shapes[0][2], shapes[0][1], kernel.block_size) > _FP4_STAGING_LIMIT_BYTES:
                        raise ValueError("cuDNN packed FP4 grouped staging exceeds 256 MiB for one expert")
                pending.append((expert, assignments))
            if pending:
                execute_pending()
            return output.to(tokens.dtype)

        for expert in range(owner.num_experts):
            assignments = torch.nonzero(top_indices == expert, as_tuple=False)
            if not assignments.numel():
                continue
            token_ids, slots = assignments[:, 0], assignments[:, 1]
            rows = tokens.index_select(0, token_ids)
            gate = owner._dequantize_expert(names[0], expert, dtype=torch.bfloat16, device=tokens.device)
            up = owner._dequantize_expert(names[1], expert, dtype=torch.bfloat16, device=tokens.device)
            hidden = run_gated_kernel(
                kernel, mode=GatedKernelMode.FUSED, activation=owner.expert_mlp_spec.activation,
                device=tokens.device, training=False, masked=False, ragged=False,
                rows=rows, gate_weight=gate, up_weight=up,
            )
            del gate, up
            down = owner._dequantize_expert(names[2], expert, dtype=torch.bfloat16, device=tokens.device)
            value = F.linear(hidden, down)
            weighted = value.float() * top_scores[token_ids, slots].float().unsqueeze(1)
            output.index_add_(0, token_ids, weighted)
            del down, hidden, value, weighted, rows, assignments, token_ids, slots
    return output.to(tokens.dtype)


def run_triton_packed_nvfp4_gated_routed(owner, tokens, top_scores, top_indices, policy):
    """Run resident NVFP4 gate/up projections without materializing BF16 weights."""
    backend = str(policy.moe_fused_gated_mlp_backend).strip().lower()
    roles = ("gate", "up", "down")
    names, shapes = _validate_gated_routed(
        owner,
        tokens,
        top_scores,
        top_indices,
        policy,
        backend_name="Triton packed NVFP4",
        backend_values=frozenset({"triton_packed_nvfp4", "triton_packed_nvfp4_pdl"}),
        capabilities=frozenset({(12, 0)}),
        capability_label="SM120",
        quant_formats=frozenset({"nvfp4"}),
        residency_error=(
            "Triton packed NVFP4 gated experts require resident unaliased NVFP4 bases "
            "without LoRA, caches, masks, or observers"
        ),
        shape_error=(
            "Triton packed NVFP4 gated projection shapes require input K divisible by 32"
        ),
        intermediate_multiple=1,
        input_multiple=32,
    )
    if getattr(owner, "_nvfp4_scale_rule", "standard") != "standard":
        raise RuntimeError("Triton packed NVFP4 gated experts support only the standard NVFP4 scale rule")

    projections, _, metadata = _resident_nvfp4_projection_views(
        owner, roles[:2], tokens.device
    )
    from mirai.core.moe.runtime.triton_packed_gated_moe import (
        NVFP4ProjectionPayload,
        TritonPackedNVFP4GatedKernel,
    )

    strategy = "pdl" if backend == "triton_packed_nvfp4_pdl" else "fused"
    kernel = TritonPackedNVFP4GatedKernel(owner.expert_mlp_spec.activation, strategy=strategy)
    output = torch.zeros((tokens.shape[0], shapes[2][1]), device=tokens.device, dtype=torch.float32)
    with torch.cuda.device(tokens.device):
        kernel.check_available(strategy=kernel.strategy)
        for expert in range(owner.num_experts):
            assignments = torch.nonzero(top_indices == expert, as_tuple=False)
            if not assignments.numel():
                continue
            token_ids, slots = assignments[:, 0], assignments[:, 1]
            rows = tokens.index_select(0, token_ids).contiguous()
            gate_payload = NVFP4ProjectionPayload(
                codes=projections[0].codes[expert],
                scales=projections[0].scales[expert],
                global_scale=projections[0].global_scales[expert],
                meta=metadata[0],
            )
            up_payload = NVFP4ProjectionPayload(
                codes=projections[1].codes[expert],
                scales=projections[1].scales[expert],
                global_scale=projections[1].global_scales[expert],
                meta=metadata[1],
            )
            hidden = kernel.run(rows, gate_payload, up_payload)
            down = owner._dequantize_expert(
                names[2], expert, dtype=torch.bfloat16, device=tokens.device
            )
            value = F.linear(hidden, down)
            weighted = value.float() * top_scores[token_ids, slots].float().unsqueeze(1)
            output.index_add_(0, token_ids, weighted)
            del down, hidden, value, weighted, rows, assignments, token_ids, slots
    return output.to(tokens.dtype)
