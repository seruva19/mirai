"""Native block-scaled E2M1 matmul over Mirai microscaling payloads."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .microscaling_quant import (
    MicroscalingMeta, dequantize_microscaling, normalize_nvfp4_scale_rule, quantize_microscaling,
)


FP4_FORMATS = frozenset({"nvfp4", "mxfp4"})


def _swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    # cuBLAS 32x4x4 block-scale layout, as exposed by torchao's to_blocked:
    # https://github.com/pytorch/ao/blob/main/torchao/prototype/mx_formats/utils.py
    rows, columns = scales.shape
    padded = F.pad(scales, (0, (-columns) % 4, 0, (-rows) % 128))
    return padded.reshape(-1, 4, 32, padded.shape[1] // 4, 4).permute(
        0, 3, 2, 1, 4
    ).contiguous().flatten()


def _native_payload(
    codes: torch.Tensor, scales: torch.Tensor, rows: int, columns: int,
    *, block_size: int, scale_dtype: torch.dtype, padded_rows: int, padded_columns: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    groups = columns // block_size
    if codes.shape != (rows * groups, block_size // 2) or scales.shape != (rows * groups,):
        raise ValueError("Native FP4 payload does not match the row-aligned matrix.")
    matrix = F.pad(codes.reshape(rows, columns // 2), (0, (padded_columns - columns) // 2, 0, padded_rows - rows))
    scale_matrix = F.pad(
        scales.reshape(rows, groups),
        (0, (padded_columns - columns) // block_size, 0, padded_rows - rows),
    )
    return matrix.view(torch.float4_e2m1fn_x2), _swizzle_scales(scale_matrix).view(scale_dtype)


class _NativeFP4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, global_scale, meta, nvfp4_scale_rule, dx_backend):
        features, columns = meta.shape
        rows = x.numel() // columns
        ctx.save_for_backward(codes, scales, global_scale)
        ctx.meta = meta
        ctx.dtype = x.dtype
        ctx.dx_backend = dx_backend
        if rows == 0:
            return x.new_empty((*x.shape[:-1], features))
        block = meta.block_size
        padded_rows = rows + (-rows) % 32
        padded_features = features + (-features) % 32
        padded_columns = columns + (-columns) % 128
        a_codes, a_scales, a_global, _ = quantize_microscaling(
            meta.format, x.reshape(rows, columns), nvfp4_scale_rule=nvfp4_scale_rule
        )
        if meta.format == "mxfp4" and torch.cuda.get_device_capability(x.device)[0] == 12:
            from .native_mxfp4_triton import native_mxfp4_matmul

            out = native_mxfp4_matmul(
                a_codes, codes.to(x.device).contiguous(), a_scales, scales.to(x.device).contiguous(),
                rows=rows, features=features, columns=columns,
            )
            return out.reshape(*x.shape[:-1], features).to(x.dtype)
        scale_dtype = torch.float8_e4m3fn if meta.format == "nvfp4" else torch.float8_e8m0fnu
        a, sa = _native_payload(
            a_codes, a_scales, rows, columns, block_size=block,
            scale_dtype=scale_dtype, padded_rows=padded_rows, padded_columns=padded_columns,
        )
        b, sb = _native_payload(
            codes.to(x.device), scales.to(x.device), features, columns, block_size=block,
            scale_dtype=scale_dtype, padded_rows=padded_features, padded_columns=padded_columns,
        )
        if meta.format == "nvfp4":
            out = torch._scaled_mm(a, b.t(), sa, sb, out_dtype=torch.float32, use_fast_accum=False)
            out.mul_(a_global * global_scale.to(x.device))
        else:
            recipe = F.ScalingType.BlockWise1x32
            swizzle = F.SwizzleType.SWIZZLE_32_4_4
            out = F.scaled_mm(
                a, b.t(), sa, recipe, sb, recipe,
                swizzle_a=swizzle, swizzle_b=swizzle, output_dtype=torch.float32,
                use_fast_accum=False,
            )
        return out[:rows, :features].reshape(*x.shape[:-1], features).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        codes, scales, global_scale = ctx.saved_tensors
        features, columns = ctx.meta.shape
        rows = grad_output.numel() // features if features else 0
        if rows == 0:
            return grad_output.new_empty((*grad_output.shape[:-1], columns), dtype=ctx.dtype), None, None, None, None, None, None
        if ctx.dx_backend == "w4a16_triton":
            if ctx.meta.format != "nvfp4":
                raise RuntimeError("memory.moe_gemm_backend_dx='w4a16_triton' requires NVFP4 weights.")
            if not grad_output.is_cuda or grad_output.dtype not in {torch.float16, torch.bfloat16}:
                raise RuntimeError("W4A16 Triton dX backward requires CUDA FP16 or BF16 grad_output.")
            from mirai.core.moe.runtime.gemm import record_dx_kernel_call
            from .grouped_fp4_triton import grouped_fp4_projection

            grad_2d = grad_output.reshape(rows, features).contiguous()
            ends = torch.tensor([rows], device=grad_output.device, dtype=torch.int32)
            dx = grouped_fp4_projection(
                grad_2d,
                codes.unsqueeze(0).to(grad_output.device).contiguous(),
                scales.unsqueeze(0).to(grad_output.device).contiguous(),
                global_scale.reshape(1).to(device=grad_output.device, dtype=torch.float32).contiguous(),
                ends,
                columns=columns,
                max_group_rows=rows,
                transposed_storage=False,
                format="nvfp4",
                persistent=True,
            )
            record_dx_kernel_call("w4a16_triton")
            return dx.reshape(*grad_output.shape[:-1], columns).to(ctx.dtype), None, None, None, None, None, None
        if ctx.dx_backend in {"sm120_fp8_dx", "sm120_nvfp4_dx"}:
            if ctx.meta.format != "nvfp4":
                raise RuntimeError("memory.moe_gemm_backend_dx='sm120_fp8_dx' on FP4 requires NVFP4 weights.")
            from .sm120_fp8_dx import sm120_fp8_dx_nvfp4

            dx = sm120_fp8_dx_nvfp4(
                grad_output, codes, scales, global_scale, ctx.meta, native=True, dx_backend=ctx.dx_backend
            )
            return dx.to(ctx.dtype), None, None, None, None, None, None
        weight = dequantize_microscaling(
            codes, scales, global_scale, ctx.meta, dtype=torch.float32, device=grad_output.device
        )
        return (grad_output.float() @ weight).to(ctx.dtype), None, None, None, None, None, None


def native_fp4_linear(
    x, codes, scales, global_scale, meta: MicroscalingMeta, *,
    nvfp4_scale_rule: str = "standard",
    dx_backend: str = "auto",
):
    from mirai.core.moe.runtime.gemm import probe_backend

    if meta.format not in FP4_FORMATS or len(meta.shape) != 2:
        raise ValueError("Native FP4 requires an NVFP4 or MXFP4 matrix.")
    nvfp4_scale_rule = normalize_nvfp4_scale_rule(nvfp4_scale_rule)
    if meta.format != "nvfp4" and nvfp4_scale_rule != "standard":
        raise ValueError("An adaptive NVFP4 scale rule requires the nvfp4 format.")
    if x.shape[-1] != meta.shape[1] or meta.shape[1] % meta.block_size:
        raise ValueError("Native FP4 requires matching input width aligned to the stored scale block.")
    dx_choice = str(dx_backend or "auto").strip().lower()
    if dx_choice == "w4a16_triton":
        if meta.format != "nvfp4":
            raise RuntimeError("memory.moe_gemm_backend_dx='w4a16_triton' requires NVFP4 frozen weights.")
        if not x.is_cuda or x.dtype not in {torch.float16, torch.bfloat16}:
            raise RuntimeError("W4A16 Triton dX backward requires CUDA FP16 or BF16 activations.")
        dx_status = probe_backend("w4a16_triton", device=x.device)
        if not dx_status.available:
            raise RuntimeError(dx_status.reason)
    elif dx_choice in {"sm120_fp8_dx", "sm120_nvfp4_dx"}:
        if meta.format != "nvfp4":
            raise RuntimeError("memory.moe_gemm_backend_dx='sm120_fp8_dx' on FP4 requires NVFP4 frozen weights.")
        dx_status = probe_backend(dx_choice, device=x.device)
        if not dx_status.available:
            raise RuntimeError(dx_status.reason)
    if meta.format == "mxfp4" and (not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 12) and not (
        callable(getattr(F, "scaled_mm", None)) and hasattr(torch, "float8_e8m0fnu")
    ):
        raise RuntimeError("Native MXFP4 requires PyTorch scaled_mm with E8M0 scales.")
    status = probe_backend("scaled_mm_fp4", device=x.device)
    if not status.available:
        raise RuntimeError(status.reason)
    return _NativeFP4Linear.apply(x, codes, scales, global_scale, meta, nvfp4_scale_rule, dx_choice)
