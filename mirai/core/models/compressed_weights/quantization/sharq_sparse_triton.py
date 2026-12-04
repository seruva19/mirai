"""Triton sparse pair48 product for prepared SharQ NVFP4 payloads."""

from __future__ import annotations

import torch


_SPARSE_PRODUCT_KERNEL = None


def _get_sparse_product_kernel():
    global _SPARSE_PRODUCT_KERNEL
    if _SPARSE_PRODUCT_KERNEL is not None:
        return _SPARSE_PRODUCT_KERNEL

    try:
        import triton
        import triton.language as tl
    except ModuleNotFoundError as exc:  # pragma: no cover - optional runtime dependency
        raise RuntimeError("SharQ Triton execution requires Triton.") from exc

    @triton.jit
    def e2m1_value(code):
        code = code.to(tl.int32)
        exponent = (code >> 1) & 3
        mantissa = (code & 1).to(tl.float32)
        magnitude = tl.where(
            exponent == 0,
            0.5 * mantissa,
            (1.0 + 0.5 * mantissa) * tl.exp2(exponent.to(tl.float32) - 1.0),
        )
        return tl.where((code & 8) != 0, -magnitude, magnitude)

    @triton.jit
    def e4m3_value(code):
        code = code.to(tl.int32)
        exponent = ((code >> 3) & 15).to(tl.float32)
        mantissa = (code & 7).to(tl.float32)
        magnitude = tl.where(
            exponent == 0.0,
            mantissa * 0.001953125,
            (1.0 + mantissa * 0.125) * tl.exp2(exponent - 7.0),
        )
        magnitude = tl.where((code & 127) == 127, float("nan"), magnitude)
        return tl.where((code & 128) != 0, -magnitude, magnitude)

    @triton.jit
    def sparse_product(
        Activation,
        PairIds,
        ActivationScales,
        Weight,
        WeightScales,
        Output,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        GROUPS: tl.constexpr,
        WEIGHT_SCALE_STRIDE0: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        pair = tl.arange(0, 8)
        rows64 = rows.to(tl.int64)
        cols64 = cols.to(tl.int64)
        row_valid = rows < M
        col_valid = cols < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for group in range(GROUPS):
            activation_offset = (rows64[:, None] * GROUPS + group) * 8 + pair[None, :]
            activation_packed = tl.load(
                Activation + activation_offset,
                mask=row_valid[:, None],
                other=0,
            ).to(tl.int32)
            pair_id = tl.load(
                PairIds + activation_offset,
                mask=row_valid[:, None],
                other=255,
            ).to(tl.int32)
            pair_valid = pair_id < 16

            weight_offset = (
                cols64[None, :, None] * (K // 2)
                + group * 16
                + pair_id[:, None, :].to(tl.int64)
            )
            weight_packed = tl.load(
                Weight + weight_offset,
                mask=(row_valid[:, None, None] & col_valid[None, :, None]
                      & pair_valid[:, None, :]),
                other=0,
            ).to(tl.int32)

            activation_low = e2m1_value(activation_packed & 15)
            activation_high = e2m1_value((activation_packed >> 4) & 15)
            weight_low = e2m1_value(weight_packed & 15)
            weight_high = e2m1_value((weight_packed >> 4) & 15)
            pair_products = (
                activation_low[:, None, :] * weight_low
                + activation_high[:, None, :] * weight_high
            )

            activation_scale_code = tl.load(
                ActivationScales + rows64 * GROUPS + group,
                mask=row_valid,
                other=0,
            )
            weight_scale_code = tl.load(
                WeightScales + cols64 * WEIGHT_SCALE_STRIDE0 + group * 2,
                mask=col_valid,
                other=0,
            )
            activation_scale = e4m3_value(activation_scale_code)
            weight_scale = e4m3_value(weight_scale_code)
            scaled_pairs = pair_products * (
                activation_scale[:, None, None] * weight_scale[None, :, None]
            )
            acc += tl.sum(scaled_pairs, axis=2)

        tl.store(
            Output + rows64[:, None] * N + cols64[None, :],
            acc,
            mask=row_valid[:, None] & col_valid[None, :],
        )

    _SPARSE_PRODUCT_KERNEL = (triton, sparse_product)
    return _SPARSE_PRODUCT_KERNEL


def sharq_triton_sparse_product(
    activation_codes: torch.Tensor,
    pair_ids: torch.Tensor,
    activation_scales: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scales: torch.Tensor,
) -> torch.Tensor:
    """Compute the pair48 sparse product with local q32 scales in FP32.

    Activation and weight codes are logical, row-major NVFP4 bytes. The local
    E4M3 q32 scales are applied here. Callers apply the projection-global
    scales to each sparse and dense branch, add the branches in FP32, then cast
    the completed result to the activation dtype.
    """
    tensors = (activation_codes, pair_ids, activation_scales, weight_codes, weight_scales)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise ValueError("SharQ sparse Triton operands must be tensors.")
    if activation_codes.ndim != 3 or pair_ids.shape != activation_codes.shape:
        raise ValueError("SharQ pair48 codes and IDs must have matching [M, K/32, 8] shapes.")
    rows, groups, pair_count = (int(size) for size in activation_codes.shape)
    if groups <= 0 or pair_count != 8:
        raise ValueError("SharQ pair48 payloads require positive K divisible by 32 and eight pairs.")
    if groups % 4 != 0 or groups > 1024:
        raise RuntimeError("SharQ Triton sparse product requires K divisible by 128 and K/32 <= 1024.")
    if activation_scales.shape != (rows, groups):
        raise ValueError("SharQ activation scales must have shape [M, K/32].")
    if weight_scales.ndim != 2 or int(weight_scales.shape[1]) != groups:
        raise ValueError("SharQ weight scales must have shape [N, K/32].")
    columns = int(weight_scales.shape[0])
    if columns <= 0 or weight_codes.shape != (columns * groups * 2, 8):
        raise ValueError("SharQ weight codes must have canonical [N*K/16, 8] layout.")
    k = groups * 32

    if any(tensor.dtype != torch.uint8 for tensor in tensors):
        raise ValueError("SharQ sparse Triton operands must contain uint8 codes.")
    if not activation_codes.is_contiguous() or not pair_ids.is_contiguous():
        raise ValueError("SharQ pair48 activation codes and IDs must be contiguous.")
    if not activation_scales.is_contiguous() or not weight_codes.is_contiguous():
        raise ValueError("SharQ activation scales and canonical weight codes must be contiguous.")
    if (int(weight_scales.stride(1)) != 2
            or int(weight_scales.stride(0)) != k // 16):
        raise ValueError("SharQ q32 weight scales must be the canonical stride-2 logical view.")
    if (activation_codes.device.type != "cuda"
            or torch.cuda.get_device_capability(activation_codes.device) != (12, 0)):
        raise RuntimeError("SharQ Triton sparse product requires CUDA SM120.")
    if any(tensor.device != activation_codes.device for tensor in tensors[1:]):
        raise ValueError("SharQ sparse Triton operands must share one CUDA device.")

    if rows == 0:
        return torch.empty((0, columns), dtype=torch.float32, device=activation_codes.device)

    triton, kernel = _get_sparse_product_kernel()
    output = torch.empty((rows, columns), dtype=torch.float32, device=activation_codes.device)
    block_m, block_n = 16, 32
    kernel[(triton.cdiv(rows, block_m), triton.cdiv(columns, block_n))](
        activation_codes,
        pair_ids,
        activation_scales,
        weight_codes,
        weight_scales,
        output,
        M=rows,
        N=columns,
        K=k,
        GROUPS=groups,
        WEIGHT_SCALE_STRIDE0=int(weight_scales.stride(0)),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


__all__ = ["sharq_triton_sparse_product"]
