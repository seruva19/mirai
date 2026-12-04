"""Bounded Triton recurrence for decoded VSQA EFQ attention blocks."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


MAX_KEY_BLOCK = 256
MAX_VALUE_CHANNELS = 256
_QUERY_TILE_ROWS = 16
_VALUE_TILE_CHANNELS = 32
_EFQ_MICROSCALE = 32


@triton.jit
def _update_vsqa_efq_block_kernel(
    RowMax,
    Denominator,
    Numerator,
    Scores,
    Values,
    NewRowMax,
    NewDenominator,
    NewNumerator,
    QUERY_ROWS: tl.constexpr,
    KEYS: tl.constexpr,
    VALUE_CHANNELS: tl.constexpr,
    TAU: tl.constexpr,
    H: tl.constexpr,
    MICROSCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_tile = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    value_tile = tl.program_id(2).to(tl.int64)

    query_rows = query_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    query_mask = query_rows < QUERY_ROWS
    rows = batch_head * QUERY_ROWS + query_rows
    key_positions = tl.arange(0, BLOCK_K)
    value_channels = value_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    key_mask = key_positions < KEYS
    value_mask = value_channels < VALUE_CHANNELS

    scores = tl.load(
        Scores + rows[:, None] * KEYS + key_positions[None, :],
        mask=query_mask[:, None] & key_mask[None, :],
        other=-float("inf"),
    )
    old_max = tl.load(RowMax + rows, mask=query_mask, other=-float("inf"))
    new_max = tl.maximum(old_max, tl.max(scores, axis=1))
    safe_max = tl.where(tl.abs(new_max) < float("inf"), new_max, 0.0)
    old_factor = libdevice.exp(old_max - safe_max)

    shifted = scores - safe_max[:, None]
    grouped_shifted = tl.reshape(
        shifted, (BLOCK_M, BLOCK_K // MICROSCALE, MICROSCALE),
    )
    group_max = tl.max(grouped_shifted, axis=2)
    finite_group = tl.abs(group_max) < float("inf")
    safe_group_max = tl.where(finite_group, group_max, 0.0)

    # PyTorch's tensor/scalar division rounds a scalar reciprocal, then
    # multiplies in FP32. Keep that order before floor at EFQ boundaries.
    log_two = math.log(2.0)
    log_two_ninths = math.log(2.0 / 9.0)
    inv_log_two = tl.div_rn(1.0, log_two)
    exponent = tl.floor((safe_group_max + log_two_ninths) * inv_log_two)
    exponent = tl.minimum(tl.maximum(exponent, -149.0), 127.0)

    # The exponent is integral. Constructing 2**exponent as IEEE bits retains
    # subnormal scales without routing them through an FTZ arithmetic path.
    exponent_i32 = exponent.to(tl.int32)
    normal_bits = (exponent_i32 + 127).to(tl.uint32) << 23
    subnormal_shift = tl.minimum(
        tl.maximum(exponent_i32 + 149, 0), 22,
    ).to(tl.uint32)
    subnormal_bits = tl.full(
        (BLOCK_M, BLOCK_K // MICROSCALE), 1, tl.uint32,
    ) << subnormal_shift
    scale_bits = tl.where(exponent_i32 >= -126, normal_bits, subnormal_bits)
    scale = scale_bits.to(tl.float32, bitcast=True)

    residual = (
        grouped_shifted
        - exponent[:, :, None] * math.log(2.0)
        - math.log(6.0)
    )
    code = tl.floor((residual - TAU) * H) + 1.0
    code = tl.minimum(tl.maximum(code, 0.0), 7.0).to(tl.int32)
    level = tl.where(
        code == 0, 0.0,
        tl.where(
            code == 1, 0.5,
            tl.where(
                code == 2, 1.0,
                tl.where(
                    code == 3, 1.5,
                    tl.where(
                        code == 4, 2.0,
                        tl.where(code == 5, 3.0,
                                 tl.where(code == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    operand = level * scale[:, :, None]
    operand = tl.where(
        finite_group[:, :, None]
        & (tl.abs(grouped_shifted) < float("inf")),
        operand,
        0.0,
    )
    operand = tl.reshape(operand, (BLOCK_M, BLOCK_K))

    value_matrix = tl.load(
        Values
        + batch_head * KEYS * VALUE_CHANNELS
        + key_positions[:, None] * VALUE_CHANNELS
        + value_channels[None, :],
        mask=key_mask[:, None] & value_mask[None, :],
        other=0.0,
    )
    update = tl.dot(operand, value_matrix, input_precision="ieee")

    prior_numerator = tl.load(
        Numerator + rows[:, None] * VALUE_CHANNELS + value_channels[None, :],
        mask=query_mask[:, None] & value_mask[None, :],
        other=0.0,
    )
    scaled_prior = old_factor[:, None] * prior_numerator
    updated_numerator = scaled_prior + update
    tl.store(
        NewNumerator + rows[:, None] * VALUE_CHANNELS + value_channels[None, :],
        updated_numerator,
        mask=query_mask[:, None] & value_mask[None, :],
    )

    prior_denominator = tl.load(
        Denominator + rows, mask=query_mask, other=0.0,
    )
    scaled_denominator = old_factor * prior_denominator
    block_denominator = tl.sum(operand, axis=1)
    updated_denominator = scaled_denominator + block_denominator
    first_value_tile = value_tile == 0
    tl.store(
        NewRowMax + rows,
        new_max,
        mask=query_mask & first_value_tile,
    )
    tl.store(
        NewDenominator + rows,
        updated_denominator,
        mask=query_mask & first_value_tile,
    )


def _validate_fp32_cuda_tensor(name: str, tensor: torch.Tensor, device: torch.device) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must use FP32")
    if tensor.device != device:
        raise ValueError(f"{name} must be on the scores device")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _is_torch_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    predicate = getattr(compiler, "is_compiling", None)
    return bool(predicate()) if callable(predicate) else False


def update_vsqa_efq_block(
    row_max: torch.Tensor,
    denominator: torch.Tensor,
    numerator: torch.Tensor,
    scores: torch.Tensor,
    values: torch.Tensor,
    *,
    tau: float,
    h: float,
    microscale: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one EFQ block to an FP32 online-attention state.

    Shapes follow ``[B,H,Q,1]``, ``[B,H,Q,1]``, ``[B,H,Q,D]``,
    ``[B,H,Q,K]``, and ``[B,H,K,D]``. ``values`` must already contain the
    reference FP32 decoded NVFP4 V operand. Score ``-inf`` entries are masks;
    masked and padded keys contribute zero to both numerator and denominator.
    The 32-key EFQ microscale starts at the beginning of each supplied block.
    Inputs are never modified; three separate FP32 tensors hold the new state.
    """
    tensors = (row_max, denominator, numerator, scores, values)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("VSQA EFQ state, scores, and values must be tensors")
    if scores.ndim != 4:
        raise ValueError("VSQA EFQ scores must have [B,H,Q,K] shape")
    if values.ndim != 4:
        raise ValueError("VSQA EFQ values must have [B,H,K,D] shape")
    if (type(microscale) is not int or microscale != _EFQ_MICROSCALE
            or isinstance(tau, bool) or not isinstance(tau, (int, float))
            or not math.isfinite(float(tau))
            or isinstance(h, bool) or not isinstance(h, (int, float))
            or not math.isfinite(float(h)) or float(h) <= 0.0):
        raise ValueError("VSQA EFQ requires finite tau, positive finite h, and microscale 32")

    batch, heads, query_rows, keys = (int(x) for x in scores.shape)
    value_batch, value_heads, value_keys, value_channels = (
        int(x) for x in values.shape
    )
    if min(batch, heads, query_rows, value_channels) < 1:
        raise ValueError("VSQA EFQ batch, heads, queries, and value channels must be nonempty")
    if (value_batch, value_heads, value_keys) != (batch, heads, keys):
        raise ValueError("VSQA EFQ score and value block dimensions do not match")
    if row_max.shape != (batch, heads, query_rows, 1):
        raise ValueError("VSQA EFQ row_max must have [B,H,Q,1] shape")
    if denominator.shape != row_max.shape:
        raise ValueError("VSQA EFQ denominator must match row_max shape")
    if numerator.shape != (batch, heads, query_rows, value_channels):
        raise ValueError("VSQA EFQ numerator must have [B,H,Q,D] shape")
    if keys > MAX_KEY_BLOCK:
        raise ValueError(f"VSQA EFQ key blocks cannot exceed {MAX_KEY_BLOCK} keys")
    if value_channels > MAX_VALUE_CHANNELS:
        raise ValueError(
            f"VSQA EFQ value channels cannot exceed {MAX_VALUE_CHANNELS}"
        )
    if batch * heads > 65535 or query_rows > (1 << 20):
        raise ValueError("VSQA EFQ batch/head or query extent exceeds the launch bound")

    device = scores.device
    if device.type != "cuda":
        raise RuntimeError("VSQA EFQ Triton recurrence requires CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("VSQA EFQ Triton recurrence requires an available CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 12:
        raise RuntimeError("VSQA EFQ Triton recurrence requires an SM12x CUDA device")

    for name, tensor in (
        ("row_max", row_max),
        ("denominator", denominator),
        ("numerator", numerator),
        ("scores", scores),
        ("values", values),
    ):
        _validate_fp32_cuda_tensor(name, tensor, device)
    if torch.is_grad_enabled() and any(
        tensor.requires_grad
        for tensor in (row_max, denominator, numerator, scores, values)
    ):
        raise ValueError("VSQA EFQ Triton recurrence is inference-only")

    if not _is_torch_compiling():
        invalid_scores = torch.isnan(scores) | torch.isposinf(scores)
        invalid_max = torch.isnan(row_max) | torch.isposinf(row_max)
        if bool(invalid_scores.any()) or bool(invalid_max.any()):
            raise ValueError(
                "VSQA EFQ scores and row_max cannot contain NaN or positive infinity"
            )

    new_row_max = torch.empty_like(row_max)
    new_denominator = torch.empty_like(denominator)
    new_numerator = torch.empty_like(numerator)
    if keys == 0:
        new_row_max.copy_(row_max)
        new_denominator.copy_(denominator)
        new_numerator.copy_(numerator)
        return new_row_max, new_denominator, new_numerator

    block_k = max(_EFQ_MICROSCALE, triton.next_power_of_2(keys))
    _update_vsqa_efq_block_kernel[
        (
            triton.cdiv(query_rows, _QUERY_TILE_ROWS),
            batch * heads,
            triton.cdiv(value_channels, _VALUE_TILE_CHANNELS),
        )
    ](
        row_max,
        denominator,
        numerator,
        scores,
        values,
        new_row_max,
        new_denominator,
        new_numerator,
        query_rows,
        keys,
        value_channels,
        float(tau),
        float(h),
        microscale,
        _QUERY_TILE_ROWS,
        _VALUE_TILE_CHANNELS,
        block_k,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
        # Preserve subnormal operand products and the scaled libdevice exp result.
        enable_reflect_ftz=False,
    )
    return new_row_max, new_denominator, new_numerator


__all__ = ["MAX_KEY_BLOCK", "MAX_VALUE_CHANNELS", "update_vsqa_efq_block"]
