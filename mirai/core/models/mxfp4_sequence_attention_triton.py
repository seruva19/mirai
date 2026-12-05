"""Bounded SM12x Triton fused attention for sequence-axis MXFP4 values.

Each CTA handles 16 query rows for one head and the complete padded key plus
sink row. Q/K and V use the existing row-major MXFP4 UOS payload layout. The
logical score dimension controls the attention divisor; Q/K payload columns
may include the Hadamard padding used by the caller.

The short kernel handles at most 256 logical key and sink columns in one
bounded score tile. Longer rows use 64-column tiles in two ordered passes, up
to 32,768 total columns. Score dimensions remain from 64 through 256, and
value channels from 16 through 128. PNQ uses one 32-value scale group at a
time and the existing E2M1 tie rule. Shifted softmax probability groups whose
E8M0 exponent underflows below -127 flush to zero (matching zero-block UOS
encoding), while non-finite or overflow exponents (> 127) fail closed. The
host wrapper synchronizes once after the launch to check numeric status.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mirai.core.models.mxfp4_pnq_triton import _mxfp4_pnq_code_and_decode


QUERY_TILE_ROWS = 16
MIN_KEY_TILE = 64
SHORT_MAX_TOTAL_KEYS = 256
LONG_MAX_TOTAL_KEYS = 32768
LONG_KEY_TILE = 64
MAX_TOTAL_KEYS = LONG_MAX_TOTAL_KEYS
MIN_SCORE_DIM = 64
MAX_SCORE_DIM = 256
MIN_VALUE_CHANNELS = 16
MAX_VALUE_CHANNELS = 128
SUPPORTED_INTEGER_MASK_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
MIN_SCORE_ELEMENTS_PER_CTA = QUERY_TILE_ROWS * MIN_KEY_TILE
SHORT_MAX_SCORE_ELEMENTS_PER_CTA = QUERY_TILE_ROWS * SHORT_MAX_TOTAL_KEYS
LONG_MAX_SCORE_ELEMENTS_PER_CTA = QUERY_TILE_ROWS * LONG_KEY_TILE
MAX_SCORE_ELEMENTS_PER_CTA = SHORT_MAX_SCORE_ELEMENTS_PER_CTA

MaskWindow: TypeAlias = tuple[int, int]


def mxfp4_sequence_attention_score_elements_per_cta(
    total_key_and_sink_columns: int,
) -> int:
    """Return the physical score tile size for a bounded key/sink row."""
    if not isinstance(total_key_and_sink_columns, int):
        raise TypeError("total key and sink columns must be an integer")
    if not 1 <= total_key_and_sink_columns <= MAX_TOTAL_KEYS:
        raise ValueError(f"key and sink columns must be in [1, {MAX_TOTAL_KEYS}]")
    if total_key_and_sink_columns > SHORT_MAX_TOTAL_KEYS:
        return LONG_MAX_SCORE_ELEMENTS_PER_CTA
    block_n = max(MIN_KEY_TILE, triton.next_power_of_2(total_key_and_sink_columns))
    return QUERY_TILE_ROWS * block_n


@dataclass(frozen=True)
class MXFP4SequenceRawOperand:
    """Raw row-major packed MXFP4 data for one attention head.

    ``codes`` has the existing payload shape ``[rows * groups, 16]`` and
    ``scales`` has shape ``[rows * groups]``. ``columns`` is the physical
    extent, padded to a multiple of 32; callers retain the logical extent.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    rows: int
    columns: int


@dataclass(frozen=True)
class MXFP4SequenceAttentionRequest:
    """One-head raw launch request for fused sequence-axis MXFP4 attention."""

    query: MXFP4SequenceRawOperand
    key: MXFP4SequenceRawOperand
    value: MXFP4SequenceRawOperand
    logical_dim: int
    key_length: int
    attn_mask: torch.Tensor | None = None
    sink_logits: torch.Tensor | None = None
    softcap: float = 0.0
    causal: bool = False
    window: MaskWindow | None = None
    output_dtype: torch.dtype = torch.float32


@triton.jit
def _mxfp4_sequence_attention_kernel(
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    MASK,
    SINK,
    OUT,
    STATUS,
    MASK_STRIDE_Q: tl.constexpr,
    MASK_STRIDE_K: tl.constexpr,
    SINK_STRIDE: tl.constexpr,
    Q_ROWS: tl.constexpr,
    K_ROWS: tl.constexpr,
    VALUE_ROWS: tl.constexpr,
    QK_COLUMNS: tl.constexpr,
    VALUE_COLUMNS: tl.constexpr,
    LOGICAL_DIM: tl.constexpr,
    SINK_COUNT: tl.constexpr,
    TOTAL_COLUMNS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK_BYTES: tl.constexpr,
    BV: tl.constexpr,
):
    query_rows = tl.program_id(0) * BM + tl.arange(0, BM)
    key_columns = tl.arange(0, BN)
    qk_bytes = tl.arange(0, BK_BYTES)
    qk_groups = tl.arange(0, BK_BYTES // 16)

    query_byte_columns = QK_COLUMNS // 2
    query_scale_groups = QK_COLUMNS // 32
    q = tl.load(
        Q + query_rows[:, None] * query_byte_columns + qk_bytes[None, :],
        mask=(query_rows[:, None] < Q_ROWS)
        & (qk_bytes[None, :] < query_byte_columns),
        other=0,
    )
    q_scale = tl.load(
        SQ + query_rows[:, None] * query_scale_groups + qk_groups[None, :],
        mask=(query_rows[:, None] < Q_ROWS)
        & (qk_groups[None, :] < query_scale_groups),
        other=127,
    )
    scores = _mxfp4_sequence_score_tile(
        q,
        q_scale,
        K,
        SK,
        MASK,
        SINK,
        query_rows,
        key_columns,
        MASK_STRIDE_Q,
        MASK_STRIDE_K,
        SINK_STRIDE,
        Q_ROWS,
        K_ROWS,
        QK_COLUMNS,
        LOGICAL_DIM,
        SINK_COUNT,
        TOTAL_COLUMNS,
        SOFTCAP,
        CAUSAL,
        WINDOW_LEFT,
        WINDOW_RIGHT,
        HAS_MASK,
        MASK_IS_BOOL,
        HAS_SINK,
        BM,
        BN,
        BK_BYTES,
    )
    invalid_scores = tl.sum(
        ((scores != scores) | (scores == float("inf"))).to(tl.int32),
        axis=1,
    )
    has_invalid_scores = tl.sum(invalid_scores, 0) > 0
    row_max = tl.max(scores, axis=1)
    row_max_finite = (
        (row_max == row_max)
        & (row_max != float("inf"))
        & (row_max != float("-inf"))
    )
    row_max = tl.where(row_max_finite, row_max, 0.0)
    (
        numerator,
        denominator,
        has_invalid_probabilities,
        has_invalid_exponents,
    ) = _mxfp4_sequence_probability_value_partial(
        scores,
        row_max,
        query_rows,
        key_columns,
        0,
        V,
        SV,
        Q_ROWS,
        K_ROWS,
        TOTAL_COLUMNS,
        VALUE_ROWS,
        VALUE_COLUMNS,
        BM,
        BN,
        BV,
    )
    status_flags = (
        (has_invalid_scores | has_invalid_probabilities).to(tl.int32)
        | (has_invalid_exponents.to(tl.int32) << 1)
    )
    tl.store(STATUS + tl.program_id(0), status_flags)
    denominator = tl.where(denominator > 0.0, denominator, 1.0)
    value_rows = tl.arange(0, BV)
    result = tl.div_rn(numerator, denominator[:, None])
    tl.store(
        OUT + query_rows[:, None] * VALUE_ROWS + value_rows[None, :],
        result,
        mask=(query_rows[:, None] < Q_ROWS)
        & (value_rows[None, :] < VALUE_ROWS),
    )


@triton.jit
def _mxfp4_sequence_score_tile(
    q,
    q_scale,
    K,
    SK,
    MASK,
    SINK,
    query_rows,
    key_columns,
    MASK_STRIDE_Q: tl.constexpr,
    MASK_STRIDE_K: tl.constexpr,
    SINK_STRIDE: tl.constexpr,
    Q_ROWS: tl.constexpr,
    K_ROWS: tl.constexpr,
    QK_COLUMNS: tl.constexpr,
    LOGICAL_DIM: tl.constexpr,
    SINK_COUNT: tl.constexpr,
    TOTAL_COLUMNS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK_BYTES: tl.constexpr,
):
    """Compute one absolute-aligned QK tile and apply attention modifiers."""
    qk_bytes = tl.arange(0, BK_BYTES)
    qk_groups = tl.arange(0, BK_BYTES // 16)
    query_byte_columns = QK_COLUMNS // 2
    query_scale_groups = QK_COLUMNS // 32
    key_columns_i64 = key_columns.to(tl.int64)
    k = tl.load(
        K + key_columns_i64[None, :] * query_byte_columns + qk_bytes[:, None],
        mask=(key_columns[None, :] < K_ROWS)
        & (qk_bytes[:, None] < query_byte_columns),
        other=0,
    )
    k_scale = tl.load(
        SK + key_columns_i64[:, None] * query_scale_groups + qk_groups[None, :],
        mask=(key_columns[:, None] < K_ROWS)
        & (qk_groups[None, :] < query_scale_groups),
        other=127,
    )
    scores = tl.dot_scaled(q, q_scale, "e2m1", k, k_scale, "e2m1")
    # ATen CUDA multiplies by a rounded reciprocal for scalar division.
    scores = scores * tl.div_rn(1.0, math.sqrt(LOGICAL_DIM))
    if SOFTCAP > 0.0:
        scores = SOFTCAP * libdevice.tanh(scores * tl.div_rn(1.0, SOFTCAP))

    key_visible = key_columns[None, :] < K_ROWS
    if HAS_MASK:
        query_rows_i64 = query_rows.to(tl.int64)
        mask_values = tl.load(
            MASK + query_rows_i64[:, None] * MASK_STRIDE_Q
            + key_columns_i64[None, :] * MASK_STRIDE_K,
            mask=(query_rows[:, None] < Q_ROWS)
            & (key_columns[None, :] < K_ROWS),
            other=(1 if MASK_IS_BOOL else 0),
        )
        if MASK_IS_BOOL:
            key_visible = key_visible & mask_values
        else:
            scores = scores + mask_values.to(tl.float32)

    if CAUSAL:
        key_visible = key_visible & (key_columns[None, :] <= query_rows[:, None])
    if WINDOW_LEFT >= 0:
        key_visible = key_visible & (
            key_columns[None, :] >= query_rows[:, None] - WINDOW_LEFT
        )
    if WINDOW_RIGHT >= 0:
        key_visible = key_visible & (
            key_columns[None, :] <= query_rows[:, None] + WINDOW_RIGHT
        )

    scores = tl.where(key_visible, scores, float("-inf"))
    if HAS_SINK:
        sink_columns = (key_columns >= K_ROWS) & (key_columns < TOTAL_COLUMNS)
        sink_values = tl.load(
            SINK + (key_columns_i64 - K_ROWS) * SINK_STRIDE,
            mask=sink_columns,
            other=0.0,
        )
        scores = tl.where(sink_columns[None, :], sink_values[None, :], scores)

    logical_columns = key_columns[None, :] < TOTAL_COLUMNS
    scores = tl.where(logical_columns, scores, float("-inf"))
    query_is_valid = query_rows < Q_ROWS
    return tl.where(query_is_valid[:, None], scores, float("-inf"))


@triton.jit
def _mxfp4_sequence_probability_value_partial(
    scores,
    row_max,
    query_rows,
    key_columns,
    key_tile_start,
    V,
    SV,
    Q_ROWS: tl.constexpr,
    K_ROWS: tl.constexpr,
    TOTAL_COLUMNS: tl.constexpr,
    VALUE_ROWS: tl.constexpr,
    VALUE_COLUMNS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BV: tl.constexpr,
):
    """Quantize one globally grouped PNQ tile and compute its PV partial."""
    logical_columns = key_columns[None, :] < TOTAL_COLUMNS
    query_is_valid = query_rows < Q_ROWS
    probabilities = libdevice.exp(scores - row_max[:, None])
    probabilities = tl.where(
        logical_columns & query_is_valid[:, None], probabilities, 0.0,
    )
    invalid_probabilities = tl.sum(
        (
            (probabilities != probabilities)
            | (probabilities == float("inf"))
            | (probabilities == float("-inf"))
        ).to(tl.int32),
        axis=1,
    )
    has_invalid_probabilities = tl.sum(invalid_probabilities, 0) > 0

    probability_groups = probabilities.reshape(BM, BN // 32, 32)
    group_max = tl.max(probability_groups, axis=2)
    scaled_group_max = group_max * tl.div_rn(1.0, 7.25)
    has_scaled_max = scaled_group_max > 0.0
    exponent = tl.ceil(
        libdevice.log2(
            tl.where(has_scaled_max, scaled_group_max, 1.0)
        )
    )
    exponent_finite = (
        (exponent == exponent)
        & (exponent != float("inf"))
        & (exponent != float("-inf"))
    )
    invalid_exponents = (
        (exponent > 127.0) | ~exponent_finite
    ) & query_is_valid[:, None]
    has_invalid_exponents = (
        tl.sum(tl.sum(invalid_exponents.to(tl.int32), axis=1), axis=0) > 0
    )
    active_group = has_scaled_max & (exponent >= -127.0) & exponent_finite
    safe_exponent = tl.minimum(
        tl.where(active_group, exponent, 0.0),
        127.0,
    )
    pnq_scale = libdevice.exp2(safe_exponent)
    safe_probabilities = tl.where(active_group[:, :, None], probability_groups, 0.0)
    pnq_code, decoded = _mxfp4_pnq_code_and_decode(
        safe_probabilities, pnq_scale[:, :, None],
    )
    packed_codes = pnq_code.to(tl.uint8).reshape(BM, BN // 2, 2)
    low, high = tl.split(packed_codes)
    packed_probabilities = low | (high << 4)
    pnq_scale_codes = (safe_exponent + 127).to(tl.uint8)
    decoded = decoded.reshape(BM, BN)
    denominator_partial = tl.sum(
        tl.where(logical_columns, decoded, 0.0), axis=1,
    )

    value_rows = tl.arange(0, BV)
    value_byte_columns = key_tile_start // 2 + tl.arange(0, BN // 2)
    value_groups = tl.arange(0, BN // 32)
    value_packed_columns = VALUE_COLUMNS // 2
    value_scale_groups = VALUE_COLUMNS // 32
    value_byte_columns_i64 = value_byte_columns.to(tl.int64)
    value_rows_i64 = value_rows.to(tl.int64)
    v_packed = tl.load(
        V + value_rows_i64[None, :] * value_packed_columns
        + value_byte_columns_i64[:, None],
        mask=(value_rows[None, :] < VALUE_ROWS)
        & (value_byte_columns[:, None] < value_packed_columns),
        other=0,
    )
    first_key = value_byte_columns * 2
    low_nibble = v_packed & 0x0F
    high_nibble = (v_packed >> 4) & 0x0F
    low_nibble = tl.where(first_key[:, None] < K_ROWS, low_nibble, 0)
    high_nibble = tl.where(first_key[:, None] + 1 < K_ROWS, high_nibble, 0)
    v_packed = low_nibble | (high_nibble << 4)
    value_scale_columns = key_tile_start // 32 + value_groups
    value_scale_columns_i64 = value_scale_columns.to(tl.int64)
    v_scale = tl.load(
        SV + value_rows_i64[:, None] * value_scale_groups
        + value_scale_columns_i64[None, :],
        mask=(value_rows[:, None] < VALUE_ROWS)
        & (value_scale_columns[None, :] < value_scale_groups)
        & (value_scale_columns[None, :] * 32 < K_ROWS),
        other=127,
    )
    numerator_partial = tl.dot_scaled(
        packed_probabilities,
        pnq_scale_codes,
        "e2m1",
        v_packed,
        v_scale,
        "e2m1",
    )
    return (
        numerator_partial,
        denominator_partial,
        has_invalid_probabilities,
        has_invalid_exponents,
    )


@triton.jit
def _mxfp4_sequence_attention_long_kernel(
    Q,
    K,
    V,
    SQ,
    SK,
    SV,
    MASK,
    SINK,
    OUT,
    STATUS,
    MASK_STRIDE_Q: tl.constexpr,
    MASK_STRIDE_K: tl.constexpr,
    SINK_STRIDE: tl.constexpr,
    Q_ROWS: tl.constexpr,
    K_ROWS: tl.constexpr,
    VALUE_ROWS: tl.constexpr,
    QK_COLUMNS: tl.constexpr,
    VALUE_COLUMNS: tl.constexpr,
    LOGICAL_DIM: tl.constexpr,
    SINK_COUNT: tl.constexpr,
    TOTAL_COLUMNS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    HAS_MASK: tl.constexpr,
    MASK_IS_BOOL: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK_BYTES: tl.constexpr,
    BV: tl.constexpr,
):
    program_id = tl.program_id(0)
    query_rows = program_id.to(tl.int64) * BM + tl.arange(0, BM)
    qk_bytes = tl.arange(0, BK_BYTES)
    qk_groups = tl.arange(0, BK_BYTES // 16)
    query_byte_columns = QK_COLUMNS // 2
    query_scale_groups = QK_COLUMNS // 32
    query_rows_i64 = query_rows.to(tl.int64)
    q = tl.load(
        Q + query_rows_i64[:, None] * query_byte_columns + qk_bytes[None, :],
        mask=(query_rows[:, None] < Q_ROWS)
        & (qk_bytes[None, :] < query_byte_columns),
        other=0,
    )
    q_scale = tl.load(
        SQ + query_rows_i64[:, None] * query_scale_groups + qk_groups[None, :],
        mask=(query_rows[:, None] < Q_ROWS)
        & (qk_groups[None, :] < query_scale_groups),
        other=127,
    )

    row_max = tl.full((BM,), float("-inf"), tl.float32)
    has_invalid_scores = tl.full((), False, tl.int1)
    for tile_index in range(0, tl.cdiv(TOTAL_COLUMNS, BN)):
        key_tile_start = tile_index * BN
        key_columns = key_tile_start + tl.arange(0, BN)
        scores = _mxfp4_sequence_score_tile(
            q,
            q_scale,
            K,
            SK,
            MASK,
            SINK,
            query_rows,
            key_columns,
            MASK_STRIDE_Q,
            MASK_STRIDE_K,
            SINK_STRIDE,
            Q_ROWS,
            K_ROWS,
            QK_COLUMNS,
            LOGICAL_DIM,
            SINK_COUNT,
            TOTAL_COLUMNS,
            SOFTCAP,
            CAUSAL,
            WINDOW_LEFT,
            WINDOW_RIGHT,
            HAS_MASK,
            MASK_IS_BOOL,
            HAS_SINK,
            BM,
            BN,
            BK_BYTES,
        )
        invalid_scores = tl.sum(
            ((scores != scores) | (scores == float("inf"))).to(tl.int32),
            axis=1,
        )
        has_invalid_scores = has_invalid_scores | (tl.sum(invalid_scores, 0) > 0)
        row_max = tl.maximum(row_max, tl.max(scores, axis=1))
    row_max_finite = (
        (row_max == row_max)
        & (row_max != float("inf"))
        & (row_max != float("-inf"))
    )
    row_max = tl.where(row_max_finite, row_max, 0.0)

    numerator = tl.full((BM, BV), 0.0, tl.float32)
    denominator = tl.full((BM,), 0.0, tl.float32)
    has_invalid_probabilities = tl.full((), False, tl.int1)
    has_invalid_exponents = tl.full((), False, tl.int1)
    for tile_index in range(0, tl.cdiv(TOTAL_COLUMNS, BN)):
        key_tile_start = tile_index * BN
        key_columns = key_tile_start + tl.arange(0, BN)
        scores = _mxfp4_sequence_score_tile(
            q,
            q_scale,
            K,
            SK,
            MASK,
            SINK,
            query_rows,
            key_columns,
            MASK_STRIDE_Q,
            MASK_STRIDE_K,
            SINK_STRIDE,
            Q_ROWS,
            K_ROWS,
            QK_COLUMNS,
            LOGICAL_DIM,
            SINK_COUNT,
            TOTAL_COLUMNS,
            SOFTCAP,
            CAUSAL,
            WINDOW_LEFT,
            WINDOW_RIGHT,
            HAS_MASK,
            MASK_IS_BOOL,
            HAS_SINK,
            BM,
            BN,
            BK_BYTES,
        )
        (
            numerator_partial,
            denominator_partial,
            invalid_probability_tile,
            invalid_exponent_tile,
        ) = _mxfp4_sequence_probability_value_partial(
            scores,
            row_max,
            query_rows,
            key_columns,
            key_tile_start,
            V,
            SV,
            Q_ROWS,
            K_ROWS,
            TOTAL_COLUMNS,
            VALUE_ROWS,
            VALUE_COLUMNS,
            BM,
            BN,
            BV,
        )
        numerator = numerator + numerator_partial
        denominator = denominator + denominator_partial
        has_invalid_probabilities = (
            has_invalid_probabilities | invalid_probability_tile
        )
        has_invalid_exponents = has_invalid_exponents | invalid_exponent_tile

    denominator = tl.where(denominator > 0.0, denominator, 1.0)
    result = tl.div_rn(numerator, denominator[:, None])
    value_rows = tl.arange(0, BV)
    tl.store(
        OUT + query_rows[:, None] * VALUE_ROWS + value_rows[None, :],
        result,
        mask=(query_rows[:, None] < Q_ROWS)
        & (value_rows[None, :] < VALUE_ROWS),
    )
    status_flags = (
        has_invalid_scores.to(tl.int32)
        | has_invalid_probabilities.to(tl.int32)
        | (has_invalid_exponents.to(tl.int32) << 1)
    )
    tl.store(STATUS + program_id.to(tl.int64), status_flags)


def _validate_raw_operand(name: str, operand: MXFP4SequenceRawOperand) -> None:
    if not isinstance(operand, MXFP4SequenceRawOperand):
        raise TypeError(f"{name} must be an MXFP4SequenceRawOperand")
    if operand.rows < 1 or operand.columns < 32 or operand.columns % 32:
        raise ValueError(f"{name} must have rows and 32-padded physical columns")
    groups = operand.columns // 32
    if (operand.codes.dtype != torch.uint8
            or tuple(operand.codes.shape) != (operand.rows * groups, 16)
            or not operand.codes.is_contiguous()):
        raise ValueError(f"{name} codes must be contiguous uint8 [rows * groups, 16]")
    if (operand.scales.dtype != torch.uint8
            or tuple(operand.scales.shape) != (operand.rows * groups,)
            or not operand.scales.is_contiguous()):
        raise ValueError(f"{name} scales must be contiguous uint8 [rows * groups]")
    if operand.codes.device != operand.scales.device:
        raise ValueError(f"{name} codes and scales must share a device")


def launch_mxfp4_sequence_attention(
    request: MXFP4SequenceAttentionRequest,
) -> torch.Tensor:
    """Launch one bounded, one-head MXFP4 attention request.

    The mask is a per-head view broadcastable to ``[query_rows, key_length]``;
    its broadcast strides are passed directly to Triton. Sink logits are a
    scalar or one-dimensional per-head tensor and are appended after keys, so
    causal and window visibility never mask them. The returned tensor is
    ``[query_rows, value_channels]`` in ``request.output_dtype``.
    """
    if not isinstance(request, MXFP4SequenceAttentionRequest):
        raise TypeError("request must be an MXFP4SequenceAttentionRequest")
    for name in ("query", "key", "value"):
        _validate_raw_operand(name, getattr(request, name))
    q, k, v = request.query, request.key, request.value
    if q.codes.device != k.codes.device or q.codes.device != v.codes.device:
        raise ValueError("Q/K/V packed operands must share a device")
    if q.codes.device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("fused MXFP4 sequence attention requires CUDA")
    capability = torch.cuda.get_device_capability(q.codes.device)
    if capability[0] != 12:
        raise RuntimeError("fused MXFP4 sequence attention requires an SM12x device")
    if not hasattr(tl, "dot_scaled"):
        raise RuntimeError("fused MXFP4 sequence attention requires Triton tl.dot_scaled")
    if (q.columns != k.columns or request.logical_dim < MIN_SCORE_DIM
            or request.logical_dim > MAX_SCORE_DIM):
        raise ValueError("Q/K payload widths must match and score_dim must be in [64, 256]")
    if q.columns > MAX_SCORE_DIM or q.columns < MIN_SCORE_DIM:
        raise ValueError("Q/K physical widths must be in [64, 256]")
    if request.key_length != k.rows or request.key_length < 1:
        raise ValueError("key_length must equal the positive K row count")
    if v.rows < MIN_VALUE_CHANNELS or v.rows > MAX_VALUE_CHANNELS:
        raise ValueError("value channels must be in [16, 128]")
    if v.columns < triton.cdiv(request.key_length, 32) * 32:
        raise ValueError("V must contain all key columns padded to a 32-value group")
    if q.codes.device != q.scales.device or q.codes.device != k.scales.device:
        raise ValueError("Q/K/V operands must share a CUDA device")
    if not math.isfinite(request.softcap):
        raise ValueError("softcap must be finite")
    if request.window is not None:
        if (len(request.window) != 2 or request.window[0] < 0
                or request.window[1] < 0):
            raise ValueError("window extents must be a non-negative pair")

    sink = request.sink_logits
    if sink is None:
        sink_count, sink_stride = 0, 0
    else:
        if sink.ndim == 0:
            sink = sink.reshape(1)
        if sink.ndim != 1 or not sink.is_floating_point():
            raise ValueError("per-head sink logits must be a floating scalar or vector")
        if sink.device != q.codes.device:
            raise ValueError("sink logits must be on the Q/K/V device")
        if sink.numel():
            sink_max = float(sink.amax().float().item())
            if math.isnan(sink_max) or sink_max == math.inf:
                raise ValueError("sink logits cannot contain NaN or positive infinity")
        sink_count, sink_stride = int(sink.numel()), int(sink.stride(0))
    total_columns = request.key_length + sink_count
    if total_columns > MAX_TOTAL_KEYS:
        raise ValueError(
            f"key and sink columns exceed the fused kernel cap of {MAX_TOTAL_KEYS}"
        )

    mask = request.attn_mask
    mask_stride_q = mask_stride_k = 0
    mask_is_bool = False
    if mask is None:
        mask_ptr = q.codes
    else:
        if mask.device != q.codes.device:
            raise ValueError("attention mask must be on the Q/K/V device")
        if (mask.dtype != torch.bool and not mask.is_floating_point()
                and mask.dtype not in SUPPORTED_INTEGER_MASK_DTYPES):
            raise ValueError("attention mask must be boolean, integer, or floating-point")
        if mask.is_floating_point() and mask.numel():
            mask_max = float(mask.amax().float().item())
            if math.isnan(mask_max) or mask_max == math.inf:
                raise ValueError("attention mask cannot contain NaN or positive infinity")
        try:
            mask = torch.broadcast_to(mask, (q.rows, request.key_length))
        except RuntimeError as exc:
            raise ValueError("attention mask is not broadcastable to [query_rows, key_length]") from exc
        mask_is_bool = mask.dtype == torch.bool
        mask_stride_q, mask_stride_k = (int(mask.stride(0)), int(mask.stride(1)))
        mask_ptr = mask

    if request.window is None:
        window_left = window_right = -1
    else:
        window_left, window_right = request.window
    output = torch.empty(
        (q.rows, v.rows), device=q.codes.device, dtype=request.output_dtype,
    )
    status = torch.zeros(
        (triton.cdiv(q.rows, QUERY_TILE_ROWS),),
        device=q.codes.device,
        dtype=torch.int32,
    )
    is_long = total_columns > SHORT_MAX_TOTAL_KEYS
    block_n = LONG_KEY_TILE if is_long else max(
        MIN_KEY_TILE, triton.next_power_of_2(total_columns),
    )
    block_d_bytes = triton.next_power_of_2(q.columns // 2)
    block_v = triton.next_power_of_2(v.rows)
    kernel = (
        _mxfp4_sequence_attention_long_kernel
        if is_long else _mxfp4_sequence_attention_kernel
    )
    kernel[(triton.cdiv(q.rows, QUERY_TILE_ROWS),)](
        q.codes,
        k.codes,
        v.codes,
        q.scales,
        k.scales,
        v.scales,
        mask_ptr,
        q.codes if sink is None else sink,
        output,
        status,
        mask_stride_q,
        mask_stride_k,
        sink_stride,
        q.rows,
        k.rows,
        v.rows,
        q.columns,
        v.columns,
        request.logical_dim,
        sink_count,
        total_columns,
        request.softcap,
        request.causal,
        window_left,
        window_right,
        mask is not None,
        mask_is_bool,
        sink is not None,
        QUERY_TILE_ROWS,
        block_n,
        block_d_bytes,
        block_v,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if int(status.max().item()) != 0:
        raise ValueError(
            "fused MXFP4 attention produced invalid logits/probabilities or an "
            "E8M0 PNQ exponent outside [-127, 127]"
        )
    return output
