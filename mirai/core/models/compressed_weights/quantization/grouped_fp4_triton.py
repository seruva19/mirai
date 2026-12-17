"""Grouped packed projections that decode only the current GEMM tile."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import triton
import triton.language as tl
import torch

from ..packed.packed_stream_prefetch import save_packed_reuse, with_packed_reuse
from .blockwise_fp8 import BlockwiseFP8Meta, _validate_blockwise_fp8_layout
from .blockwise_fp8_triton import _decode_e4m3_value
from .gguf_quant import GGUF_TYPE_SIZE, _table, gguf_num_superblocks
from .int4_quant import INT4_BLOCK_SIZE, validate_int4_layout
from .output_buffer import validate_output_buffer


@dataclass(frozen=True)
class GroupedFP4PageTable:
    """Published page-table fields for one packed grouped FP4 projection.

    The three field indices address rows in ``page_table``. Their logical
    lengths are bytes, before the graph table's unused page tail is padded.
    The caller keeps the published page leases alive through kernel completion.
    """

    arena_bytes: torch.Tensor
    page_table: torch.Tensor
    page_bytes: int
    max_pages_per_field: int
    codes_field_index: int
    scales_field_index: int
    global_scales_field_index: int
    codes_length_bytes: int
    scales_length_bytes: int
    global_scales_length_bytes: int


@triton.jit
def _page_table_byte(
    Arena, PageTable, byte_offset, caller_mask,
    FIELD_INDEX: tl.constexpr, LENGTH_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr, MAX_PAGES: tl.constexpr, ARENA_PAGES: tl.constexpr,
):
    byte_offset = byte_offset.to(tl.int64)
    logical_valid = caller_mask & (byte_offset >= 0) & (byte_offset < LENGTH_BYTES)
    safe_offset = tl.where(logical_valid, byte_offset, 0)
    logical_page = safe_offset // PAGE_BYTES
    in_page = safe_offset % PAGE_BYTES
    table_valid = logical_valid & (logical_page < MAX_PAGES)
    table_index = FIELD_INDEX * MAX_PAGES + logical_page
    page_id = tl.load(PageTable + table_index, table_valid, -1).to(tl.int64)
    page_valid = table_valid & (page_id >= 0) & (page_id < ARENA_PAGES)
    safe_page_id = tl.where(page_valid, page_id, 0)
    arena_offset = safe_page_id * PAGE_BYTES + in_page
    return tl.load(Arena + arena_offset, page_valid, 0).to(tl.uint32)


@triton.jit
def _page_table_fp32(
    Arena, PageTable, group, FIELD_INDEX: tl.constexpr, LENGTH_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr, MAX_PAGES: tl.constexpr, ARENA_PAGES: tl.constexpr,
):
    byte_offset = group.to(tl.int64) * 4
    b0 = _page_table_byte(Arena, PageTable, byte_offset, True, FIELD_INDEX, LENGTH_BYTES,
                          PAGE_BYTES, MAX_PAGES, ARENA_PAGES)
    b1 = _page_table_byte(Arena, PageTable, byte_offset + 1, True, FIELD_INDEX, LENGTH_BYTES,
                          PAGE_BYTES, MAX_PAGES, ARENA_PAGES)
    b2 = _page_table_byte(Arena, PageTable, byte_offset + 2, True, FIELD_INDEX, LENGTH_BYTES,
                          PAGE_BYTES, MAX_PAGES, ARENA_PAGES)
    b3 = _page_table_byte(Arena, PageTable, byte_offset + 3, True, FIELD_INDEX, LENGTH_BYTES,
                          PAGE_BYTES, MAX_PAGES, ARENA_PAGES)
    bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _fp4_value(nibble):
    exponent = (nibble >> 1) & 3
    mantissa = (nibble & 1).to(tl.float32)
    power = ((exponent.to(tl.uint32) + 126) << 23).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, 0.5 * mantissa, (1.0 + 0.5 * mantissa) * power)
    sign_bit = (nibble.to(tl.uint32) & 8) << 28
    return (value.to(tl.uint32, bitcast=True) | sign_bit).to(tl.float32, bitcast=True)


@triton.jit
def _fp4_scale(code, global_scale, MX: tl.constexpr):
    if MX:
        # Code zero represents the smallest E8M0 power of two, a subnormal in FP32.
        bits = tl.where(code == 0, 0x00400000, code.to(tl.int32) << 23)
        return bits.to(tl.float32, bitcast=True)
    exponent = ((code >> 3) & 15).to(tl.int32)
    mantissa = (code & 7).to(tl.float32)
    power = ((exponent + 120) << 23).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, mantissa * 0.001953125, (1.0 + mantissa * 0.125) * power)
    value = tl.where((code & 127) == 127, float("nan"), value)
    sign_bit = (code.to(tl.uint32) & 128) << 24
    signed = (value.to(tl.uint32, bitcast=True) | sign_bit).to(tl.float32, bitcast=True)
    return signed * global_scale


@triton.jit
def _gguf_word(pointer, shift: tl.constexpr, valid):
    return tl.load(pointer + shift, valid, 0).to(tl.uint32)


@triton.jit
def _gguf_value(Codes, Grid, Signs, group, flat, valid, BLOCKS: tl.constexpr, GGUF_BYTES: tl.constexpr):
    # Byte layout and tables match the reference codecs in gguf_quant.py.
    block = Codes + (group.to(tl.int64) * BLOCKS + flat // 256) * GGUF_BYTES
    index = flat % 256
    if GGUF_BYTES == 56:
        sub = index // 8
        pair = sub // 2
        low = _gguf_word(block + sub, 0, valid)
        high = _gguf_word(block + pair, 32, valid)
        flag = (high >> (4 * (sub % 2))) & 15
        grid_id = low | ((flag & 7) << 8)
        delta = tl.where((flag & 8) != 0, -0.125, 0.125)
        scale_bits = (
            (_gguf_word(block, 49, valid) >> 4)
            | ((_gguf_word(block, 51, valid) >> 4) << 4)
            | ((_gguf_word(block, 53, valid) >> 4) << 8)
            | ((_gguf_word(block, 55, valid) >> 4) << 12)
        )
        master = scale_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        scale_word = block + 48 + 2 * (pair // 4)
        word = _gguf_word(scale_word, 0, valid) | (_gguf_word(scale_word, 1, valid) << 8)
        local = (word >> (3 * (pair % 4))) & 7
        scale = master * (2.0 * local.to(tl.float32) + 1.0)
        return (tl.load(Grid + grid_id * 8 + index % 8, valid, 0) + delta) * scale
    scale_bits = _gguf_word(block, 0, valid) | (_gguf_word(block, 1, valid) << 8)
    d = scale_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    if GGUF_BYTES == 74:
        code = block + 2 + 2 * (index // 8)
        selector = _gguf_word(code, 0, valid) | (_gguf_word(code, 1, valid) << 8)
        packed = _gguf_word(block + index // 32, 66, valid)
        scale = (packed >> (4 * ((index // 16) & 1))) & 15
        magnitude = tl.load(Grid + (selector & 511) * 8 + index % 8, valid, 0)
        sign = tl.load(Signs + (selector >> 9), valid, 0)
        value = d * (0.5 + scale.to(tl.float32)) * 0.25 * magnitude
        return tl.where(((sign >> (index % 8)) & 1) == 0, value, -value)
    if GGUF_BYTES == 98:
        packed = block + 66 + 4 * (index // 32)
        scales = (
            _gguf_word(packed, 0, valid) | (_gguf_word(packed, 1, valid) << 8)
            | (_gguf_word(packed, 2, valid) << 16) | (_gguf_word(packed, 3, valid) << 24)
        )
        selector = _gguf_word(block + index // 4, 2, valid)
        magnitude = tl.load(Grid + selector * 4 + index % 4, valid, 0)
        sign = tl.load(Signs + ((scales >> (7 * ((index // 8) & 3))) & 127), valid, 0)
        value = d * (0.5 + (scales >> 28).to(tl.float32)) * 0.5 * magnitude
        return tl.where(((sign >> (index % 8)) & 1) == 0, value, -value)
    high = _gguf_word(block, 2, valid) | (_gguf_word(block, 3, valid) << 8)
    low = _gguf_word(block + index // 64, 4, valid)
    subblock = index // 32
    scale = ((low >> (4 * (subblock & 1))) & 15) | (((high >> (2 * subblock)) & 3) << 4)
    code = _gguf_word(block + subblock * 16 + index % 16, 8, valid)
    nibble = (code >> (4 * ((index // 16) & 1))) & 15
    magnitude = tl.load(Grid + nibble, valid, 0)
    return d * (scale.to(tl.int32) - 32).to(tl.float32) * magnitude


@triton.jit
def _fp8_storage_tile(Codes, Scales, group, top, left, HEIGHT: tl.constexpr, WIDTH: tl.constexpr,
                      BR: tl.constexpr, BC: tl.constexpr):
    # Load in physical row order in both directions. Each supported 32/64
    # tile lies inside a single aligned 128x128 scale cell.
    rows = top.to(tl.int64) + tl.arange(0, BR)
    cols = left.to(tl.int64) + tl.arange(0, BC)
    offset = group.to(tl.int64) * (HEIGHT * WIDTH) + rows[:, None].to(tl.int64) * WIDTH + cols[None, :]
    valid = (rows[:, None] < HEIGHT) & (cols[None, :] < WIDTH)
    code = tl.load(Codes + offset, valid, 0).to(tl.int32)
    scale_index = (group.to(tl.int64) * tl.cdiv(HEIGHT, 128) + top // 128) * tl.cdiv(WIDTH, 128)
    scale = tl.load(Scales + scale_index + left // 128)
    return _decode_e4m3_value(code) * scale


@triton.jit
def _packed_tile(
    X, Codes, Scales, Global, Y, group, begin, row_start, end, column_tile,
    K: tl.constexpr, N: tl.constexpr, M, BLOCKS: tl.constexpr, SCALE_WIDTH: tl.constexpr,
    TRANSPOSED_STORAGE: tl.constexpr, MX: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GGUF_BYTES: tl.constexpr, INT4: tl.constexpr,
    PAGED: tl.constexpr, PAGE_BYTES: tl.constexpr, MAX_PAGES: tl.constexpr, ARENA_PAGES: tl.constexpr,
    CODE_FIELD: tl.constexpr, SCALE_FIELD: tl.constexpr, GLOBAL_FIELD: tl.constexpr,
    CODE_LENGTH_BYTES: tl.constexpr, SCALE_LENGTH_BYTES: tl.constexpr, GLOBAL_LENGTH_BYTES: tl.constexpr,
    FP8: tl.constexpr = False,
    Low=None, Right=None, Alpha=1.0, LORA_RANK: tl.constexpr = 0, LoraRows=0,
):
    rows = row_start.to(tl.int64) + tl.arange(0, BM).to(tl.int64)
    cols = column_tile.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    row_valid = (rows >= 0) & (rows >= begin) & (rows < end) & (rows < M)
    if GGUF_BYTES == 0 and not INT4 and not FP8:
        if PAGED:
            group_scale = _page_table_fp32(
                Codes, Scales, group, GLOBAL_FIELD, GLOBAL_LENGTH_BYTES,
                PAGE_BYTES, MAX_PAGES, ARENA_PAGES,
            )
        else:
            group_scale = tl.load(Global + group)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        if PAGED:
            inputs = start.to(tl.int64) * BK + tl.arange(0, BK).to(tl.int64)
        else:
            inputs = start * BK + tl.arange(0, BK)
        valid = (inputs[:, None] < K) & (cols[None, :] < N)
        if TRANSPOSED_STORAGE:
            flat = cols[None, :] * K + inputs[:, None]
        else:
            flat = inputs[:, None] * N + cols[None, :]
        if PAGED:
            flat = flat.to(tl.int64)
        if FP8:
            tl.static_assert(128 % BN == 0 and 128 % BK == 0)
            if TRANSPOSED_STORAGE:
                weights = tl.trans(_fp8_storage_tile(Codes, Scales, group, column_tile * BN, start * BK, N, K, BN, BK))
            else:
                weights = _fp8_storage_tile(Codes, Scales, group, start * BK, column_tile * BN, K, N, BK, BN)
        elif GGUF_BYTES:
            weights = _gguf_value(Codes, Scales, Global, group, flat, valid, BLOCKS, GGUF_BYTES)
        else:
            if PAGED:
                code_offset = group.to(tl.int64) * (BLOCKS * SCALE_WIDTH // 2) + flat // 2
                packed = _page_table_byte(
                    Codes, Scales, code_offset, valid, CODE_FIELD, CODE_LENGTH_BYTES,
                    PAGE_BYTES, MAX_PAGES, ARENA_PAGES,
                )
            else:
                packed = tl.load(Codes + group.to(tl.int64) * (BLOCKS * SCALE_WIDTH // 2) + flat // 2, valid, 0)
            nibble = (packed >> (4 * (flat & 1))) & 15
            if INT4:
                scale = tl.load(Scales + group.to(tl.int64) * BLOCKS + flat // SCALE_WIDTH, valid, 0)
                signed = nibble.to(tl.int32)
                weights = tl.where(signed < 8, signed, signed - 16).to(tl.float32) * scale
            else:
                if PAGED:
                    scale_offset = group.to(tl.int64) * BLOCKS + flat // SCALE_WIDTH
                    scale = _page_table_byte(
                        Codes, Scales, scale_offset, valid, SCALE_FIELD, SCALE_LENGTH_BYTES,
                        PAGE_BYTES, MAX_PAGES, ARENA_PAGES,
                    )
                else:
                    scale = tl.load(Scales + group.to(tl.int64) * BLOCKS + flat // SCALE_WIDTH, valid, 0)
                weights = _fp4_value(nibble) * _fp4_scale(scale, group_scale, MX)
        x = tl.load(X + rows[:, None] * K + inputs[None, :], row_valid[:, None] & (inputs[None, :] < K), 0)
        acc = tl.dot(x, weights.to(X.dtype.element_ty), acc)
    if LORA_RANK:
        # Match the rounded frozen output that would enter baddbmm. The low
        # projection is computed once per row, independent of the N grid.
        local = rows - begin
        slot = group.to(tl.int64) * LoraRows + local
        update = tl.full((BM, BN), 0, tl.float32)
        for r in range(tl.cdiv(LORA_RANK, 16)):
            rank = r * 16 + tl.arange(0, 16)
            low = tl.load(Low + slot[:, None] * LORA_RANK + rank[None, :],
                          (row_valid & (local < LoraRows))[:, None] & (rank[None, :] < LORA_RANK), 0)
            right = tl.load(Right + (group.to(tl.int64) * N + cols[None, :]) * LORA_RANK + rank[:, None],
                            (cols[None, :] < N) & (rank[:, None] < LORA_RANK), 0)
            update = tl.dot(low, right, update)
        acc = acc.to(X.dtype.element_ty).to(tl.float32) + Alpha * update
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, row_valid[:, None] & (cols[None, :] < N))


@triton.jit(do_not_specialize=["M", "LoraRows"])
def _grouped_fp4(
    X, Codes, Scales, Global, Ends, Y,
    K: tl.constexpr, N: tl.constexpr, M, BLOCKS: tl.constexpr, SCALE_WIDTH: tl.constexpr,
    TRANSPOSED_STORAGE: tl.constexpr, MX: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GGUF_BYTES: tl.constexpr = 0,
    INT4: tl.constexpr = False,
    FP8: tl.constexpr = False,
    Low=None, Right=None, Alpha=1.0, LORA_RANK: tl.constexpr = 0, LoraRows=0,
):
    group = tl.program_id(0)
    begin = tl.load(Ends + group - 1, mask=group > 0, other=0)
    end = tl.load(Ends + group)
    row_start = begin + tl.program_id(1) * BM
    if row_start < end:
        _packed_tile(
            X, Codes, Scales, Global, Y, group, begin, row_start, end, tl.program_id(2),
            K, N, M, BLOCKS, SCALE_WIDTH, TRANSPOSED_STORAGE, MX, BM, BN, BK, GGUF_BYTES, INT4,
            False, 8, 1, 1, 0, 0, 0, 0, 0, 0, FP8,
            Low, Right, Alpha, LORA_RANK, LoraRows,
        )


@triton.jit(do_not_specialize=["GROUPS", "M", "LoraRows"])
def _persistent_grouped_packed(
    X, Codes, Scales, Global, Ends, TileEnds, Y,
    GROUPS, K: tl.constexpr, N: tl.constexpr, M,
    BLOCKS: tl.constexpr, SCALE_WIDTH: tl.constexpr,
    TRANSPOSED_STORAGE: tl.constexpr, MX: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GGUF_BYTES: tl.constexpr, INT4: tl.constexpr,
    PAGED: tl.constexpr, PAGE_BYTES: tl.constexpr, MAX_PAGES: tl.constexpr, ARENA_PAGES: tl.constexpr,
    CODE_FIELD: tl.constexpr, SCALE_FIELD: tl.constexpr, GLOBAL_FIELD: tl.constexpr,
    CODE_LENGTH_BYTES: tl.constexpr, SCALE_LENGTH_BYTES: tl.constexpr, GLOBAL_LENGTH_BYTES: tl.constexpr,
    FP8: tl.constexpr = False,
    Low=None, Right=None, Alpha=1.0, LORA_RANK: tl.constexpr = 0, LoraRows=0,
):
    column_tiles: tl.constexpr = tl.cdiv(N, BN)
    tile_count = tl.load(TileEnds + GROUPS - 1)
    for task in range(tl.program_id(0), tile_count * column_tiles, tl.num_programs(0)):
        row_tile = task // column_tiles
        low = 0
        high = GROUPS - 1
        while low < high:
            middle = (low + high) // 2
            if tl.load(TileEnds + middle) <= row_tile:
                low = middle + 1
            else:
                high = middle
        if PAGED:
            begin = tl.load(Ends + low - 1, mask=low > 0, other=0).to(tl.int64)
            end = tl.load(Ends + low).to(tl.int64)
            begin = tl.minimum(tl.maximum(begin, 0), M)
            end = tl.minimum(tl.maximum(end, 0), M)
            tile_begin = tl.load(TileEnds + low - 1, mask=low > 0, other=0).to(tl.int64)
            row_start = begin + (row_tile.to(tl.int64) - tile_begin) * BM
        else:
            begin = tl.load(Ends + low - 1, mask=low > 0, other=0)
            end = tl.load(Ends + low)
            tile_begin = tl.load(TileEnds + low - 1, mask=low > 0, other=0)
            row_start = begin + (row_tile - tile_begin) * BM
        _packed_tile(
            X, Codes, Scales, Global, Y, low, begin, row_start, end, task % column_tiles,
            K, N, M, BLOCKS, SCALE_WIDTH, TRANSPOSED_STORAGE, MX, BM, BN, BK, GGUF_BYTES, INT4,
            PAGED, PAGE_BYTES, MAX_PAGES, ARENA_PAGES, CODE_FIELD, SCALE_FIELD, GLOBAL_FIELD,
            CODE_LENGTH_BYTES, SCALE_LENGTH_BYTES, GLOBAL_LENGTH_BYTES, FP8,
            Low, Right, Alpha, LORA_RANK, LoraRows,
        )


# TileEnds always counts 16-row tiles, including during tuning.
_PACKED_TUNED_CONFIGS = {}
_PACKED_CONFIGS = [
    triton.Config({"BM": 16, "BN": bn, "BK": bk}, num_warps=warps, num_stages=stages)
    for bn, bk, warps in ((32, 32, 4), (64, 32, 4), (32, 32, 2), (64, 64, 8))
    # Keep tile geometry fixed while probing compiler pipeline depth.
    for stages in (1, 2, 3)
]
@lru_cache(maxsize=None)
def _packed_autotuner(device, bucket, distribution):
    return triton.autotune(
        configs=_PACKED_CONFIGS,
        key=["GROUPS", "K", "N", "BLOCKS", "SCALE_WIDTH", "TRANSPOSED_STORAGE", "MX", "GGUF_BYTES", "INT4", "FP8"],
    )(_persistent_grouped_packed)


@triton.jit
def _segment_tasks(Ends, Local, Tiles, groups, span, BLOCK: tl.constexpr):
    start = tl.program_id(0) * span
    lane = tl.arange(0, BLOCK)
    index = start + lane
    valid = (lane < span) & (index < groups)
    base = tl.load(Ends + start - 1, mask=start > 0, other=0).to(tl.int64)
    end = tl.load(Ends + index, mask=valid, other=0).to(tl.int64)
    previous = tl.load(Ends + index - 1, mask=valid & (index > 0), other=0).to(tl.int64)
    counts = tl.where(valid, (end - previous + 15) // 16, 0).to(tl.int32)
    tl.store(Local + index, end - base, mask=valid)
    tl.store(Tiles + index, tl.cumsum(counts, axis=0), mask=valid)


def persistent_segment_tasks(ends, span):
    """Build local row and BM=16 task ends for all fixed-width segments at once."""
    if ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64} or span <= 0:
        raise ValueError("Expected integer group ends and a positive segment width.")
    if not ends.is_cuda or not ends.numel():
        return None
    span = min(span, ends.numel())
    if span > 4096:
        return None  # Keep the general PyTorch scan for very wide segments.
    ends = ends.contiguous()
    local = torch.empty_like(ends)
    tiles = torch.empty_like(ends, dtype=torch.int32)
    with torch.cuda.device(ends.device):
        _segment_tasks[(triton.cdiv(ends.numel(), span),)](
            ends, local, tiles, ends.numel(), span, BLOCK=triton.next_power_of_2(span),
        )
    return local, tiles


def prepare_persistent_tile_ends(ends, rows, out):
    """Prepare BM=16 cumulative tile counts in caller-owned scratch buffers."""
    if ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64} or not ends.numel():
        raise ValueError("Persistent packed group ends must be a nonempty integer vector.")
    validate_output_buffer(rows, shape=tuple(ends.shape), dtype=ends.dtype, device=ends.device, inputs=(ends, out))
    validate_output_buffer(out, shape=tuple(ends.shape), dtype=torch.int32, device=ends.device, inputs=(ends, rows))
    rows[:1].copy_(ends[:1])
    torch.sub(ends[1:], ends[:-1], out=rows[1:])
    rows.add_(15).floor_divide_(16)
    torch.cumsum(rows, dim=0, dtype=torch.int32, out=out)
    return out


def _validate_group_ends(ends, rows, max_group_rows, *, persistent=False):
    if not ends.numel():
        if rows:
            raise ValueError("Nonempty packed projections require group ends.")
        return
    lengths = ends.diff(prepend=ends.new_zeros(1))
    valid = ((ends >= 0) & (ends <= rows) & (lengths >= 0)).all() & (ends[-1] == rows)
    if not persistent or max_group_rows > 0:
        valid = valid & (lengths <= max_group_rows).all()
    message = "Packed group ends must be ordered, cover all rows, and respect max_group_rows."
    if ends.is_cuda:
        torch._assert_async(valid, message)
    elif not bool(valid):
        raise ValueError(message)


def _launch_packed_projection(
    x, codes, scales, global_scales, ends, result, *, columns, blocks, width,
    transposed, mx=False, gguf_bytes=0, int4=False, max_group_rows, persistent, tile_ends=None, tune=False, use_tuned=False,
    fp8=False, lora=None,
):
    groups = ends.numel()
    epilogue = {}
    if lora is not None:
        low, right, alpha = lora
        if (tune or low.ndim != 3 or low.shape[0] != groups or low.shape[1] < 1
                or not 1 <= low.shape[2] <= 256 or right.shape != (groups, low.shape[2], columns)
                or any(t.device != x.device or t.dtype != x.dtype for t in (low, right))
                or not isinstance(alpha, (float, int)) or not math.isfinite(alpha)):
            raise ValueError("Invalid grouped LoRA factors for the packed projection.")
        validate_output_buffer(result, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=(low, right))
        _validate_group_ends(ends, x.shape[0], low.shape[1])
        epilogue = dict(Low=low.contiguous(), Right=right.transpose(1, 2).contiguous(),
                        Alpha=float(alpha), LORA_RANK=low.shape[2], LoraRows=low.shape[1])
    args = (x.contiguous(), codes.contiguous(), scales.contiguous(), global_scales.contiguous(), ends.contiguous())
    dimensions = (x.shape[1], columns, blocks, width, transposed, mx, 16, 32, 32, gguf_bytes, int4)
    if persistent:
        if tile_ends is None:
            rows = ends.diff(prepend=ends.new_zeros(1))
            tile_ends = torch.cumsum((rows + 15) // 16, dim=0, dtype=torch.int32)
        elif (tile_ends.shape != ends.shape or tile_ends.dtype != torch.int32
              or tile_ends.device != ends.device or not tile_ends.is_contiguous()):
            raise ValueError("Persistent packed tile ends must be a contiguous int32 group vector.")
        programs = min(x.shape[0] * triton.cdiv(columns, 32), torch.cuda.get_device_properties(x.device).multi_processor_count)
        prefix = (*args, tile_ends, result, groups, *dimensions[:2], x.shape[0], *dimensions[2:6])
        suffix = (gguf_bytes, int4, False, 8, 1, 1, 0, 0, 0, 0, 0, 0)
        tuning_key = (x.device, x.dtype, groups, x.shape[1], columns, blocks, width, transposed, mx, gguf_bytes, int4, fp8)
        if tune:
            tuning_key_for_shape = (*tuning_key, x.shape[0])
            autotuner = _packed_autotuner(x.device, x.shape[0], tune)
            autotuner[(programs,)](
                *prefix, **dict(zip(
                    ("GGUF_BYTES", "INT4", "PAGED", "PAGE_BYTES", "MAX_PAGES", "ARENA_PAGES",
                     "CODE_FIELD", "SCALE_FIELD", "GLOBAL_FIELD", "CODE_LENGTH_BYTES",
                     "SCALE_LENGTH_BYTES", "GLOBAL_LENGTH_BYTES"), suffix, strict=True,
                )), FP8=fp8, enable_fp_fusion=not gguf_bytes,
            )
            _PACKED_TUNED_CONFIGS[(tuning_key_for_shape, tune)] = autotuner.best_config
        else:
            config = None
            if use_tuned:
                bucket = 1 << (x.shape[0] - 1).bit_length()
                shape_key = (*tuning_key, bucket)
                distribution = 2 if max_group_rows * max(1, groups // 4) <= x.shape[0] else 1
                config = (_PACKED_TUNED_CONFIGS.get((shape_key, distribution))
                          or _PACKED_TUNED_CONFIGS.get((shape_key, 3 - distribution)))
            tile = (16, 32, 32) if config is None else tuple(config.kwargs[k] for k in ("BM", "BN", "BK"))
            options = {"num_warps": 4} if config is None else {
                "num_warps": config.num_warps, "num_stages": config.num_stages,
            }
            _persistent_grouped_packed[(programs,)](
                *prefix, *tile, *suffix, FP8=fp8, **options, **epilogue, enable_fp_fusion=not gguf_bytes,
            )
    else:
        if tile_ends is not None:
            raise ValueError("Packed tile ends require persistent execution.")
        grid = (groups, triton.cdiv(max_group_rows, 16), triton.cdiv(columns, 32))
        _grouped_fp4[grid](
            *args, result, *dimensions[:2], x.shape[0], *dimensions[2:], FP8=fp8, **epilogue,
            num_warps=4, enable_fp_fusion=not gguf_bytes,
        )


def grouped_fp4_projection(
    x, codes, scales, global_scales, ends, *, columns: int, max_group_rows: int,
    transposed_storage: bool, format: str, persistent: bool = False, out=None, tile_ends=None, tune=False, use_tuned=False,
    lora=None,
):
    """Apply packed FP4 matrices to sorted rows delimited by cumulative group ends."""
    if format not in {"nvfp4", "mxfp4"}:
        raise ValueError("Grouped FP4 needs NVFP4 or MXFP4 payloads.")
    if not x.is_cuda or x.ndim != 2 or x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("Grouped FP4 needs a CUDA FP16 or BF16 activation matrix.")
    width = 32 if format == "mxfp4" else 16
    groups = ends.numel()
    blocks = triton.cdiv(x.shape[1] * columns, width)
    if (
        codes.shape != (groups, blocks, width // 2) or codes.dtype != torch.uint8
        or scales.shape != (groups, blocks) or scales.dtype != torch.uint8
        or global_scales.shape != (groups,) or global_scales.dtype != torch.float32
        or ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64}
        or any(tensor.device != x.device for tensor in (codes, scales, global_scales, ends))
    ):
        raise ValueError("Grouped FP4 payload layout does not match the projection.")
    _validate_group_ends(ends, x.shape[0], max_group_rows, persistent=persistent)
    if out is None:
        result = x.new_empty((x.shape[0], columns))
    else:
        inputs = (x, codes, scales, global_scales, ends) + (() if tile_ends is None else (tile_ends,))
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=inputs)
        result = out
    if x.shape[0] == 0:
        return result
    if min(groups, columns, x.shape[1]) <= 0 or (not persistent and max_group_rows <= 0):
        raise ValueError("Grouped FP4 projection dimensions must be positive.")
    _launch_packed_projection(
        x, codes, scales, global_scales, ends, result, columns=columns, blocks=blocks, width=width,
        transposed=transposed_storage, mx=format == "mxfp4", max_group_rows=max_group_rows, persistent=persistent,
        tile_ends=tile_ends, lora=lora,
        tune=tune, use_tuned=use_tuned,
    )
    return result


def grouped_fp4_page_table_projection(
    x, page_fields: GroupedFP4PageTable, ends, *, columns: int, max_group_rows: int,
    transposed_storage: bool, format: str, out=None, tile_ends=None, output_workspace=None,
):
    """Apply packed FP4 weights directly from a published fixed page table.

    Field rows contain codes, scales, and FP32 global scales at byte offset
    zero. Logical lengths exclude any tail pages padded in the published table.
    ``tile_ends`` may be precomputed by the caller for graph replay. If an
    output is a view into the arena, ``output_workspace`` must be the active
    leased contiguous workspace view containing it; the graph owner guarantees
    that lease is disjoint from published weight pages.
    """
    if format not in {"nvfp4", "mxfp4"}:
        raise ValueError("Grouped page-table projection needs NVFP4 or MXFP4 payloads.")
    if not isinstance(page_fields, GroupedFP4PageTable):
        raise ValueError("Grouped page-table projection needs typed page fields.")
    if (not x.is_cuda or x.ndim != 2 or x.dtype not in {torch.float16, torch.bfloat16}
            or not x.is_contiguous()):
        raise ValueError("Grouped page-table FP4 needs contiguous CUDA FP16 or BF16 activations.")
    if ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64} or ends.device != x.device or not ends.is_contiguous():
        raise ValueError("Grouped page-table FP4 needs contiguous device group ends.")
    if type(columns) is not int or type(max_group_rows) is not int or min(columns, max_group_rows) <= 0:
        raise ValueError("Grouped page-table FP4 projection dimensions must be positive integers.")
    if type(transposed_storage) is not bool:
        raise ValueError("Grouped page-table FP4 storage orientation must be boolean.")

    arena = page_fields.arena_bytes
    table = page_fields.page_table
    page_bytes = page_fields.page_bytes
    max_pages = page_fields.max_pages_per_field
    fields = (
        page_fields.codes_field_index,
        page_fields.scales_field_index,
        page_fields.global_scales_field_index,
    )
    lengths = (
        page_fields.codes_length_bytes,
        page_fields.scales_length_bytes,
        page_fields.global_scales_length_bytes,
    )
    if (not isinstance(arena, torch.Tensor) or arena.device != x.device or arena.dtype != torch.uint8
            or not arena.is_contiguous() or not arena.numel()):
        raise ValueError("Grouped page-table FP4 arena must be nonempty contiguous device bytes.")
    if (not isinstance(table, torch.Tensor) or table.device != x.device or table.dtype != torch.int64
            or table.ndim != 1 or not table.is_contiguous() or not table.numel()):
        raise ValueError("Grouped page-table FP4 page table must be a flat contiguous int64 device tensor.")
    if type(page_bytes) is not int or page_bytes < 8 or page_bytes % 8:
        raise ValueError("Grouped page-table FP4 page bytes must be positive and divisible by eight.")
    if type(max_pages) is not int or max_pages <= 0 or table.numel() % max_pages:
        raise ValueError("Grouped page-table FP4 maximum pages must divide the flat table length.")
    if arena.numel() % page_bytes:
        raise ValueError("Grouped page-table FP4 arena length must contain whole pages.")
    if any(type(value) is not int for value in fields + lengths):
        raise ValueError("Grouped page-table FP4 field indices and lengths must be integers.")
    field_count = table.numel() // max_pages
    if (len(set(fields)) != len(fields) or any(index < 0 or index >= field_count for index in fields)
            or any(length <= 0 for length in lengths)):
        raise ValueError("Grouped page-table FP4 fields must name distinct nonempty table rows.")
    if any(triton.cdiv(length, page_bytes) > max_pages for length in lengths):
        raise ValueError("Grouped page-table FP4 logical field exceeds the published page bound.")
    if output_workspace is not None:
        if (out is None or not isinstance(output_workspace, torch.Tensor)
                or output_workspace.device != x.device or output_workspace.dtype != torch.uint8
                or not output_workspace.is_contiguous() or not output_workspace.numel()):
            raise ValueError("Grouped page-table FP4 output workspace must be a nonempty contiguous byte view with an output.")
        arena_start, arena_end = arena.data_ptr(), arena.data_ptr() + arena.numel()
        workspace_start = output_workspace.data_ptr()
        workspace_end = workspace_start + output_workspace.numel()
        table_start = table.data_ptr()
        table_end = table_start + table.numel() * table.element_size()
        if (workspace_start < arena_start or workspace_end > arena_end
                or workspace_start < table_end and table_start < workspace_end):
            raise ValueError("Grouped page-table FP4 output workspace must lie inside the arena and outside the page table.")

    groups = ends.numel()
    if groups <= 0 or x.shape[1] <= 0:
        raise ValueError("Grouped page-table FP4 projection dimensions must be positive.")
    width = 32 if format == "mxfp4" else 16
    if x.shape[1] > ((1 << 63) - 1) // columns:
        raise ValueError("Grouped page-table FP4 flattened projection exceeds int64 addressing.")
    blocks = triton.cdiv(x.shape[1] * columns, width)
    expected_lengths = (groups * blocks * (width // 2), groups * blocks, groups * 4)
    if lengths != expected_lengths:
        raise ValueError("Grouped page-table FP4 logical lengths do not match the canonical grouped layout.")
    if any(length > (1 << 63) - 1 for length in lengths):
        raise ValueError("Grouped page-table FP4 field length exceeds int64 addressing.")

    if tile_ends is not None and (
        tile_ends.shape != ends.shape or tile_ends.dtype != torch.int32
        or tile_ends.device != ends.device or not tile_ends.is_contiguous()
    ):
        raise ValueError("Grouped page-table FP4 tile ends must be a contiguous int32 group vector.")
    _validate_group_ends(ends, x.shape[0], max_group_rows, persistent=True)
    inputs = (x, table, ends) + (() if tile_ends is None else (tile_ends,))
    if output_workspace is None:
        inputs += (arena,)
    if out is None:
        result = x.new_empty((x.shape[0], columns))
    else:
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=inputs)
        result = out
        if output_workspace is not None:
            out_start = out.data_ptr()
            out_end = out_start + out.numel() * out.element_size()
            if out_start < workspace_start or out_end > workspace_end:
                raise ValueError("Grouped page-table FP4 output must lie inside its leased workspace view.")
    if x.shape[0] == 0:
        return result

    if tile_ends is None:
        rows_per_group = ends.diff(prepend=ends.new_zeros(1))
        tile_ends = torch.cumsum((rows_per_group + 15) // 16, dim=0, dtype=torch.int32)
    programs = min(
        x.shape[0] * triton.cdiv(columns, 32),
        torch.cuda.get_device_properties(x.device).multi_processor_count,
    )
    arena_pages = arena.numel() // page_bytes
    _persistent_grouped_packed[(programs,)](
        x, arena, table, arena, ends, tile_ends, result,
        groups, x.shape[1], columns, x.shape[0], blocks, width, transposed_storage, format == "mxfp4",
        16, 32, 32, 0, False,
        True, page_bytes, max_pages, arena_pages,
        *fields, *lengths,
        num_warps=4,
    )
    return result


def grouped_gguf_projection(
    x, codes, ends, *, columns, max_group_rows, transposed, format, persistent=False, out=None, tile_ends=None, tune=False, use_tuned=False,
    allow_cpu_reference=False, lora=None,
):
    """Apply GGUF IQ blocks to sorted expert rows."""
    if lora is not None and not x.is_cuda:
        raise ValueError("Fused grouped LoRA requires CUDA.")
    grids = {"gguf_iq2": "grid_iq2xs", "gguf_iq3": "grid", "gguf_iq4": "kvalues"}
    if format != "gguf_iq1" and format not in grids:
        raise ValueError("Grouped GGUF needs IQ1_M, IQ2_XS, IQ3_XXS or IQ4_XS payloads.")
    reference = format == "gguf_iq1" and not x.is_cuda and allow_cpu_reference
    if x.ndim != 2 or (
        not (reference and x.is_floating_point())
        and (not x.is_cuda or x.dtype not in {torch.float16, torch.bfloat16})
    ):
        raise ValueError("Grouped GGUF needs a CUDA FP16 or BF16 activation matrix.")
    groups = ends.numel()
    blocks = gguf_num_superblocks(x.shape[1] * columns)
    width = GGUF_TYPE_SIZE[format]
    if (
        codes.shape != (groups, blocks, width) or codes.dtype != torch.uint8
        or ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64}
        or codes.device != x.device or ends.device != x.device
    ):
        raise ValueError("Grouped GGUF payload layout does not match the projection.")
    _validate_group_ends(ends, x.shape[0], max_group_rows, persistent=persistent)
    if out is None:
        result = x.new_empty((x.shape[0], columns))
    else:
        inputs = (x, codes, ends) + (() if tile_ends is None else (tile_ends,))
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=inputs)
        result = out
    if not x.shape[0]:
        return result
    if min(groups, columns, x.shape[1]) <= 0 or (not persistent and max_group_rows <= 0):
        raise ValueError("Grouped GGUF projection dimensions must be positive.")
    if format == "gguf_iq1":
        from .iq1_m import _grid, dequantize_iq1_m

        if reference:
            shape = (columns, x.shape[1]) if transposed else (x.shape[1], columns)
            boundaries = [0, *ends.tolist()]
            if boundaries != sorted(boundaries) or boundaries[-1] != x.shape[0]:
                raise ValueError("Grouped GGUF row boundaries must cover the activation matrix.")
            for payload, start, stop in zip(codes, boundaries[:-1], boundaries[1:], strict=True):
                if start != stop:
                    weight = dequantize_iq1_m(payload, shape=shape, dtype=x.dtype, device=x.device)
                    result[start:stop] = x[start:stop] @ (weight.T if transposed else weight)
            return result
        table = signs = _grid(x.device)
    else:
        table = _table(grids[format], x.device)
        signs = table if format == "gguf_iq4" else _table("ksigns", x.device)
    if out is not None:
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=(table, signs))
    _launch_packed_projection(
        x, codes, table, signs, ends, result, columns=columns, blocks=blocks, width=256, transposed=transposed,
        gguf_bytes=width, max_group_rows=max_group_rows, persistent=persistent, tile_ends=tile_ends,
        tune=tune, use_tuned=use_tuned, lora=lora,
    )
    return result


def grouped_fp8_projection(
    x, codes, scales, ends, *, columns, max_group_rows, transposed, persistent=False, out=None,
    tile_ends=None, tune=False, use_tuned=False, lora=None,
):
    """Decode 128x128 block-scaled E4M3 weights locally for forward or dX."""
    if not x.is_cuda or x.ndim != 2 or x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("Grouped FP8 needs a CUDA FP16 or BF16 activation matrix.")
    shape = (columns, x.shape[1]) if transposed else (x.shape[1], columns)
    _validate_blockwise_fp8_layout(codes, scales, BlockwiseFP8Meta(shape))
    if (
        codes.ndim != 3 or codes.shape[0] != ends.numel()
        or ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64}
        or any(tensor.device != x.device for tensor in (codes, scales, ends))
    ):
        raise ValueError("Grouped FP8 payload layout does not match the projection.")
    _validate_group_ends(ends, x.shape[0], max_group_rows, persistent=persistent)
    if out is None:
        out = x.new_empty((x.shape[0], columns))
    else:
        inputs = (x, codes, scales, ends) + (() if tile_ends is None else (tile_ends,))
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=inputs)
    if x.shape[0]:
        if not persistent and max_group_rows <= 0:
            raise ValueError("Grouped FP8 requires a positive row bound.")
        _launch_packed_projection(
            x, codes, scales, scales, ends, out, columns=columns, blocks=scales.shape[1] * scales.shape[2],
            width=128, transposed=transposed, fp8=True, max_group_rows=max_group_rows, persistent=persistent,
            tile_ends=tile_ends, tune=tune, use_tuned=use_tuned, lora=lora,
        )
    return out


def grouped_int4_projection(
    x, codes, scales, ends, *, columns, max_group_rows, transposed, persistent=False, out=None, tile_ends=None, tune=False, use_tuned=False,
    lora=None,
):
    """Apply signed block-scaled INT4 to sorted expert rows."""
    if not x.is_cuda or x.ndim != 2 or x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("Grouped INT4 needs a CUDA FP16 or BF16 activation matrix.")
    validate_int4_layout(codes, scales, (x.shape[1], columns))
    groups = ends.numel()
    if (
        codes.ndim != 3 or codes.shape[0] != groups
        or ends.ndim != 1 or ends.dtype not in {torch.int32, torch.int64}
        or any(tensor.device != x.device for tensor in (codes, scales, ends))
    ):
        raise ValueError("Grouped INT4 payload layout does not match the projection.")
    _validate_group_ends(ends, x.shape[0], max_group_rows, persistent=persistent)
    if out is None:
        result = x.new_empty((x.shape[0], columns))
    else:
        inputs = (x, codes, scales, ends) + (() if tile_ends is None else (tile_ends,))
        validate_output_buffer(out, shape=(x.shape[0], columns), dtype=x.dtype, device=x.device, inputs=inputs)
        result = out
    if not x.shape[0]:
        return result
    if min(groups, columns, x.shape[1]) <= 0 or (not persistent and max_group_rows <= 0):
        raise ValueError("Grouped INT4 projection dimensions must be positive.")
    _launch_packed_projection(
        x, codes, scales, scales, ends, result, columns=columns, blocks=codes.shape[1],
        width=INT4_BLOCK_SIZE, transposed=transposed, int4=True, max_group_rows=max_group_rows, persistent=persistent,
        tile_ends=tile_ends, lora=lora,
        tune=tune, use_tuned=use_tuned,
    )
    return result


class _PackedGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key, project_fn, forward_fn):
        save_packed_reuse(ctx)
        ctx.key = key
        ctx.project_fn = project_fn
        return forward_fn(x, key)

    @staticmethod
    @with_packed_reuse
    def backward(ctx, grad_output):
        return ctx.project_fn(grad_output, ctx.key, transposed=True), None, None, None


def packed_grouped_linear(x, key, project_fn, *, forward_fn=None):
    """Apply a frozen packed projection with an exact transpose callback."""
    if forward_fn is None:
        def forward_fn(value, name):
            return project_fn(value, name, transposed=False)
    return _PackedGroupedLinear.apply(x, key, project_fn, forward_fn)


def _silu_gate_backward(gate, up, grad):
    sigmoid = gate.sigmoid()
    return grad * up * sigmoid * (1 + gate * (1 - sigmoid)), grad * torch.nn.functional.silu(gate)


class PackedGroupedSwiGLU(torch.autograd.Function):
    """SwiGLU over frozen projections owned by a packed weight store."""

    @staticmethod
    def forward(ctx, x, offsets, project_fn, gate_up_key, activation, activation_backward, recompute, forward_fn):
        save_packed_reuse(ctx)
        ctx.project_fn = project_fn
        ctx.gate_up_key = gate_up_key
        ctx.activation = activation
        ctx.activation_backward = activation_backward
        ctx.recompute = recompute
        gate, up = PackedGroupedSwiGLU.gates(x, gate_up_key, forward_fn)
        hidden = activation(gate, up)
        if recompute:
            ctx.forward_fn = forward_fn
            ctx.save_for_backward(x, offsets)
        else:
            ctx.save_for_backward(gate, up)
        return forward_fn(hidden, "W_down")

    @staticmethod
    def gates(x, key, project):
        if key is not None:
            return project(x, key).chunk(2, dim=-1)
        return project(x, "W_gate"), project(x, "W_up")

    @staticmethod
    @with_packed_reuse
    def backward(ctx, grad_output):
        def transpose(value, key):
            return ctx.project_fn(value, key, transposed=True)

        if ctx.recompute:
            x, _offsets = ctx.saved_tensors
            gate, up = PackedGroupedSwiGLU.gates(x, ctx.gate_up_key, ctx.forward_fn)
        else:
            gate, up = ctx.saved_tensors
        grad_hidden = transpose(grad_output, "W_down")
        d_gate, d_up = ctx.activation_backward(gate, up, grad_hidden)
        if ctx.gate_up_key is None:
            dx = transpose(d_gate, "W_gate") + transpose(d_up, "W_up")
        else:
            dx = transpose(torch.cat((d_gate, d_up), dim=-1), ctx.gate_up_key)
        return dx, None, None, None, None, None, None, None


def packed_grouped_swiglu(
    x, offsets, project_fn, *, gate_up_key=None, activation=None, activation_backward=None,
    segmented_recompute=True, lora_fn=None, forward_fn=None,
):
    """Run packed SwiGLU, optionally checkpointing differentiable adapter deltas."""
    if activation is None:
        def activation(gate, up):
            return torch.nn.functional.silu(gate) * up

    if activation_backward is None:
        activation_backward = _silu_gate_backward
    if forward_fn is None:
        def forward_fn(value, key):
            return project_fn(value, key, transposed=False)

    if lora_fn is None:
        return PackedGroupedSwiGLU.apply(
            x, offsets, project_fn, gate_up_key, activation, activation_backward, segmented_recompute, forward_fn,
        )

    class Activation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate, up):
            ctx.save_for_backward(gate, up)
            return activation(gate, up)

        @staticmethod
        def backward(ctx, grad_output):
            return activation_backward(*ctx.saved_tensors, grad_output)

    def execute(rows, _offsets):
        def project(value, key):
            base = packed_grouped_linear(value, key, project_fn, forward_fn=forward_fn)
            delta = lora_fn(value, key)
            return base if delta is None else base + delta

        gate, up = PackedGroupedSwiGLU.gates(rows, gate_up_key, project)
        return project(Activation.apply(gate, up), "W_down")

    if segmented_recompute and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint

        return checkpoint(execute, x, offsets, use_reentrant=False)
    return execute(x, offsets)
