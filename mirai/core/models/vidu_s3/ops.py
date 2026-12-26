"""Packed W4A8, NVFP4, and groupwise W8A8 projections."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    dequantize_microscaling,
    normalize_nvfp4_scale_rule,
    quantize_microscaling,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_INTEGER_DTYPES = frozenset({torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64})


def _triton_enabled(x, use_triton):
    return (
        use_triton is not False
        and triton is not None
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )


def pad_w4_shard_width(width: int, tp_size: int) -> int:
    """Return the physical W4 activation width of one tensor-parallel rank."""
    if width < 1 or tp_size < 1 or width % tp_size:
        raise ValueError("Positive width must divide evenly by the positive TP size")
    return ((width // tp_size + 127) // 128) * 128


def _check_w4(k, group_size):
    if k <= 0 or k % 128 or group_size != 16:
        raise ValueError("Planar W4 requires positive K divisible by 128 and groups of 16")


def pack_signmag_w4_planar_k128(
    weight_fp: torch.Tensor,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode W = signed_nibble * integer_group_scale * float_channel_scale."""
    k = weight_fp.shape[-1]
    _check_w4(k, group_size)
    groups = weight_fp.float().unflatten(-1, (-1, group_size))
    maxima = groups.abs().amax(dim=-1)
    channel = maxima.amax(dim=-1) / (7 * 255)
    channel = torch.where(channel > 0, channel, 1)
    scales = (maxima / (7 * channel[..., None])).round().clamp(1, 255).to(torch.uint8)
    integers = (groups / (scales.float() * channel[..., None])[..., None]).round()
    integers = integers.clamp(-7, 7).flatten(-2)
    nibbles = integers.abs().to(torch.uint8) | ((integers < 0).to(torch.uint8) << 3)
    low, high = nibbles.unflatten(-1, (-1, 128)).chunk(2, dim=-1)
    return (low | (high << 4)).flatten(-2), scales, channel


def _signed_nibbles(qweight):
    tiles = qweight.unflatten(-1, (-1, 64))
    nibbles = torch.cat((tiles & 15, tiles >> 4), dim=-1).flatten(-2)
    mag = (nibbles & 7).to(torch.int8)
    return torch.where((nibbles & 8) != 0, -mag, mag)


def unpack_signmag_w4_planar_k128(
    qweight: torch.Tensor,
    group_scale: torch.Tensor,
    channel_scale: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    _check_w4(qweight.shape[-1] * 2, group_size)
    return (
        _signed_nibbles(qweight).float()
        * group_scale.float().repeat_interleave(group_size, dim=-1)
        * channel_scale.float()[..., None]
    )


def dynamic_quantize_activation_int8(
    x: torch.Tensor,
    inv_smooth: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    smoothed = x.float() if inv_smooth is None else x.float() * inv_smooth.float()
    row_scale = smoothed.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127
    return (smoothed / row_scale).round().clamp(-127, 127).to(torch.int8), row_scale


def _tensors_share_values(tensors, cache_owner, cache_attr):
    del cache_owner, cache_attr
    if len(tensors) <= 1:
        return True
    first = tensors[0]
    layout = (first.data_ptr(), first.shape, first.stride(), first.dtype, first.device)
    if all((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) == layout for t in tensors[1:]):
        return True
    # On CUDA, never trigger a host sync via torch.equal(); share only exact aliases.
    if first.is_cuda:
        return False
    return all(torch.equal(t, first) for t in tensors[1:])


def _build_grouped_tile_schedule(counts, num_experts, total_rows, block_m: int = 16):
    offsets = F.pad(counts.cumsum(0), (1, 0))
    tiles_per_expert = (counts + (block_m - 1)) // block_m
    tile_offsets = F.pad(tiles_per_expert.cumsum(0), (1, 0))
    max_tiles = total_rows // block_m + min(num_experts, total_rows)
    tile_ids = torch.arange(max_tiles, device=counts.device, dtype=torch.int64)
    tile_segment = torch.searchsorted(tile_offsets[1:], tile_ids, right=True)
    return offsets, tile_offsets, tile_segment, max_tiles


_VALID_W4A8_TILE_SHAPES: tuple[tuple[int, int], ...] = (
    (16, 32),
    (16, 64),
    (32, 32),
    (32, 64),
    (64, 64),
    (64, 128),
    (128, 64),
)


def select_w4a8_tile_config(
    m: int,
    n: int,
    *,
    packed: bool = True,
    tile_override: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Choose (block_m, block_n, num_warps, num_stages) for W4A8 / INT8 dots."""
    if tile_override is not None:
        bm, bn = int(tile_override[0]), int(tile_override[1])
        if (bm, bn) not in _VALID_W4A8_TILE_SHAPES:
            raise ValueError(f"Unsupported W4A8 tile shape {(bm, bn)}")
        num_warps = 8 if bm * bn > 4096 else 4
        return bm, bn, num_warps, 2
    if not packed:
        if m >= 32 and n >= 64:
            return 32, 64, 4, 2
        return 16, 32, 4, 2
    if m <= 16:
        return (16, 64, 4, 2) if n >= 64 else (16, 32, 4, 2)
    if m <= 32:
        return (32, 64, 4, 2) if n >= 64 else (32, 32, 4, 2)
    if m <= 64:
        return (64, 128, 8, 2) if n >= 128 else (64, 64, 4, 2)
    if n >= 128:
        return 64, 128, 8, 2
    if m >= 128 and n >= 64:
        return 128, 64, 8, 2
    return (64, 64, 4, 2) if n >= 64 else (32, 32, 4, 2)


def select_grouped_w4a8_tile_config(n: int) -> tuple[int, int, int, int]:
    """Choose (block_m, block_n, num_warps, num_stages) for grouped expert dots."""
    if n >= 64:
        return 16, 64, 4, 2
    return 16, 32, 4, 2


if triton is not None:

    @triton.jit
    def _w4a8_int64_dot_accum(
        X,
        W,
        G,
        rows,
        end,
        cols,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        lanes = tl.arange(0, 128)
        rows64 = rows.to(tl.int64)
        cols64 = cols.to(tl.int64)
        accum = tl.full((BLOCK_M, BLOCK_N), 0, tl.int64)
        for block in range(K // 128):
            ks = block * 128 + lanes
            a = tl.load(X + rows64[:, None] * K + ks[None, :], rows[:, None] < end, 0)
            packed = tl.load(
                W + cols64[None, :] * (K // 2) + (block * 64 + lanes[:, None] % 64),
                cols[None, :] < N,
                0,
            ).to(tl.int32)
            nibble = tl.where(lanes[:, None] < 64, packed & 15, packed >> 4)
            magnitude = nibble & 7
            signed = tl.where((nibble & 8) == 0, magnitude, -magnitude)
            scale = tl.load(
                G + cols64[None, :] * (K // 16) + ks[:, None] // 16,
                cols[None, :] < N,
                0,
            ).to(tl.int32)
            low = tl.dot(a, (signed * (scale & 15)).to(tl.int8))
            high = tl.dot(a, (signed * (scale >> 4)).to(tl.int8))
            # Each 128-column integer dot fits INT32; accumulate exactly in INT64
            # to avoid FP32 cancellation across K tiles, converting once at exit.
            accum = accum + low.to(tl.int64) + high.to(tl.int64) * 16
        return accum.to(tl.float32)

    @triton.jit
    def _quantized_dot_tile(
        X,
        W,
        G,
        Y,
        tile_start,
        end,
        N: tl.constexpr,
        K: tl.constexpr,
        GROUP: tl.constexpr,
        PACKED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tile_start.to(tl.int64) + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        if PACKED:
            accum = _w4a8_int64_dot_accum(
                X, W, G, rows, end, cols, N, K, BLOCK_M, BLOCK_N
            )
        else:
            lanes = tl.arange(0, triton.next_power_of_2(max(GROUP, 32)))
            accum = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
            for group in range(K // GROUP):
                ks = group * GROUP + lanes
                a = tl.load(
                    X + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < end) & (lanes[None, :] < GROUP),
                    0,
                )
                b = tl.load(
                    W + cols[None, :] * K + ks[:, None],
                    (cols[None, :] < N) & (lanes[:, None] < GROUP),
                    0,
                )
                scale = tl.load(G + cols * (K // GROUP) + group, cols < N, 0)
                accum = tl.fma(tl.dot(a, b).to(tl.float32), scale[None, :], accum)
        tl.store(
            Y + rows[:, None] * N + cols[None, :],
            accum,
            (rows[:, None] < end) & (cols[None, :] < N),
        )

    @triton.jit
    def _quantized_dot(
        X,
        W,
        G,
        Y,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        GROUP: tl.constexpr,
        PACKED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        _quantized_dot_tile(
            X,
            W,
            G,
            Y,
            tl.program_id(0).to(tl.int64) * BLOCK_M,
            M,
            N,
            K,
            GROUP,
            PACKED,
            BLOCK_M,
            BLOCK_N,
        )

    @triton.jit
    def _quantized_dot_scaled_store(
        X,
        W,
        G,
        RS,
        CS,
        Y,
        tile_start,
        end,
        col_offset,
        STRIDE_Y: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tile_start.to(tl.int64) + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        accum = _w4a8_int64_dot_accum(
            X, W, G, rows, end, cols, N, K, BLOCK_M, BLOCK_N
        )
        row_scale = tl.load(RS + rows, rows < end, 0.0).to(tl.float32)
        chan_scale = tl.load(CS + cols, cols < N, 0.0).to(tl.float32)
        out = accum * (row_scale[:, None] * chan_scale[None, :])
        tl.store(
            Y + rows[:, None] * STRIDE_Y + (col_offset + cols[None, :]),
            out.to(Y.dtype.element_ty),
            (rows[:, None] < end) & (cols[None, :] < N),
        )

    @triton.jit
    def _quantized_dot_tp4_col(
        X,
        RS,
        W0,
        G0,
        CS0,
        W1,
        G1,
        CS1,
        W2,
        G2,
        CS2,
        W3,
        G3,
        CS3,
        Y,
        M,
        LOCAL_N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile_start = tl.program_id(0).to(tl.int64) * BLOCK_M
        rank = tl.program_id(2)
        stride_y: tl.constexpr = 4 * LOCAL_N
        if rank == 0:
            _quantized_dot_scaled_store(
                X, W0, G0, RS, CS0, Y, tile_start, M, 0, stride_y, LOCAL_N, K, BLOCK_M, BLOCK_N
            )
        elif rank == 1:
            _quantized_dot_scaled_store(
                X,
                W1,
                G1,
                RS,
                CS1,
                Y,
                tile_start,
                M,
                LOCAL_N,
                stride_y,
                LOCAL_N,
                K,
                BLOCK_M,
                BLOCK_N,
            )
        elif rank == 2:
            _quantized_dot_scaled_store(
                X,
                W2,
                G2,
                RS,
                CS2,
                Y,
                tile_start,
                M,
                2 * LOCAL_N,
                stride_y,
                LOCAL_N,
                K,
                BLOCK_M,
                BLOCK_N,
            )
        else:
            _quantized_dot_scaled_store(
                X,
                W3,
                G3,
                RS,
                CS3,
                Y,
                tile_start,
                M,
                3 * LOCAL_N,
                stride_y,
                LOCAL_N,
                K,
                BLOCK_M,
                BLOCK_N,
            )

    @triton.jit
    def _quantized_dot_tp4_row(
        Q0,
        RS0,
        W0,
        G0,
        CS0,
        Q1,
        RS1,
        W1,
        G1,
        CS1,
        Q2,
        RS2,
        W2,
        G2,
        CS2,
        Q3,
        RS3,
        W3,
        G3,
        CS3,
        Y,
        M,
        N: tl.constexpr,
        K_LOCAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        row_mask = rows < M
        col_mask = cols < N

        rs0 = tl.load(RS0 + rows, row_mask, 0.0).to(tl.float32)
        cs0 = tl.load(CS0 + cols, col_mask, 0.0).to(tl.float32)
        total = _w4a8_int64_dot_accum(
            Q0, W0, G0, rows, M, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
        ) * (rs0[:, None] * cs0[None, :])

        rs1 = tl.load(RS1 + rows, row_mask, 0.0).to(tl.float32)
        cs1 = tl.load(CS1 + cols, col_mask, 0.0).to(tl.float32)
        total = total + _w4a8_int64_dot_accum(
            Q1, W1, G1, rows, M, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
        ) * (rs1[:, None] * cs1[None, :])

        rs2 = tl.load(RS2 + rows, row_mask, 0.0).to(tl.float32)
        cs2 = tl.load(CS2 + cols, col_mask, 0.0).to(tl.float32)
        total = total + _w4a8_int64_dot_accum(
            Q2, W2, G2, rows, M, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
        ) * (rs2[:, None] * cs2[None, :])

        rs3 = tl.load(RS3 + rows, row_mask, 0.0).to(tl.float32)
        cs3 = tl.load(CS3 + cols, col_mask, 0.0).to(tl.float32)
        total = total + _w4a8_int64_dot_accum(
            Q3, W3, G3, rows, M, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
        ) * (rs3[:, None] * cs3[None, :])

        tl.store(
            Y + rows[:, None] * N + cols[None, :],
            total,
            row_mask[:, None] & col_mask[None, :],
        )

    @triton.jit
    def _quantized_dot_grouped_tiles(
        X,
        W,
        G,
        Y,
        OFFSETS,
        TILE_OFFSETS,
        TILE_SEGMENT,
        EXPERT_IDS,
        NUM_SEGMENTS: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        HAS_EXPERT_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        segment = tl.load(TILE_SEGMENT + tile_id).to(tl.int64)
        if segment < NUM_SEGMENTS:
            expert = segment
            if HAS_EXPERT_IDS:
                expert = tl.load(EXPERT_IDS + segment).to(tl.int64)
            local_tile = tile_id - tl.load(TILE_OFFSETS + segment).to(tl.int64)
            start = tl.load(OFFSETS + segment).to(tl.int64)
            end = tl.load(OFFSETS + segment + 1).to(tl.int64)
            _quantized_dot_tile(
                X,
                W + expert * N * (K // 2),
                G + expert * N * (K // 16),
                Y,
                start + local_tile * BLOCK_M,
                end,
                N,
                K,
                16,
                True,
                BLOCK_M,
                BLOCK_N,
            )

    @triton.jit
    def _grouped_w4_dx_kernel(
        DY, W, G, CHANNEL, SMOOTH, DX, OFFSETS, TILE_OFFSETS, TILE_SEGMENT, EXPERT_IDS,
        NUM_SEGMENTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr, PADDED_K: tl.constexpr,
        BF16: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        tile = tl.program_id(0)
        segment = tl.load(TILE_SEGMENT + tile).to(tl.int64)
        if segment >= NUM_SEGMENTS:
            return
        expert = segment
        if EXPERT_IDS is not None:
            expert = tl.load(EXPERT_IDS + segment).to(tl.int64)
        start = tl.load(OFFSETS + segment).to(tl.int64)
        end = tl.load(OFFSETS + segment + 1).to(tl.int64)
        local = tile - tl.load(TILE_OFFSETS + segment).to(tl.int64)
        rows = start + local * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        # Each 128-column plane stores columns i and i+64 in one byte.
        byte = (cols // 128) * 64 + cols % 64
        shift = ((cols // 64) % 2) * 4
        acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
        for block in range(tl.cdiv(N, BLOCK_N)):
            n = block * BLOCK_N + tl.arange(0, BLOCK_N)
            dy = tl.load(DY + rows[:, None] * N + n[None, :],
                         (rows[:, None] < end) & (n[None, :] < N), 0.0)
            channels = expert * N + n
            packed = tl.load(W + channels[:, None] * (PADDED_K // 2) + byte[None, :],
                             n[:, None] < N, 0)
            scale = tl.load(G + channels[:, None] * (PADDED_K // 16) + cols[None, :] // 16,
                            n[:, None] < N, 0)
            channel = tl.load(CHANNEL + channels, n < N, 0.0).to(tl.float32)
            nibble = packed.to(tl.int32) >> shift[None, :]
            signed = tl.where((nibble & 8) != 0, -(nibble & 7), nibble & 7)
            weight = (signed * scale.to(tl.int32)).to(tl.float32) * channel[:, None]
            if BF16:
                acc = tl.dot(dy, weight.to(tl.bfloat16), acc)
            else:
                acc = tl.dot(dy, weight, acc, input_precision="ieee")
        smooth = tl.load(SMOOTH + expert * K + cols, cols < K, 0.0).to(tl.float32)
        tl.store(DX + rows[:, None] * K + cols[None, :], acc * smooth[None, :],
                 (rows[:, None] < end) & (cols[None, :] < K))

    @triton.jit
    def _quantized_dot_grouped_tp4_col(
        X,
        RS,
        W0,
        G0,
        CS0,
        W1,
        G1,
        CS1,
        W2,
        G2,
        CS2,
        W3,
        G3,
        CS3,
        Y,
        OFFSETS,
        TILE_OFFSETS,
        TILE_SEGMENT,
        RANK_STRIDE,
        NUM_SEGMENTS: tl.constexpr,
        LOCAL_N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        segment = tl.load(TILE_SEGMENT + tile_id).to(tl.int64)
        if segment < NUM_SEGMENTS:
            expert = segment
            local_tile = tile_id - tl.load(TILE_OFFSETS + segment).to(tl.int64)
            start = tl.load(OFFSETS + segment).to(tl.int64)
            end = tl.load(OFFSETS + segment + 1).to(tl.int64)
            tile_start = start + local_tile * BLOCK_M
            rank = tl.program_id(2)
            rank_stride64 = RANK_STRIDE.to(tl.int64)
            w_off = expert * LOCAL_N * (K // 2)
            g_off = expert * LOCAL_N * (K // 16)
            cs_off = expert * LOCAL_N
            if rank == 0:
                _quantized_dot_scaled_store(
                    X, W0 + w_off, G0 + g_off, RS, CS0 + cs_off, Y,
                    tile_start, end, 0, LOCAL_N, LOCAL_N, K, BLOCK_M, BLOCK_N,
                )
            elif rank == 1:
                _quantized_dot_scaled_store(
                    X, W1 + w_off, G1 + g_off, RS, CS1 + cs_off, Y + rank_stride64,
                    tile_start, end, 0, LOCAL_N, LOCAL_N, K, BLOCK_M, BLOCK_N,
                )
            elif rank == 2:
                _quantized_dot_scaled_store(
                    X, W2 + w_off, G2 + g_off, RS, CS2 + cs_off, Y + 2 * rank_stride64,
                    tile_start, end, 0, LOCAL_N, LOCAL_N, K, BLOCK_M, BLOCK_N,
                )
            else:
                _quantized_dot_scaled_store(
                    X, W3 + w_off, G3 + g_off, RS, CS3 + cs_off, Y + 3 * rank_stride64,
                    tile_start, end, 0, LOCAL_N, LOCAL_N, K, BLOCK_M, BLOCK_N,
                )

    @triton.jit
    def _quantized_dot_grouped_tp4_row(
        Q0,
        RS0,
        W0,
        G0,
        CS0,
        Q1,
        RS1,
        W1,
        G1,
        CS1,
        Q2,
        RS2,
        W2,
        G2,
        CS2,
        Q3,
        RS3,
        W3,
        G3,
        CS3,
        Y,
        OFFSETS,
        TILE_OFFSETS,
        TILE_SEGMENT,
        NUM_SEGMENTS: tl.constexpr,
        N: tl.constexpr,
        K_LOCAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        segment = tl.load(TILE_SEGMENT + tile_id).to(tl.int64)
        if segment < NUM_SEGMENTS:
            expert = segment
            local_tile = tile_id - tl.load(TILE_OFFSETS + segment).to(tl.int64)
            start = tl.load(OFFSETS + segment).to(tl.int64)
            end = tl.load(OFFSETS + segment + 1).to(tl.int64)
            rows = start + local_tile * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            cols = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            row_mask = rows < end
            col_mask = cols < N
            w_off = expert * N * (K_LOCAL // 2)
            g_off = expert * N * (K_LOCAL // 16)
            cs_off = expert * N

            rs0 = tl.load(RS0 + rows, row_mask, 0.0).to(tl.float32)
            cs0 = tl.load(CS0 + cs_off + cols, col_mask, 0.0).to(tl.float32)
            total = _w4a8_int64_dot_accum(
                Q0, W0 + w_off, G0 + g_off, rows, end, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
            ) * (rs0[:, None] * cs0[None, :])

            rs1 = tl.load(RS1 + rows, row_mask, 0.0).to(tl.float32)
            cs1 = tl.load(CS1 + cs_off + cols, col_mask, 0.0).to(tl.float32)
            total = total + _w4a8_int64_dot_accum(
                Q1, W1 + w_off, G1 + g_off, rows, end, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
            ) * (rs1[:, None] * cs1[None, :])

            rs2 = tl.load(RS2 + rows, row_mask, 0.0).to(tl.float32)
            cs2 = tl.load(CS2 + cs_off + cols, col_mask, 0.0).to(tl.float32)
            total = total + _w4a8_int64_dot_accum(
                Q2, W2 + w_off, G2 + g_off, rows, end, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
            ) * (rs2[:, None] * cs2[None, :])

            rs3 = tl.load(RS3 + rows, row_mask, 0.0).to(tl.float32)
            cs3 = tl.load(CS3 + cs_off + cols, col_mask, 0.0).to(tl.float32)
            total = total + _w4a8_int64_dot_accum(
                Q3, W3 + w_off, G3 + g_off, rows, end, cols, N, K_LOCAL, BLOCK_M, BLOCK_N
            ) * (rs3[:, None] * cs3[None, :])

            tl.store(
                Y + rows[:, None] * N + cols[None, :],
                total,
                row_mask[:, None] & col_mask[None, :],
            )


def _integer_dot(x, w):
    if x.device.type == "cpu":
        return x.int() @ w.int().transpose(-1, -2)
    return (x.double() @ w.double().transpose(-1, -2)).to(torch.int64).to(torch.int32)


def _quant_matmul(
    x,
    weight,
    scales,
    group_size,
    *,
    packed,
    use_triton,
    tile_override: tuple[int, int] | None = None,
):
    k = x.shape[-1]
    n = weight.shape[0]
    flat = x.reshape(-1, k).contiguous()
    if flat.shape[0] and _triton_enabled(x, use_triton):
        bm, bn, num_warps, num_stages = select_w4a8_tile_config(
            flat.shape[0], n, packed=packed, tile_override=tile_override
        )
        result = torch.empty(
            (flat.shape[0], n),
            device=x.device,
            dtype=torch.float32,
        )
        _quantized_dot[(triton.cdiv(flat.shape[0], bm), triton.cdiv(n, bn))](
            flat,
            weight.contiguous(),
            scales.contiguous(),
            result,
            flat.shape[0],
            n,
            k,
            group_size,
            packed,
            bm,
            bn,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    elif packed:
        # Keep the unsigned scale in integer arithmetic without narrowing scaled W4 to INT8.
        signed = _signed_nibbles(weight).int()
        scaled = signed * scales.int().repeat_interleave(group_size, dim=-1)
        accumulator_dtype = torch.int64 if x.device.type == "cpu" else torch.float64
        result = torch.zeros((flat.shape[0], n), device=x.device, dtype=accumulator_dtype)
        for start in range(0, k, 128):
            columns = slice(start, start + 128)
            result.add_(_integer_dot(flat[:, columns], scaled[:, columns]))
        result = result.float()
    else:
        activations = flat.unflatten(-1, (-1, group_size)).transpose(0, 1)
        weights = weight.unflatten(-1, (-1, group_size)).transpose(0, 1)
        group_dots = _integer_dot(activations, weights).float()
        # A wider product and sum emulate one FP32 rounding per kernel FMA.
        result = group_dots.new_zeros(flat.shape[0], n)
        for group_dot, scale in zip(group_dots, scales.T):
            result = (result.double() + group_dot.double() * scale.double()).float()
    return result.reshape(*x.shape[:-1], n)


class _FP32ScaleModule(nn.Module):
    _fp32_buffers: tuple[str, ...] = ()

    def _apply(self, fn, recurse=True):
        originals = {name: self._buffers.get(name) for name in self._fp32_buffers}
        super()._apply(fn, recurse=recurse)
        for name, original in originals.items():
            converted = self._buffers.get(name)
            if converted is None or original is None:
                continue
            if converted.dtype != torch.float32:
                self._buffers[name] = (
                    converted.float() if original.is_meta else original.to(converted.device)
                )
        return self


class _SignMagProjection(_FP32ScaleModule):
    _fp32_buffers = ("channel_scale", "inv_smooth")

    def __init__(
        self,
        in_features,
        out_features,
        batch_shape,
        bias,
        group_size,
        *,
        device,
        use_triton,
    ):
        super().__init__()
        packed_in = ((in_features + 127) // 128) * 128
        _check_w4(packed_in, group_size)
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer(
            "qweight",
            torch.zeros(
                (*batch_shape, out_features, packed_in // 2),
                dtype=torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "group_scale",
            torch.ones(
                (*batch_shape, out_features, packed_in // group_size),
                dtype=torch.uint8,
                device=device,
            ),
        )
        self.register_buffer(
            "channel_scale",
            torch.ones(
                (*batch_shape, out_features),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "inv_smooth",
            torch.ones(
                (*batch_shape, in_features),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "bias",
            torch.zeros(
                (*batch_shape, out_features),
                dtype=torch.float32,
                device=device,
            )
            if bias
            else None,
        )

    def _load_float(self, weight, bias, inv_smooth):
        with torch.no_grad():
            if inv_smooth is not None:
                self.inv_smooth.copy_(inv_smooth)
            # W acts on x * inv_smooth, so store the reciprocal factor in W.
            corrected = weight.float() / self.inv_smooth.unsqueeze(-2)
            corrected = F.pad(corrected, (0, self.qweight.shape[-1] * 2 - self.in_features))
            qweight, group_scale, channel_scale = pack_signmag_w4_planar_k128(
                corrected,
                self.group_size,
            )
            self.qweight.copy_(qweight)
            self.group_scale.copy_(group_scale)
            self.channel_scale.copy_(channel_scale)
            if bias is not None:
                self.bias = (
                    bias.detach()
                    .to(
                        device=weight.device,
                        dtype=torch.bfloat16 if bias.dtype == torch.bfloat16 else torch.float32,
                    )
                    .clone()
                )
        return self

    def _quantize(self, x, inv_smooth):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        quantized, row_scale = dynamic_quantize_activation_int8(x, inv_smooth)
        padding = self.qweight.shape[-1] * 2 - self.in_features
        if padding:
            quantized = F.pad(quantized, (0, padding))
        return quantized, row_scale

    def _project(self, x, qweight, group_scale, channel_scale, inv_smooth, bias, use_triton):
        quantized, row_scale = self._quantize(x, inv_smooth)
        return self._project_quantized(
            quantized, row_scale, qweight, group_scale, channel_scale, bias, use_triton
        )

    def _project_quantized(
        self, quantized, row_scale, qweight, group_scale, channel_scale, bias, use_triton
    ):
        output = _quant_matmul(
            quantized,
            qweight,
            group_scale,
            self.group_size,
            packed=True,
            use_triton=self.use_triton if use_triton is None else use_triton,
        ).float() * (row_scale * channel_scale.float())
        return output if bias is None else output + bias.float()


def _launch_grouped_w4_dx(grad, packed, offsets, tile_offsets, segments, expert_ids, output):
    qweight, group_scale, channel_scale, inv_smooth = packed
    k = output.shape[1]
    _grouped_w4_dx_kernel[(segments.numel(), triton.cdiv(k, 64))](
        grad.contiguous(), qweight.contiguous(), group_scale.contiguous(),
        channel_scale.contiguous(), inv_smooth.contiguous(), output,
        offsets, tile_offsets, segments, expert_ids,
        offsets.numel() - 1, grad.shape[1], k, qweight.shape[-1] * 2,
        grad.dtype == torch.bfloat16, 16, 32, 64,
    )


def _w4_input_grad(grad_output, packed, group_size, *, schedule=None, input_dtype=None):
    qweight, group_scale, channel_scale, inv_smooth = packed
    if schedule is not None:
        # TP row projections return FP32 for reduction even with BF16 activations.
        dtype = torch.bfloat16 if input_dtype == torch.bfloat16 else torch.float32
        grad_x = grad_output.new_empty(
            (grad_output.shape[0], inv_smooth.shape[-1]), dtype=input_dtype
        )
        if grad_x.numel():
            _launch_grouped_w4_dx(grad_output.to(dtype), packed, *schedule, grad_x)
        return grad_x
    dtype = (
        torch.bfloat16
        if grad_output.is_cuda and grad_output.dtype == torch.bfloat16
        else torch.float32
    )
    weight = unpack_signmag_w4_planar_k128(qweight, group_scale, channel_scale, group_size)
    with torch.autocast(device_type=grad_output.device.type, enabled=False):
        grad_x = grad_output.to(dtype) @ weight[..., :inv_smooth.shape[-1]].to(dtype)
    return grad_x.float() * inv_smooth.float()


class _SignMagW4A8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, packed, bias, use_triton, dtype, prequantized):
        ctx.save_for_backward(*packed)
        ctx.group_size = projection.group_size
        ctx.input_dtype = x.dtype
        if prequantized is None:
            result = projection._project(x, *packed, bias, use_triton)
        else:
            result = projection._project_quantized(*prequantized, *packed[:3], bias, use_triton)
        return result.to(dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grad_x = _w4_input_grad(grad_output, ctx.saved_tensors, ctx.group_size)
        return grad_x.to(ctx.input_dtype), None, None, None, None, None, None


class _GroupedSignMagW4A8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, expert_ids, offsets, project, tile_offsets, tile_segment):
        ctx.save_for_backward(
            projection.qweight,
            projection.group_scale,
            projection.channel_scale,
            projection.inv_smooth,
            offsets,
            tile_offsets,
            tile_segment,
            expert_ids,
        )
        ctx.group_size = projection.group_size
        ctx.input_dtype = x.dtype
        return project(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        grad_x = _w4_input_grad(
            grad_output, saved[:4], ctx.group_size,
            schedule=saved[4:], input_dtype=ctx.input_dtype,
        )
        return grad_x, None, None, None, None, None, None


class _TP4ColumnW4A8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, use_triton):
        ctx.save_for_backward(
            *(
                tensor
                for shard in projection.shards
                for tensor in (
                    shard.qweight, shard.group_scale, shard.channel_scale, shard.inv_smooth
                )
            )
        )
        ctx.group_sizes = tuple(shard.group_size for shard in projection.shards)
        ctx.input_dtype = x.dtype
        return projection._forward_shared_column(x, use_triton)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        packed = ctx.saved_tensors
        grad_x = None
        parts = grad_output.chunk(len(ctx.group_sizes), dim=-1)
        # Match the order of the reference graph's accumulation into x.
        for index in reversed(range(len(parts))):
            start = index * 4
            grad_part = _w4_input_grad(
                parts[index], packed[start : start + 4], ctx.group_sizes[index]
            ).to(ctx.input_dtype)
            grad_x = grad_part if grad_x is None else grad_x + grad_part
        return grad_x, None, None


class _TP4RowW4A8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projection, use_triton):
        ctx.save_for_backward(
            *(
                tensor
                for shard in projection.shards
                for tensor in (
                    shard.qweight, shard.group_scale, shard.channel_scale, shard.inv_smooth
                )
            )
        )
        ctx.group_sizes = tuple(shard.group_size for shard in projection.shards)
        ctx.input_dtype = x.dtype
        return projection._forward_merged_row(x, use_triton)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        packed = ctx.saved_tensors
        grad_parts = [
            _w4_input_grad(
                grad_output, packed[index * 4 : index * 4 + 4], ctx.group_sizes[index]
            ).to(ctx.input_dtype)
            for index in range(len(ctx.group_sizes))
        ]
        return torch.cat(grad_parts, dim=-1), None, None


class SignMagW4A8Linear(_SignMagProjection):
    def __init__(
        self,
        in_features,
        out_features,
        bias=False,
        group_size=16,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__(
            in_features, out_features, (), bias, group_size, device=device, use_triton=use_triton
        )

    @classmethod
    def from_float(cls, weight, bias=None, inv_smooth=None, group_size=16, *, use_triton=None):
        out_features, in_features = weight.shape
        return cls(
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )._load_float(weight, bias, inv_smooth)

    def forward(self, x, *, use_triton=None, output_dtype=None):
        if torch.is_grad_enabled() and x.requires_grad:
            packed = self.qweight, self.group_scale, self.channel_scale, self.inv_smooth
            return _SignMagW4A8LinearFn.apply(
                x, self, packed, self.bias, use_triton, output_dtype or x.dtype, None
            )
        return self._project(
            x,
            self.qweight,
            self.group_scale,
            self.channel_scale,
            self.inv_smooth,
            self.bias,
            use_triton,
        ).to(output_dtype or x.dtype)

    def forward_quantized(self, quantized, row_scale, *, use_triton=None, output_dtype=None):
        return self._project_quantized(
            quantized,
            row_scale,
            self.qweight,
            self.group_scale,
            self.channel_scale,
            self.bias,
            use_triton,
        ).to(output_dtype or row_scale.dtype)


class GroupedSignMagW4A8Linear(_SignMagProjection):
    def __init__(
        self,
        num_experts,
        in_features,
        out_features,
        bias=False,
        group_size=16,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__(
            in_features,
            out_features,
            (num_experts,),
            bias,
            group_size,
            device=device,
            use_triton=use_triton,
        )
        self.num_experts = num_experts

    @classmethod
    def from_float(cls, weight, bias=None, inv_smooth=None, group_size=16, *, use_triton=None):
        num_experts, out_features, in_features = weight.shape
        return cls(
            num_experts,
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )._load_float(weight, bias, inv_smooth)

    def forward_expert(self, x, expert_id, *, use_triton=None, output_dtype=None):
        if not 0 <= expert_id < self.num_experts:
            raise IndexError("Expert ID out of range")
        if torch.is_grad_enabled() and x.requires_grad:
            return self._forward_expert_grad(x, expert_id, use_triton, output_dtype or x.dtype)
        return self._project(
            x,
            self.qweight[expert_id],
            self.group_scale[expert_id],
            self.channel_scale[expert_id],
            self.inv_smooth[expert_id],
            None if self.bias is None else self.bias[expert_id],
            use_triton,
        ).to(output_dtype or x.dtype)

    def _forward_expert_grad(self, x, expert, use_triton, dtype, prequantized=None):
        packed = (
            self.qweight[expert],
            self.group_scale[expert],
            self.channel_scale[expert],
            self.inv_smooth[expert],
        )
        bias = None if self.bias is None else self.bias[expert]
        return _SignMagW4A8LinearFn.apply(x, self, packed, bias, use_triton, dtype, prequantized)

    def forward_grouped(self, x_sorted, expert_ids, offsets, *, use_triton=None, output_dtype=None):
        if x_sorted.ndim != 2 or x_sorted.shape[-1] != self.in_features:
            raise ValueError("Expected sorted activations with shape [rows, in_features]")
        if offsets.ndim != 1 or expert_ids.ndim != 1 or offsets.shape[0] != expert_ids.shape[0] + 1:
            raise ValueError("Offsets must delimit the sorted rows for each expert ID")
        if expert_ids.dtype not in _INTEGER_DTYPES or offsets.dtype not in _INTEGER_DTYPES:
            raise TypeError("expert_ids and offsets must have integer dtypes")
        ids = expert_ids.tolist()
        bounds = offsets.tolist()
        if (
            bounds[0] != 0
            or bounds[-1] != x_sorted.shape[0]
            or any(start > stop for start, stop in zip(bounds, bounds[1:]))
        ):
            raise ValueError("Offsets must delimit the sorted rows for each expert ID")
        if any(not 0 <= expert < self.num_experts for expert in ids):
            raise IndexError("Expert ID out of range")
        enabled = self.use_triton if use_triton is None else use_triton
        if x_sorted.shape[0] and _triton_enabled(x_sorted, enabled):
            return self._triton_grouped(x_sorted, expert_ids, offsets).to(
                output_dtype or x_sorted.dtype
            )
        return self._forward_grouped(x_sorted, ids, bounds, use_triton, output_dtype)

    def _forward_grouped(self, x_sorted, ids, bounds, use_triton, output_dtype, prequantized=None):
        dtype = output_dtype or x_sorted.dtype
        chunks = []
        for expert, start, stop in zip(ids, bounds, bounds[1:]):
            if start == stop:
                continue
            if prequantized is None:
                chunk = self.forward_expert(
                    x_sorted[start:stop], expert, use_triton=use_triton, output_dtype=dtype
                )
            else:
                quantized, row_scale = prequantized
                if torch.is_grad_enabled() and x_sorted.requires_grad:
                    chunk = self._forward_expert_grad(
                        x_sorted[start:stop],
                        expert,
                        use_triton,
                        dtype,
                        (quantized[start:stop], row_scale[start:stop]),
                    )
                else:
                    chunk = self._project_quantized(
                        quantized[start:stop],
                        row_scale[start:stop],
                        self.qweight[expert],
                        self.group_scale[expert],
                        self.channel_scale[expert],
                        None if self.bias is None else self.bias[expert],
                        use_triton,
                    ).to(dtype)
            chunks.append(chunk)
        if not chunks:
            if torch.is_grad_enabled() and x_sorted.requires_grad:
                return x_sorted.to(dtype).reshape(0, self.out_features)
            return x_sorted.new_empty((0, self.out_features), dtype=dtype)
        return torch.cat(chunks, dim=0)

    def _triton_grouped(self, x, expert_ids, offsets):
        expert_ids = expert_ids.to(device=x.device, dtype=torch.int64).contiguous()
        counts = offsets.to(device=x.device, dtype=torch.int64).diff()
        row_experts = expert_ids.repeat_interleave(counts, output_size=x.shape[0])
        schedule = _build_grouped_tile_schedule(counts, expert_ids.numel(), x.shape[0])
        return self._triton_grouped_scheduled(x, row_experts, *schedule, expert_ids=expert_ids)

    def _triton_grouped_scheduled(
        self,
        x,
        row_experts,
        offsets,
        tile_offsets,
        tile_segment,
        max_tiles,
        *,
        expert_ids=None,
        prequantized=None,
        output_dtype=None,
    ):
        if torch.is_grad_enabled() and x.requires_grad:
            project = partial(
                self._triton_grouped_scheduled,
                row_experts=row_experts,
                offsets=offsets,
                tile_offsets=tile_offsets,
                tile_segment=tile_segment,
                max_tiles=max_tiles,
                expert_ids=expert_ids,
                prequantized=prequantized,
                output_dtype=output_dtype,
            )
            return _GroupedSignMagW4A8Fn.apply(
                x, self, expert_ids, offsets, project, tile_offsets, tile_segment
            )
        if prequantized is None:
            prequantized = self._quantize(x, self.inv_smooth.index_select(0, row_experts))
        quantized, row_scale = prequantized
        n = self.out_features
        bm, bn, num_warps, num_stages = select_grouped_w4a8_tile_config(n)
        dots = torch.empty((x.shape[0], n), device=x.device, dtype=torch.float32)
        _quantized_dot_grouped_tiles[(max_tiles, triton.cdiv(n, bn))](
            quantized.contiguous(),
            self.qweight.contiguous(),
            self.group_scale.contiguous(),
            dots,
            offsets,
            tile_offsets,
            tile_segment,
            expert_ids,
            offsets.numel() - 1,
            n,
            self.qweight.shape[-1] * 2,
            expert_ids is not None,
            bm,
            bn,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        output = dots * (row_scale * self.channel_scale.index_select(0, row_experts))
        output = (
            output if self.bias is None else output + self.bias.index_select(0, row_experts).float()
        )
        return output if output_dtype is None else output.to(output_dtype)


def deshard_tp4_column(weight: torch.Tensor) -> torch.Tensor:
    return weight.flatten(0, 1)


def deshard_tp4_qkv(weight: torch.Tensor, *, tp_size: int | None = None) -> torch.Tensor:
    """Concatenate rank-local, per-head interleaved [H_local, 3, D] rows."""
    if weight.ndim not in {2, 3}:
        raise ValueError("Expected TP-sharded fused QKV weights or biases")
    ranks, rows = weight.shape[:2]
    if ranks < 1 or rows < 1 or rows % 3 or (tp_size is not None and ranks != tp_size):
        raise ValueError("Expected complete interleaved QKV heads per TP rank")
    return deshard_tp4_column(weight)


def deshard_tp4_row(weight: torch.Tensor) -> torch.Tensor:
    return weight.transpose(0, 1).flatten(1, 2)


def deshard_tp4_expert_fc1(weight: torch.Tensor) -> torch.Tensor:
    return weight.transpose(0, 1).flatten(1, 2)


def deshard_tp4_expert_fc2(weight: torch.Tensor) -> torch.Tensor:
    return weight.permute(1, 2, 0, 3).flatten(2, 3)


class _SharedSmoothing:
    def _smooth_projections(self):
        raise NotImplementedError

    def intern_smoothing(self):
        projections = self._smooth_projections()
        if not projections:
            return
        first = projections[0].inv_smooth
        if all(torch.equal(first, part.inv_smooth) for part in projections[1:]):
            for part in projections[1:]:
                part.inv_smooth = first

    def _apply(self, fn, recurse=True):
        # Module._apply converts each buffer independently, including aliases.
        projections = self._smooth_projections()
        shared = projections and all(
            part.inv_smooth is projections[0].inv_smooth for part in projections[1:]
        )
        super()._apply(fn, recurse=recurse)
        if shared:
            for part in projections[1:]:
                part.inv_smooth = projections[0].inv_smooth
        return self


class TP4EmulatedW4A8Linear(_SharedSmoothing, _FP32ScaleModule):
    def _smooth_projections(self):
        return list(self.shards) if self.tp_mode == "column" else []

    _fp32_buffers = ()

    def __init__(
        self,
        in_features,
        out_features,
        tp_mode="column",
        tp_size=4,
        bias=False,
        *,
        logical_in_features=None,
        logical_out_features=None,
        device=None,
        use_triton=None,
    ):
        super().__init__()
        if tp_size < 1 or tp_mode not in {"column", "row"}:
            raise ValueError("Expected positive tp_size and column or row mode")
        if (out_features if tp_mode == "column" else in_features) % tp_size:
            raise ValueError("Sharded dimension must divide evenly by tp_size")
        logical_in = in_features if logical_in_features is None else int(logical_in_features)
        logical_out = out_features if logical_out_features is None else int(logical_out_features)
        if not 0 < logical_in <= in_features or not 0 < logical_out <= out_features:
            raise ValueError("Logical TP4 dimensions must lie in (0, physical_features]")
        if tp_mode == "row" and (logical_in % tp_size or logical_out != out_features):
            raise ValueError("Row-sharded logical_in_features must divide evenly by tp_size")
        if tp_mode == "column" and (logical_out % tp_size or logical_in != in_features):
            raise ValueError("Column-sharded logical_out_features must divide evenly by tp_size")
        self.tp_mode = tp_mode
        self.tp_size = tp_size
        self.in_features = in_features
        self.out_features = out_features
        self.logical_in_features = logical_in
        self.logical_out_features = logical_out
        local_in = in_features // tp_size if tp_mode == "row" else in_features
        local_out = out_features // tp_size if tp_mode == "column" else out_features
        self.shards = nn.ModuleList(
            SignMagW4A8Linear(local_in, local_out, device=device, use_triton=use_triton)
            for _ in range(tp_size)
        )
        self.register_buffer("bias", torch.zeros(out_features, device=device) if bias else None)

    def forward(self, x, *, use_triton=None, output_dtype=None):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        if (
            self.tp_mode == "column"
            and len(self.shards) > 1
            and _tensors_share_values(
                [shard.inv_smooth for shard in self.shards], self, "_shared_inv_smooth_cache"
            )
        ):
            result = (
                _TP4ColumnW4A8LinearFn.apply(x, self, use_triton)
                if torch.is_grad_enabled() and x.requires_grad
                else self._forward_shared_column(x, use_triton)
            )
            return self._finish(result, output_dtype or x.dtype)
        if self.tp_mode == "row" and self._can_merge_tp4_triton(x, use_triton):
            result = (
                _TP4RowW4A8LinearFn.apply(x, self, use_triton)
                if torch.is_grad_enabled() and x.requires_grad
                else self._forward_merged_row(x, use_triton)
            )
            return self._finish(result, output_dtype or x.dtype)
        return self.forward_reference(x, use_triton=use_triton, output_dtype=output_dtype)

    def _can_merge_tp4_triton(self, x, use_triton) -> bool:
        if len(self.shards) != 4 or not x.numel():
            return False
        first = self.shards[0]
        effective = first.use_triton if use_triton is None else use_triton
        if not _triton_enabled(x, effective):
            return False
        return all(
            shard.group_size == 16
            and shard.bias is None
            and shard.out_features == first.out_features
            and shard.in_features == first.in_features
            and shard.in_features > 0
            and shard.in_features % 128 == 0
            and shard.qweight.shape[-1] * 2 == shard.in_features
            for shard in self.shards
        )

    def _forward_shared_column(self, x, use_triton):
        first = self.shards[0]
        quantized, row_scale = first._quantize(x, first.inv_smooth)
        if self._can_merge_tp4_triton(x, use_triton):
            flat_q = quantized.reshape(-1, quantized.shape[-1]).contiguous()
            flat_rs = row_scale.reshape(-1).contiguous()
            local_n = first.out_features
            bm, bn, num_warps, num_stages = select_w4a8_tile_config(
                flat_q.shape[0], local_n, packed=True
            )
            out = torch.empty(
                (flat_q.shape[0], 4 * local_n), device=x.device, dtype=torch.float32
            )
            s0, s1, s2, s3 = self.shards
            _quantized_dot_tp4_col[
                (triton.cdiv(flat_q.shape[0], bm), triton.cdiv(local_n, bn), 4)
            ](
                flat_q,
                flat_rs,
                s0.qweight.contiguous(),
                s0.group_scale.contiguous(),
                s0.channel_scale.contiguous(),
                s1.qweight.contiguous(),
                s1.group_scale.contiguous(),
                s1.channel_scale.contiguous(),
                s2.qweight.contiguous(),
                s2.group_scale.contiguous(),
                s2.channel_scale.contiguous(),
                s3.qweight.contiguous(),
                s3.group_scale.contiguous(),
                s3.channel_scale.contiguous(),
                out,
                flat_q.shape[0],
                local_n,
                flat_q.shape[-1],
                bm,
                bn,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out.reshape(*x.shape[:-1], 4 * local_n)
        return torch.cat(
            [
                shard.forward_quantized(
                    quantized, row_scale, use_triton=use_triton, output_dtype=torch.float32
                )
                for shard in self.shards
            ],
            dim=-1,
        )

    def _forward_merged_row(self, x, use_triton):
        del use_triton
        parts = x.chunk(4, dim=-1)
        quantized_parts = [
            shard._quantize(part, shard.inv_smooth)
            for shard, part in zip(self.shards, parts)
        ]
        k_local = quantized_parts[0][0].shape[-1]
        m = quantized_parts[0][0].numel() // k_local
        n = self.out_features
        q_flats = [q.reshape(m, k_local).contiguous() for q, _ in quantized_parts]
        rs_flats = [rs.reshape(m).contiguous() for _, rs in quantized_parts]
        bm, bn, num_warps, num_stages = select_w4a8_tile_config(
            min(m, 64), min(n, 64), packed=True
        )
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        s0, s1, s2, s3 = self.shards
        _quantized_dot_tp4_row[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            q_flats[0],
            rs_flats[0],
            s0.qweight.contiguous(),
            s0.group_scale.contiguous(),
            s0.channel_scale.contiguous(),
            q_flats[1],
            rs_flats[1],
            s1.qweight.contiguous(),
            s1.group_scale.contiguous(),
            s1.channel_scale.contiguous(),
            q_flats[2],
            rs_flats[2],
            s2.qweight.contiguous(),
            s2.group_scale.contiguous(),
            s2.channel_scale.contiguous(),
            q_flats[3],
            rs_flats[3],
            s3.qweight.contiguous(),
            s3.group_scale.contiguous(),
            s3.channel_scale.contiguous(),
            out,
            m,
            n,
            k_local,
            bm,
            bn,
            num_warps=num_warps,
            num_stages=num_stages,
            enable_fp_fusion=False,
        )
        return out.reshape(*x.shape[:-1], n)

    def forward_reference(self, x, *, use_triton=None, output_dtype=None):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        if self.tp_mode == "column":
            result = torch.cat(
                [
                    shard(x, use_triton=use_triton, output_dtype=torch.float32)
                    for shard in self.shards
                ],
                dim=-1,
            )
        else:
            result = sum(
                shard(part, use_triton=use_triton, output_dtype=torch.float32)
                for shard, part in zip(self.shards, x.chunk(self.tp_size, dim=-1))
            )
        return self._finish(result, output_dtype or x.dtype)

    def _finish(self, result, dtype):
        if self.bias is not None:
            result = result + self.bias.float()
        return result.to(dtype)


class _RouterProjection(nn.Linear):
    def __init__(self, hidden_size, router_hidden, *, device):
        super().__init__(hidden_size, router_hidden, bias=False, device=device)

    def forward(self, x):
        return super().forward(x.to(self.weight.dtype))


class TP4EmulatedRouter(_FP32ScaleModule):
    _fp32_buffers = ("expert_bias",)

    def __init__(
        self, hidden_size, router_hidden=None, num_experts=256, top_k=8, tp_size=4, *, device=None
    ):
        super().__init__()
        if not 1 <= top_k <= num_experts or tp_size < 1:
            raise ValueError("Expected 1 <= top_k <= num_experts and positive tp_size")
        router_hidden = hidden_size // tp_size if router_hidden is None else router_hidden
        if router_hidden < 1:
            raise ValueError("Router hidden width must be positive")
        self.top_k = top_k
        self.proj_r = nn.ModuleList(
            _RouterProjection(hidden_size, router_hidden, device=device) for _ in range(tp_size)
        )
        self.gate_r = nn.ParameterList(
            nn.Parameter(torch.empty(num_experts, router_hidden, device=device))
            for _ in range(tp_size)
        )
        for gate in self.gate_r:
            nn.init.normal_(gate, std=router_hidden**-0.5)
        self.register_buffer(
            "expert_bias", torch.zeros(num_experts, device=device, dtype=torch.float32)
        )

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = sum(
                F.linear(F.gelu(proj(x)).float(), gate.float())
                for proj, gate in zip(self.proj_r, self.gate_r)
            )
        scores = logits.sigmoid()
        indices = torch.topk(scores + self.expert_bias, self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return indices, weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6), logits


def _route_assignments_offsets(expert_ids: torch.Tensor, num_experts: int):
    """Device-only fixed-[E] routing histogram and cumulative int32 offsets (0 host syncs)."""
    flat_ids = expert_ids.reshape(-1).to(dtype=torch.int64)
    order = flat_ids.argsort(stable=True)
    rows = torch.div(order, int(expert_ids.shape[-1]), rounding_mode="floor")
    counts = torch.zeros(int(num_experts), device=flat_ids.device, dtype=torch.int32)
    if flat_ids.numel():
        counts.index_add_(
            0,
            flat_ids,
            torch.ones(flat_ids.numel(), device=flat_ids.device, dtype=torch.int32),
        )
    boundaries = counts.cumsum(0, dtype=torch.int32)
    return rows, order, counts, boundaries


def _route_assignments(expert_ids, *, num_experts: int | None = None):
    flat_ids = expert_ids.reshape(-1).to(dtype=torch.int64)
    order = flat_ids.argsort(stable=True)
    rows = torch.div(order, int(expert_ids.shape[-1]), rounding_mode="floor")
    if flat_ids.numel() == 0:
        empty = flat_ids.new_empty((0,), dtype=torch.int64)
        return rows, order, empty, flat_ids.new_zeros((1,), dtype=torch.int64)
    if num_experts is not None:
        if not flat_ids.is_cuda:
            if int(flat_ids.min()) < 0 or int(flat_ids.max()) >= int(num_experts):
                raise IndexError("Expert ID out of range")
        counts = torch.zeros(int(num_experts), device=flat_ids.device, dtype=torch.int32)
        counts.index_add_(
            0,
            flat_ids,
            torch.ones(flat_ids.numel(), device=flat_ids.device, dtype=torch.int32),
        )
        host_counts = counts.cpu().tolist()
        active_ids: list[int] = []
        active_bounds: list[int] = [0]
        cursor = 0
        for expert_id, count in enumerate(host_counts):
            if count > 0:
                active_ids.append(expert_id)
                cursor += count
                active_bounds.append(cursor)
        ids = torch.tensor(active_ids, device=flat_ids.device, dtype=torch.int64)
        offsets = torch.tensor(active_bounds, device=flat_ids.device, dtype=torch.int64)
        return rows, order, ids, offsets
    sorted_ids = flat_ids.index_select(0, order)
    is_new = torch.ones_like(sorted_ids, dtype=torch.bool)
    if sorted_ids.numel() > 1:
        is_new[1:] = sorted_ids[1:] != sorted_ids[:-1]
    starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
    ids = sorted_ids.index_select(0, starts)
    offsets = torch.cat((starts, starts.new_tensor([sorted_ids.numel()])))
    return rows, order, ids, offsets


def _route_assignments_device(topk_idx, num_experts, device):
    if topk_idx.dtype not in _INTEGER_DTYPES:
        raise TypeError("topk_idx must have an integer dtype")
    flat_ids = topk_idx.reshape(-1).to(device=device, dtype=torch.int64)
    order = flat_ids.argsort(stable=True)
    rows = order // topk_idx.shape[-1]
    row_experts = flat_ids.index_select(0, order)
    counts = torch.zeros(num_experts, device=device, dtype=torch.int64)
    counts.scatter_add_(0, row_experts, torch.ones_like(row_experts))
    return (
        rows,
        order,
        (row_experts, *_build_grouped_tile_schedule(counts, num_experts, flat_ids.numel())),
    )


if triton is not None:

    @triton.jit
    def _segmented_linear_kernel(
        X, W, Y, OFFSETS, TILE_OFFSETS, TILE_SEGMENT,
        E: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        SX_M: tl.constexpr, SX_K: tl.constexpr,
        SW_E: tl.constexpr, SW_N: tl.constexpr, SW_K: tl.constexpr,
    ):
        tile = tl.program_id(0)
        expert = tl.load(TILE_SEGMENT + tile)
        if expert < E:
            start = tl.load(OFFSETS + expert)
            end = tl.load(OFFSETS + expert + 1)
            local = tile - tl.load(TILE_OFFSETS + expert)
            rows = start + local * 16 + tl.arange(0, 16)
            cols = tl.program_id(1) * 32 + tl.arange(0, 32)
            inner = tl.arange(0, 32)
            result = tl.full((16, 32), 0, tl.float32)
            for block in range(tl.cdiv(K, 32)):
                k = block * 32 + inner
                x = tl.load(
                    X + rows[:, None] * SX_M + k[None, :] * SX_K,
                    (rows[:, None] < end) & (k[None, :] < K), other=0,
                )
                w = tl.load(
                    W + expert * SW_E + cols[None, :] * SW_N + k[:, None] * SW_K,
                    (cols[None, :] < N) & (k[:, None] < K), other=0,
                )
                # TF32 truncation can change the next W4A8 activation quantization.
                result = tl.dot(x, w, result, input_precision="ieee")
            tl.store(Y + rows[:, None] * N + cols[None, :], result,
                     (rows[:, None] < end) & (cols[None, :] < N))

    @triton.jit
    def _segmented_linear_dw_kernel(
        X, DY, DW, OFFSETS, N: tl.constexpr, K: tl.constexpr,
        SX_M: tl.constexpr, SX_K: tl.constexpr, SY_M: tl.constexpr, SY_N: tl.constexpr,
    ):
        expert = tl.program_id(0)
        start = tl.load(OFFSETS + expert)
        end = tl.load(OFFSETS + expert + 1)
        if start < end:
            cols = tl.program_id(1) * 32 + tl.arange(0, 32)
            inner = tl.program_id(2) * 32 + tl.arange(0, 32)
            result = tl.full((32, 32), 0, tl.float32)
            for block in range(tl.cdiv(end - start, 32)):
                rows = start + block * 32 + tl.arange(0, 32)
                dy = tl.load(
                    DY + cols[:, None] * SY_N + rows[None, :] * SY_M,
                    (cols[:, None] < N) & (rows[None, :] < end), other=0,
                )
                x = tl.load(
                    X + rows[:, None] * SX_M + inner[None, :] * SX_K,
                    (rows[:, None] < end) & (inner[None, :] < K), other=0,
                )
                result = tl.dot(dy, x, result, input_precision="ieee")
            tl.store(DW + (expert * N + cols[:, None]) * K + inner[None, :], result,
                     (cols[:, None] < N) & (inner[None, :] < K))


def _segmented_linear(x, weight, offsets, tile_offsets, tile_segment):
    experts, outputs, inputs = weight.shape
    out = x.new_empty((x.shape[0], outputs))
    with torch.cuda.device(x.device):
        _segmented_linear_kernel[(tile_segment.numel(), triton.cdiv(outputs, 32))](
            x, weight, out, offsets, tile_offsets, tile_segment,
            experts, outputs, inputs, *x.stride(), *weight.stride(),
        )
    return out


class _SegmentedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets, tile_offsets, tile_segment):
        ctx.save_for_backward(x if weight.requires_grad else None, weight, offsets,
                              tile_offsets, tile_segment)
        return _segmented_linear(x, weight, offsets, tile_offsets, tile_segment)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, offsets, tile_offsets, tile_segment = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            dx = _segmented_linear(grad, weight.transpose(1, 2), offsets, tile_offsets, tile_segment)
        dw = None
        if ctx.needs_input_grad[1]:
            experts, outputs, inputs = weight.shape
            dw = weight.new_zeros(weight.shape)
            with torch.cuda.device(grad.device):
                _segmented_linear_dw_kernel[(experts, triton.cdiv(outputs, 32), triton.cdiv(inputs, 32))](
                    x, grad, dw, offsets, outputs, inputs, *x.stride(), *grad.stride(),
                )
        return dx, dw, None, None, None


class _ExpertShard(nn.Module):
    def __init__(self, num_experts, hidden_size, local_hidden, *, device, use_triton):
        super().__init__()
        self.fc1 = GroupedSignMagW4A8Linear(
            num_experts,
            hidden_size,
            local_hidden,
            device=device,
            use_triton=use_triton,
        )
        self.fc2 = GroupedSignMagW4A8Linear(
            num_experts,
            local_hidden,
            hidden_size,
            device=device,
            use_triton=use_triton,
        )


class TP4EmulatedGroupedW4A8MLP(_SharedSmoothing, nn.Module):
    def _smooth_projections(self):
        return [shard.fc1 for shard in self.shards]

    def __init__(
        self,
        hidden_size,
        expert_hidden_dim,
        num_experts,
        tp_size=4,
        *,
        device=None,
        use_triton=None,
    ):
        super().__init__()
        local_hidden = pad_w4_shard_width(expert_hidden_dim, tp_size)
        self.tp_size = tp_size
        self.expert_hidden_dim = expert_hidden_dim
        self.logical_local_hidden = expert_hidden_dim // tp_size
        self.padded_local_hidden = local_hidden
        self.shards = nn.ModuleList(
            _ExpertShard(
                num_experts,
                hidden_size,
                local_hidden,
                device=device,
                use_triton=use_triton,
            )
            for _ in range(tp_size)
        )

    def forward(self, x, topk_idx, topk_weights, *, use_triton=None, adapter=None):
        flat = x.reshape(-1, x.shape[-1])
        first = self.shards[0].fc1
        enabled = first.use_triton if use_triton is None else use_triton
        if x.numel() and topk_idx.numel() and _triton_enabled(flat, enabled):
            rows, order, schedule = _route_assignments_device(topk_idx, first.num_experts, x.device)
            routed = flat.index_select(0, rows)
            prequantized = self._quantize_shared_fc1(routed, schedule[0])
            if adapter is not None:
                projections = (
                    (
                        partial(
                            shard.fc1._triton_grouped_scheduled,
                            prequantized=prequantized, output_dtype=x.dtype,
                        ),
                        shard.fc2._triton_grouped_scheduled,
                    )
                    for shard in self.shards
                )
                result = adapter(
                    routed, projections, projection_args=schedule,
                    device_schedule=schedule[:-1],
                )
                return self._combine(x, flat, rows, order, result, topk_weights)
            if (
                len(self.shards) == 4
                and routed.shape[0] > 0
                and not (torch.is_grad_enabled() and routed.requires_grad)
                and 4 * routed.shape[0] * self.shards[0].fc1.out_features <= 256 * 1024 * 1024
                and all(
                    shard.fc1.group_size == 16
                    and shard.fc2.group_size == 16
                    and shard.fc1.bias is None
                    and shard.fc2.bias is None
                    and shard.fc1.out_features == self.shards[0].fc1.out_features
                    and shard.fc1.in_features == self.shards[0].fc1.in_features
                    and shard.fc2.out_features == self.shards[0].fc2.out_features
                    and shard.fc2.in_features == self.shards[0].fc2.in_features
                    and shard.fc1.in_features > 0
                    and shard.fc1.in_features % 128 == 0
                    and shard.fc1.qweight.shape[-1] * 2 == shard.fc1.in_features
                    and shard.fc2.in_features > 0
                    and shard.fc2.in_features % 128 == 0
                    and shard.fc2.qweight.shape[-1] * 2 == shard.fc2.in_features
                    for shard in self.shards
                )
            ):
                result = self._forward_merged_tp4_triton(
                    routed, schedule, prequantized, x.dtype
                )
                return self._combine(x, flat, rows, order, result, topk_weights)
            result = sum(
                shard.fc2._triton_grouped_scheduled(
                    F.gelu(
                        shard.fc1._triton_grouped_scheduled(
                            routed, *schedule, prequantized=prequantized, output_dtype=x.dtype
                        )
                    ),
                    *schedule,
                )
                for shard in self.shards
            )
            return self._combine(x, flat, rows, order, result, topk_weights)
        return self._forward_host(
            x, topk_idx, topk_weights, use_triton, share=True, adapter=adapter
        )

    def _forward_merged_tp4_triton(self, routed, schedule, prequantized, act_dtype):
        row_experts, offsets, tile_offsets, tile_segment, max_tiles = schedule
        s0, s1, s2, s3 = self.shards
        total_rows = routed.shape[0]
        num_segments = offsets.numel() - 1
        local_n = s0.fc1.out_features
        if prequantized is not None:
            q_fc1, rs_fc1 = prequantized
            q_fc1_c = q_fc1.contiguous()
            rs_fc1_c = rs_fc1.reshape(total_rows).contiguous()
            bm1, bn1, warps1, stages1 = select_grouped_w4a8_tile_config(local_n)
            if bm1 != 16:
                raise RuntimeError(f"Expected grouped schedule block_m=16, got {bm1}")
            fc1_buf = torch.empty(
                (4, total_rows, local_n), device=routed.device, dtype=act_dtype
            )
            _quantized_dot_grouped_tp4_col[
                (max_tiles, triton.cdiv(local_n, bn1), 4)
            ](
                q_fc1_c,
                rs_fc1_c,
                s0.fc1.qweight.contiguous(),
                s0.fc1.group_scale.contiguous(),
                s0.fc1.channel_scale.contiguous(),
                s1.fc1.qweight.contiguous(),
                s1.fc1.group_scale.contiguous(),
                s1.fc1.channel_scale.contiguous(),
                s2.fc1.qweight.contiguous(),
                s2.fc1.group_scale.contiguous(),
                s2.fc1.channel_scale.contiguous(),
                s3.fc1.qweight.contiguous(),
                s3.fc1.group_scale.contiguous(),
                s3.fc1.channel_scale.contiguous(),
                fc1_buf,
                offsets,
                tile_offsets,
                tile_segment,
                total_rows * local_n,
                num_segments,
                local_n,
                s0.fc1.qweight.shape[-1] * 2,
                bm1,
                bn1,
                num_warps=warps1,
                num_stages=stages1,
            )
            q2 = []
            rs2 = []
            for rank_idx, shard in enumerate(self.shards):
                act = F.gelu(fc1_buf[rank_idx])
                q_part, rs_part = shard.fc2._quantize(
                    act, shard.fc2.inv_smooth.index_select(0, row_experts)
                )
                del act
                q2.append(q_part.contiguous())
                rs2.append(rs_part.reshape(total_rows).contiguous())
            del fc1_buf
        else:
            q2 = []
            rs2 = []
            for shard in self.shards:
                act = F.gelu(
                    shard.fc1._triton_grouped_scheduled(
                        routed, *schedule, prequantized=None, output_dtype=act_dtype
                    )
                )
                q_part, rs_part = shard.fc2._quantize(
                    act, shard.fc2.inv_smooth.index_select(0, row_experts)
                )
                del act
                q2.append(q_part.contiguous())
                rs2.append(rs_part.reshape(total_rows).contiguous())
        out_n = s0.fc2.out_features
        k2 = s0.fc2.qweight.shape[-1] * 2
        bm2, bn2, warps2, stages2 = select_grouped_w4a8_tile_config(out_n)
        if bm2 != 16:
            raise RuntimeError(f"Expected grouped schedule block_m=16, got {bm2}")
        result = torch.empty((total_rows, out_n), device=routed.device, dtype=torch.float32)
        _quantized_dot_grouped_tp4_row[(max_tiles, triton.cdiv(out_n, bn2))](
            q2[0],
            rs2[0],
            s0.fc2.qweight.contiguous(),
            s0.fc2.group_scale.contiguous(),
            s0.fc2.channel_scale.contiguous(),
            q2[1],
            rs2[1],
            s1.fc2.qweight.contiguous(),
            s1.fc2.group_scale.contiguous(),
            s1.fc2.channel_scale.contiguous(),
            q2[2],
            rs2[2],
            s2.fc2.qweight.contiguous(),
            s2.fc2.group_scale.contiguous(),
            s2.fc2.channel_scale.contiguous(),
            q2[3],
            rs2[3],
            s3.fc2.qweight.contiguous(),
            s3.fc2.group_scale.contiguous(),
            s3.fc2.channel_scale.contiguous(),
            result,
            offsets,
            tile_offsets,
            tile_segment,
            num_segments,
            out_n,
            k2,
            bm2,
            bn2,
            num_warps=warps2,
            num_stages=stages2,
            enable_fp_fusion=False,
        )
        return result

    def forward_reference(self, x, topk_idx, topk_weights, *, use_triton=None):
        return self._forward_host(x, topk_idx, topk_weights, use_triton, share=False)

    def _quantize_shared_fc1(self, routed, row_experts):
        if len(self.shards) > 1 and _tensors_share_values(
            [shard.fc1.inv_smooth for shard in self.shards], self, "_shared_fc1_inv_smooth_cache"
        ):
            first = self.shards[0].fc1
            if torch.is_grad_enabled() and routed.requires_grad:
                routed = routed.detach()
            return first._quantize(routed, first.inv_smooth.index_select(0, row_experts))
        return None

    def _forward_host(self, x, topk_idx, topk_weights, use_triton, *, share, adapter=None):
        flat = x.reshape(-1, x.shape[-1])
        num_experts = int(self.shards[0].fc1.num_experts)
        rows, order, ids, offsets = _route_assignments(topk_idx, num_experts=num_experts if not topk_idx.is_cuda else None)
        routed = flat.index_select(0, rows)
        host_ids, bounds = ids.tolist(), offsets.tolist()
        if host_ids and (host_ids[0] < 0 or host_ids[-1] >= num_experts):
            raise IndexError("Expert ID out of range")
        prequantized = None
        if share and routed.shape[0]:
            prequantized = self._quantize_shared_fc1(
                routed, topk_idx.reshape(-1).index_select(0, order)
            )
        if adapter is not None and routed.shape[0]:
            projections = (
                (
                    partial(
                        shard.fc1._forward_grouped,
                        use_triton=use_triton, output_dtype=None, prequantized=prequantized,
                    ),
                    partial(
                        shard.fc2._forward_grouped,
                        use_triton=use_triton, output_dtype=torch.float32,
                    ),
                )
                for shard in self.shards
            )
            result = adapter(
                routed, projections, projection_args=(host_ids, bounds),
                host_segments=(host_ids, bounds),
            )
            return self._combine(x, flat, rows, order, result, topk_weights)
        result = sum(
            shard.fc2._forward_grouped(
                F.gelu(
                    shard.fc1._forward_grouped(
                        routed, host_ids, bounds, use_triton, None, prequantized
                    )
                ),
                host_ids,
                bounds,
                use_triton,
                torch.float32,
            )
            for shard in self.shards
        )
        return self._combine(x, flat, rows, order, result, topk_weights)

    @staticmethod
    def _combine(x, flat, rows, order, result, topk_weights):
        weighted = result * topk_weights.flatten()[order, None].float()
        return (
            torch.zeros_like(flat, dtype=torch.float32)
            .index_add(0, rows, weighted)
            .reshape_as(x)
            .to(x.dtype)
        )


class GroupInt8Linear(_FP32ScaleModule):
    _fp32_buffers = ("weight_scale",)

    def __init__(
        self, in_features, out_features, bias=False, group_size=64, *, device=None, use_triton=None
    ):
        super().__init__()
        if group_size < 1 or in_features < 1:
            raise ValueError("Expected positive input and group sizes")
        groups = (in_features + group_size - 1) // group_size
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_triton = use_triton
        self.register_buffer(
            "weight",
            torch.zeros(
                (out_features, groups * group_size),
                dtype=torch.int8,
                device=device,
            ),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones(
                (out_features, groups),
                dtype=torch.float32,
                device=device,
            ),
        )
        self.register_buffer(
            "bias",
            torch.zeros(
                out_features,
                dtype=torch.float32,
                device=device,
            )
            if bias
            else None,
        )

    @classmethod
    def from_float(cls, weight, bias=None, group_size=64, *, use_triton=None):
        out_features, in_features = weight.shape
        module = cls(
            in_features,
            out_features,
            bias is not None,
            group_size,
            device=weight.device,
            use_triton=use_triton,
        )
        with torch.no_grad():
            padded = F.pad(weight.float(), (0, module.weight.shape[-1] - in_features))
            integers, scales = dynamic_quantize_activation_int8(
                padded.unflatten(-1, (-1, group_size)),
            )
            module.weight.copy_(integers.flatten(-2))
            module.weight_scale.copy_(scales.squeeze(-1))
            if bias is not None:
                module.bias.copy_(bias)
        return module

    def forward(self, x, *, use_triton=None, output_dtype=None):
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        integers, row_scale = dynamic_quantize_activation_int8(x)
        padding = self.weight.shape[-1] - self.in_features
        if padding:
            integers = F.pad(integers, (0, padding))
        output = (
            _quant_matmul(
                integers,
                self.weight,
                self.weight_scale,
                self.group_size,
                packed=False,
                use_triton=self.use_triton if use_triton is None else use_triton,
            )
            * row_scale
        )
        if self.bias is not None:
            output = output + self.bias.float()
        return output.to(output_dtype or x.dtype)


class _NVFP4LinearReference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, global_scale, bias, meta, nvfp4_scale_rule, output_dtype):
        out_features, in_features = meta.shape
        ctx.save_for_backward(codes, scales, global_scale)
        ctx.meta = meta
        ctx.input_dtype = x.dtype
        rows = x.numel() // in_features
        if rows == 0:
            return x.new_empty((*x.shape[:-1], out_features), dtype=output_dtype)
        flat = x.reshape(rows, in_features)
        x_codes, x_scales, x_global, x_meta = quantize_microscaling(
            "nvfp4", flat, nvfp4_scale_rule=nvfp4_scale_rule
        )
        x_q = dequantize_microscaling(
            x_codes, x_scales, x_global, x_meta, dtype=torch.float32, device=x.device
        )
        w_q = dequantize_microscaling(
            codes, scales, global_scale, meta, dtype=torch.float32, device=x.device
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = x_q @ w_q.t()
            if bias is not None:
                out = out + bias.to(device=x.device, dtype=torch.float32)
        return out.reshape(*x.shape[:-1], out_features).to(output_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        codes, scales, global_scale = ctx.saved_tensors
        weight = dequantize_microscaling(
            codes, scales, global_scale, ctx.meta, dtype=torch.float32, device=grad_output.device
        )
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            dx = grad_output.float() @ weight
        return dx.to(ctx.input_dtype), None, None, None, None, None, None, None


class NVFP4Linear(_FP32ScaleModule):
    """Frozen NVFP4 linear projection backed by Mirai microscaling primitives."""

    _fp32_buffers = ("global_scale", "bias")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        nvfp4_scale_rule: str = "standard",
        device=None,
        use_native: bool | None = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or in_features % 16:
            raise ValueError("NVFP4Linear requires positive dimensions and in_features divisible by 16")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.nvfp4_scale_rule = normalize_nvfp4_scale_rule(nvfp4_scale_rule)
        self.use_native = use_native
        self.meta = MicroscalingMeta("nvfp4", 16, (self.out_features, self.in_features), 0)
        blocks = self.out_features * (self.in_features // 16)
        self.register_buffer("codes", torch.zeros((blocks, 8), dtype=torch.uint8, device=device))
        self.register_buffer("scales", torch.zeros((blocks,), dtype=torch.uint8, device=device))
        self.register_buffer("global_scale", torch.ones((), dtype=torch.float32, device=device))
        self.register_buffer(
            "bias",
            torch.zeros(self.out_features, dtype=torch.float32, device=device) if bias else None,
        )

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        nvfp4_scale_rule: str = "standard",
        use_native: bool | None = None,
    ) -> NVFP4Linear:
        if weight.ndim != 2:
            raise ValueError("NVFP4Linear.from_float expects a 2D weight matrix")
        out_features, in_features = weight.shape
        module = cls(
            in_features,
            out_features,
            bias is not None,
            nvfp4_scale_rule=nvfp4_scale_rule,
            device=weight.device,
            use_native=use_native,
        )
        with torch.no_grad():
            codes, scales, global_scale, _ = quantize_microscaling(
                "nvfp4", weight, nvfp4_scale_rule=module.nvfp4_scale_rule
            )
            module.codes.copy_(codes)
            module.scales.copy_(scales)
            module.global_scale.copy_(global_scale)
            if bias is not None and module.bias is not None:
                module.bias.copy_(bias.detach().float())
        return module

    def dequantize(self, *, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
        return dequantize_microscaling(
            self.codes,
            self.scales,
            self.global_scale,
            self.meta,
            dtype=dtype,
            device=self.codes.device if device is None else device,
        )

    def forward(self, x: torch.Tensor, *, use_native: bool | None = None, output_dtype=None) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError("Activation width must match in_features")
        target_dtype = output_dtype or x.dtype
        native_mode = self.use_native if use_native is None else use_native
        if native_mode is not False and x.is_cuda:
            from mirai.core.models.compressed_weights.quantization.native_fp4 import native_fp4_linear
            from mirai.core.moe.runtime.gemm import probe_backend

            if native_mode is True or probe_backend("scaled_mm_fp4", device=x.device).available:
                out = native_fp4_linear(
                    x,
                    self.codes,
                    self.scales,
                    self.global_scale,
                    self.meta,
                    nvfp4_scale_rule=self.nvfp4_scale_rule,
                )
                if self.bias is not None:
                    out = (out.float() + self.bias.to(device=x.device, dtype=torch.float32)).to(target_dtype)
                elif out.dtype != target_dtype:
                    out = out.to(target_dtype)
                return out
        elif native_mode is True:
            from mirai.core.models.compressed_weights.quantization.native_fp4 import native_fp4_linear

            return native_fp4_linear(
                x,
                self.codes,
                self.scales,
                self.global_scale,
                self.meta,
                nvfp4_scale_rule=self.nvfp4_scale_rule,
            )
        return _NVFP4LinearReference.apply(
            x,
            self.codes,
            self.scales,
            self.global_scale,
            self.bias,
            self.meta,
            self.nvfp4_scale_rule,
            target_dtype,
        )


class GroupedNVFP4MLP(_FP32ScaleModule):
    """Frozen routed MoE expert MLP using Mirai grouped NVFP4 primitives."""

    _fp32_buffers = ("fc1_global_scales", "fc2_global_scales")

    def __init__(
        self,
        hidden_size: int,
        expert_hidden_dim: int,
        num_experts: int,
        *,
        nvfp4_scale_rule: str = "standard",
        device=None,
        use_native: bool | None = None,
    ):
        super().__init__()
        if (
            hidden_size <= 0
            or expert_hidden_dim <= 0
            or num_experts <= 0
            or hidden_size % 16
            or expert_hidden_dim % 16
        ):
            raise ValueError(
                "GroupedNVFP4MLP requires positive dimensions with hidden_size and "
                "expert_hidden_dim divisible by 16"
            )
        self.hidden_size = int(hidden_size)
        self.expert_hidden_dim = int(expert_hidden_dim)
        self.num_experts = int(num_experts)
        self.nvfp4_scale_rule = normalize_nvfp4_scale_rule(nvfp4_scale_rule)
        self.use_native = use_native
        self.fc1_meta = MicroscalingMeta("nvfp4", 16, (self.expert_hidden_dim, self.hidden_size), 0)
        self.fc2_meta = MicroscalingMeta("nvfp4", 16, (self.hidden_size, self.expert_hidden_dim), 0)
        fc1_blocks = self.expert_hidden_dim * (self.hidden_size // 16)
        fc2_blocks = self.hidden_size * (self.expert_hidden_dim // 16)
        self.register_buffer(
            "fc1_codes", torch.zeros((self.num_experts, fc1_blocks, 8), dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "fc1_scales", torch.zeros((self.num_experts, fc1_blocks), dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "fc1_global_scales", torch.ones((self.num_experts,), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "fc2_codes", torch.zeros((self.num_experts, fc2_blocks, 8), dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "fc2_scales", torch.zeros((self.num_experts, fc2_blocks), dtype=torch.uint8, device=device)
        )
        self.register_buffer(
            "fc2_global_scales", torch.ones((self.num_experts,), dtype=torch.float32, device=device)
        )

    @classmethod
    def from_float(
        cls,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
        *,
        nvfp4_scale_rule: str = "standard",
        use_native: bool | None = None,
    ) -> GroupedNVFP4MLP:
        if fc1_weight.ndim != 3 or fc2_weight.ndim != 3:
            raise ValueError("GroupedNVFP4MLP.from_float expects 3D [E, out, in] expert tensors")
        num_experts, expert_hidden_dim, hidden_size = fc1_weight.shape
        if tuple(fc2_weight.shape) != (num_experts, hidden_size, expert_hidden_dim):
            raise ValueError("fc2_weight shape must be [num_experts, hidden_size, expert_hidden_dim]")
        module = cls(
            hidden_size,
            expert_hidden_dim,
            num_experts,
            nvfp4_scale_rule=nvfp4_scale_rule,
            device=fc1_weight.device,
            use_native=use_native,
        )
        with torch.no_grad():
            for expert in range(num_experts):
                c1, s1, g1, _ = quantize_microscaling(
                    "nvfp4", fc1_weight[expert], nvfp4_scale_rule=module.nvfp4_scale_rule
                )
                module.fc1_codes[expert].copy_(c1)
                module.fc1_scales[expert].copy_(s1)
                module.fc1_global_scales[expert].copy_(g1)
                c2, s2, g2, _ = quantize_microscaling(
                    "nvfp4", fc2_weight[expert], nvfp4_scale_rule=module.nvfp4_scale_rule
                )
                module.fc2_codes[expert].copy_(c2)
                module.fc2_scales[expert].copy_(s2)
                module.fc2_global_scales[expert].copy_(g2)
        return module

    def _project(self, x: torch.Tensor, payload, boundaries: torch.Tensor, *, use_native=None) -> torch.Tensor:
        from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
            grouped_nvfp4_flashinfer_sm120,
            grouped_nvfp4_reference,
            probe_sm120_native_fp4_support,
        )

        native_mode = self.use_native if use_native is None else use_native
        if native_mode is True:
            return grouped_nvfp4_flashinfer_sm120(x, payload, boundaries)
        if (
            native_mode is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and payload.meta.shape[1] % 128 == 0
            and not torch.cuda.is_current_stream_capturing()
            and probe_sm120_native_fp4_support(x.device).flashinfer_nvfp4_available
        ):
            return grouped_nvfp4_flashinfer_sm120(x, payload, boundaries)
        return grouped_nvfp4_reference(x, payload, boundaries)

    def forward(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        adapter=None,
        use_native: bool | None = None,
    ) -> torch.Tensor:
        if topk_idx.dtype not in _INTEGER_DTYPES:
            raise TypeError("topk_idx must have an integer dtype")
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] == 0 or topk_idx.numel() == 0:
            return x * 0 if (torch.is_grad_enabled() and x.requires_grad) else x.new_zeros(x.shape)
        if adapter is None:
            if not topk_idx.is_cuda:
                flat_ids = topk_idx.reshape(-1)
                if int(flat_ids.min()) < 0 or int(flat_ids.max()) >= self.num_experts:
                    raise IndexError("Expert ID out of range")
            elif not torch.cuda.is_current_stream_capturing():
                flat_ids = topk_idx.reshape(-1).to(torch.int64)
                torch._assert_async(
                    (flat_ids >= 0).all() & (flat_ids < self.num_experts).all(),
                    "Expert ID out of range",
                )
            rows, order, _counts, boundaries_i32 = _route_assignments_offsets(
                topk_idx.to(device=x.device), self.num_experts
            )
            boundaries = boundaries_i32.to(torch.int64)
            routed = flat.index_select(0, rows)
            host_ids = bounds = None
        else:
            rows, order, ids, offsets = _route_assignments(
                topk_idx, num_experts=self.num_experts if not topk_idx.is_cuda else None
            )
            host_ids, bounds = ids.tolist(), offsets.tolist()
            if host_ids and (host_ids[0] < 0 or host_ids[-1] >= self.num_experts):
                raise IndexError("Expert ID out of range")
            routed = flat.index_select(0, rows)
            counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.int32)
            counts.index_add_(
                0,
                topk_idx.reshape(-1).to(device=x.device, dtype=torch.int64),
                torch.ones(topk_idx.numel(), device=x.device, dtype=torch.int32),
            )
            boundaries = counts.cumsum(0, dtype=torch.int32).to(torch.int64)
        from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload

        fc1_payload = GroupedFP4Payload(
            self.fc1_codes,
            self.fc1_scales,
            self.fc1_global_scales,
            self.fc1_meta,
            nvfp4_scale_rule=self.nvfp4_scale_rule,
        )
        fc2_payload = GroupedFP4Payload(
            self.fc2_codes,
            self.fc2_scales,
            self.fc2_global_scales,
            self.fc2_meta,
            nvfp4_scale_rule=self.nvfp4_scale_rule,
        )
        fc1_fn = partial(self._project, payload=fc1_payload, boundaries=boundaries, use_native=use_native)
        fc2_fn = partial(self._project, payload=fc2_payload, boundaries=boundaries, use_native=use_native)
        if adapter is None:
            result = fc2_fn(F.gelu(fc1_fn(routed)))
        else:
            result = adapter(routed, ((fc1_fn, fc2_fn),), host_segments=(host_ids, bounds))
        return TP4EmulatedGroupedW4A8MLP._combine(x, flat, rows, order, result.float(), topk_weights)
