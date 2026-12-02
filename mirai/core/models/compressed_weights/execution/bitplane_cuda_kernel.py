"""Triton prefix GEMM for device-resident bitplane weights."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def prefix_gemm(
    X, P0, P1, P2, P3, P4, P5, P6, P7, BOOK, OUT,
    M, N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr, DEPTH: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    program = tl.program_id(0)
    tiles_n = tl.cdiv(N, BLOCK_N)
    row = (program // tiles_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = (program % tiles_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start in range(0, K, BLOCK_K):
        k = start + inner
        x = tl.load(X + row[:, None] * K + k[None, :],
                    mask=(row[:, None] < M) & (k[None, :] < K), other=0.0)
        position = col[None, :] * K + k[:, None]
        mask = (col[None, :] < N) & (k[:, None] < K)
        byte = position // 8
        shift = position % 8
        index = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.int32)
        for plane in tl.static_range(0, DEPTH):
            if plane == 0:
                packed = tl.load(P0 + byte, mask=mask, other=0)
            elif plane == 1:
                packed = tl.load(P1 + byte, mask=mask, other=0)
            elif plane == 2:
                packed = tl.load(P2 + byte, mask=mask, other=0)
            elif plane == 3:
                packed = tl.load(P3 + byte, mask=mask, other=0)
            elif plane == 4:
                packed = tl.load(P4 + byte, mask=mask, other=0)
            elif plane == 5:
                packed = tl.load(P5 + byte, mask=mask, other=0)
            elif plane == 6:
                packed = tl.load(P6 + byte, mask=mask, other=0)
            else:
                packed = tl.load(P7 + byte, mask=mask, other=0)
            index = (index << 1) | ((packed.to(tl.int32) >> shift) & 1)
        book_offset = (position // GROUP) * (1 << DEPTH) + index
        weight = tl.load(BOOK + book_offset, mask=mask, other=0.0).to(X.dtype.element_ty)
        accumulator = tl.dot(x, weight, accumulator, input_precision="ieee")
    tl.store(OUT + row[:, None] * N + col[None, :], accumulator,
             mask=(row[:, None] < M) & (col[None, :] < N))
