"""SM120 grouped MXFP8-by-NVFP4 Q16 MMA implementation.

The public wrapper and numerical contract live in ``sm120_grouped_fp4``. This
module is imported only when the explicit native backend is executed.
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _nvfp4_mixed_q16(
    XWords,
    BWords,
    ActivationScales,
    WeightScales,
    Work,
    Output,
    N: gl.constexpr,
    K: gl.constexpr,
):
    """One warp computes one M16xN8 tile using the verified PTX lane ABI."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    lane = gl.arange(0, 32, layout=layout)
    lane_group = lane >> 2
    tid = lane & 3

    task = gl.program_id(0).to(gl.int64)
    column_tile = gl.program_id(1).to(gl.int64)
    work_offset = task * 3
    expert = gl.load(Work + work_offset).to(gl.int64)
    row_start = gl.load(Work + work_offset + 1).to(gl.int64)
    row_end = gl.load(Work + work_offset + 2).to(gl.int64)

    row0 = row_start + lane_group.to(gl.int64)
    row1 = row0 + 8
    valid_row0 = row0 < row_end
    valid_row1 = row1 < row_end
    output_column0 = column_tile * 8 + tid.to(gl.int64) * 2
    output_column1 = output_column0 + 1
    valid_column0 = output_column0 < N
    valid_column1 = output_column1 < N

    # A: each lane owns four b32 registers at the verifier's (row, K) pairs.
    acc0 = gl.full((32,), 0.0, gl.float32, layout=layout)
    acc1 = gl.full((32,), 0.0, gl.float32, layout=layout)
    acc2 = gl.full((32,), 0.0, gl.float32, layout=layout)
    acc3 = gl.full((32,), 0.0, gl.float32, layout=layout)

    # NVIDIA PTX ISA 8.7 defines the mixed m16n8k32 instruction and its
    # alternate-format register ABI: https://docs.nvidia.com/cuda/parallel-thread-execution/
    # The supplied lane-map proof maps A[i] to four E4M3 bytes, B[i] to four
    # 00xxxx00 E2M1 bytes, and C/D[i] to the four FP32 values stored below.
    for q32 in range(K // 32):
        a_word = q32 * 8 + tid.to(gl.int64)
        a0 = gl.load(XWords + row0 * (K // 4) + a_word, valid_row0, 0).to(gl.uint32)
        a1 = gl.load(XWords + row1 * (K // 4) + a_word, valid_row1, 0).to(gl.uint32)
        a2 = gl.load(XWords + row0 * (K // 4) + a_word + 4, valid_row0, 0).to(gl.uint32)
        a3 = gl.load(XWords + row1 * (K // 4) + a_word + 4, valid_row1, 0).to(gl.uint32)

        # B's lane column is lane_group; each uint16 contains four packed FP4
        # nibbles. Center each nibble in the PTX-required byte container.
        weight_column = column_tile * 8 + lane_group.to(gl.int64)
        b_word = expert * (N * (K // 4)) + weight_column * (K // 4) + q32 * 8 + tid.to(gl.int64)
        valid_weight_column = weight_column < N
        raw_b0 = gl.load(BWords + b_word, valid_weight_column, 0).to(gl.uint32)
        raw_b1 = gl.load(BWords + b_word + 4, valid_weight_column, 0).to(gl.uint32)
        b0 = ((raw_b0 & 0xF) << 2) | (((raw_b0 >> 4) & 0xF) << 10)
        b0 = b0 | (((raw_b0 >> 8) & 0xF) << 18) | (((raw_b0 >> 12) & 0xF) << 26)
        b1 = ((raw_b1 & 0xF) << 2) | (((raw_b1 >> 4) & 0xF) << 10)
        b1 = b1 | (((raw_b1 >> 8) & 0xF) << 18) | (((raw_b1 >> 12) & 0xF) << 26)

        # The C fragment has two rows and two adjacent output channels per
        # lane, matching the independently verified accumulator map.
        c0 = gl.full((32,), 0.0, gl.float32, layout=layout)
        c1 = gl.full((32,), 0.0, gl.float32, layout=layout)
        c2 = gl.full((32,), 0.0, gl.float32, layout=layout)
        c3 = gl.full((32,), 0.0, gl.float32, layout=layout)

        # Q16 half 0 uses A registers 0 and 1; half 1 uses registers 2 and 3.
        # B stays byte-identical across the two native products.
        (d0, d1, d2, d3) = gl.inline_asm_elementwise(
            asm="""
            mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32
                {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};
            """,
            constraints="=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            args=[a0, a1, gl.full((32,), 0, gl.uint32, layout=layout),
                  gl.full((32,), 0, gl.uint32, layout=layout), b0, b1, c0, c1, c2, c3],
            dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
            is_pure=True,
            pack=1,
        )
        xscale0 = gl.load(ActivationScales + row0 * (K // 32) + q32, valid_row0, 0)
        xscale1 = gl.load(ActivationScales + row1 * (K // 32) + q32, valid_row1, 0)
        wscale0 = gl.load(
            WeightScales + expert * (N * (K // 16)) + output_column0 * (K // 16) + q32 * 2,
            valid_column0, 0,
        )
        wscale1 = gl.load(
            WeightScales + expert * (N * (K // 16)) + output_column1 * (K // 16) + q32 * 2,
            valid_column1, 0,
        )
        acc0 = acc0 + d0 * (xscale0 * wscale0)
        acc1 = acc1 + d1 * (xscale0 * wscale1)
        acc2 = acc2 + d2 * (xscale1 * wscale0)
        acc3 = acc3 + d3 * (xscale1 * wscale1)

        (d0, d1, d2, d3) = gl.inline_asm_elementwise(
            asm="""
            mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32
                {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};
            """,
            constraints="=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            args=[gl.full((32,), 0, gl.uint32, layout=layout),
                  gl.full((32,), 0, gl.uint32, layout=layout), a2, a3, b0, b1, c0, c1, c2, c3],
            dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
            is_pure=True,
            pack=1,
        )
        wscale0 = gl.load(
            WeightScales + expert * (N * (K // 16)) + output_column0 * (K // 16) + q32 * 2 + 1,
            valid_column0, 0,
        )
        wscale1 = gl.load(
            WeightScales + expert * (N * (K // 16)) + output_column1 * (K // 16) + q32 * 2 + 1,
            valid_column1, 0,
        )
        acc0 = acc0 + d0 * (xscale0 * wscale0)
        acc1 = acc1 + d1 * (xscale0 * wscale1)
        acc2 = acc2 + d2 * (xscale1 * wscale0)
        acc3 = acc3 + d3 * (xscale1 * wscale1)

    gl.store(Output + row0 * N + output_column0, acc0, valid_row0 & valid_column0)
    gl.store(Output + row0 * N + output_column1, acc1, valid_row0 & valid_column1)
    gl.store(Output + row1 * N + output_column0, acc2, valid_row1 & valid_column0)
    gl.store(Output + row1 * N + output_column1, acc3, valid_row1 & valid_column1)


def run_nvfp4_mixed_q16(
    inputs: torch.Tensor,
    activation_codes: torch.Tensor,
    activation_scales: torch.Tensor,
    weight_codes: torch.Tensor,
    weight_scales: torch.Tensor,
    work: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Launch one verified warp per nonempty expert/output tile."""
    rows, k = map(int, inputs.shape)
    groups, n = int(weight_codes.shape[0]), int(output.shape[1])
    if work.ndim != 2 or work.dtype != torch.int64 or work.shape[1] != 3 or not work.is_contiguous():
        raise ValueError("SM120 mixed Q16 work list must be contiguous int64 [tiles,3].")
    if activation_codes.dtype != torch.uint8 or activation_codes.shape != (rows, k):
        raise ValueError("SM120 mixed Q16 activation codes must be contiguous uint8 [rows,K].")
    if weight_codes.dtype != torch.uint8 or weight_codes.shape != (groups, n, k // 2):
        raise ValueError("SM120 mixed Q16 weights must be contiguous uint8 [experts,N,K/2].")
    if activation_scales.dtype != torch.float32 or activation_scales.shape != (rows, k // 32):
        raise ValueError("SM120 mixed Q16 activation scales must be FP32 [rows,K/32].")
    if weight_scales.dtype != torch.float32 or weight_scales.shape != (groups, n, k // 16):
        raise ValueError("SM120 mixed Q16 weight scales must be FP32 [experts,N,K/16].")
    tensors = (activation_codes, activation_scales, weight_codes, weight_scales, work, output)
    if any(t.device != inputs.device for t in tensors):
        raise ValueError("SM120 mixed Q16 tensors must share the activation device.")
    if any(not t.is_contiguous() for t in (activation_codes, activation_scales, weight_codes, weight_scales, output)):
        raise ValueError("SM120 mixed Q16 tensors must be contiguous.")
    if not rows:
        return
    if k <= 0 or k % 32 or n <= 0 or groups <= 0:
        raise ValueError("SM120 mixed Q16 requires positive N, positive groups, and K divisible by 32.")
    if work.shape[0] <= 0:
        raise ValueError("SM120 mixed Q16 has rows but no nonempty expert tiles.")
    column_tiles = triton.cdiv(n, 8)
    if work.shape[0] > 2**31 - 1 or column_tiles > 65535:
        raise ValueError("SM120 mixed Q16 launch grid exceeds CUDA grid limits.")

    x_words = activation_codes.view(torch.uint32)
    b_words = weight_codes.view(torch.uint16)
    _nvfp4_mixed_q16[(int(work.shape[0]), column_tiles)](
        x_words,
        b_words,
        activation_scales,
        weight_scales,
        work,
        output,
        N=n,
        K=k,
        num_warps=1,
        enable_fp_fusion=False,
    )


__all__ = ["run_nvfp4_mixed_q16"]
