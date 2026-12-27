"""Pack row-major dY and transposed dense weights for SM120 scaled matmul."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    X,
    Scale,
    Out,
    Local,
    R: tl.constexpr,
    C: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    P: tl.constexpr,
    FP4: tl.constexpr,
):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    x = tl.load(
        X + row[:, None] * SR + col[None, :] * SC, (row[:, None] < R) & (col[None, :] < C), 0.0
    ).to(tl.float32)
    x = x / tl.load(Scale)
    if FP4:
        groups = tl.reshape(x, (32, 8, 16))
        scale = tl.minimum(tl.max(tl.abs(groups), axis=2) / 6.0, 448.0).to(tl.float8e4nv)
        # cuBLAS 32x4x4 scale layout, as in torchao mx_formats.to_blocked.
        group = tl.program_id(1) * 8 + tl.arange(0, 8)
        offset = (row[:, None] // 128 * (P // 64) + group[None, :] // 4) * 512
        offset += row[:, None] % 32 * 16 + row[:, None] // 32 % 4 * 4 + group[None, :] % 4
        tl.store(Local + offset, scale)
        scaled = groups / tl.maximum(scale.to(tl.float32), 1.0e-12)[:, :, None]
        # Round to nearest even at the E2M1 midpoints.
        a = tl.abs(scaled)
        mag = (
            (a > 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        code = mag + tl.where(scaled < 0.0, 8, 0)
        low, high = tl.split(tl.reshape(code, (32, 64, 2)))
        tl.store(
            Out + row[:, None] * (P // 2) + tl.program_id(1) * 64 + tl.arange(0, 64)[None, :],
            low | (high << 4),
        )
    else:
        tl.store(Out + row[:, None] * P + col[None, :], tl.maximum(-448.0, tl.minimum(448.0, x)))


def pack_scaled_operand(matrix, *, fp4):
    rows, cols = matrix.shape
    padded_rows = triton.cdiv(rows, 32) * 32
    padded_cols = triton.cdiv(cols, 128) * 128
    # Reducing the two extrema avoids a full-size FP32 absolute-value tensor.
    lo, hi = torch.aminmax(matrix)
    scale = (torch.maximum(-lo, hi).float() / (2688.0 if fp4 else 448.0)).clamp_min_(1.0e-30)
    encoded = torch.empty(
        (padded_rows, padded_cols // 2 if fp4 else padded_cols),
        dtype=torch.uint8 if fp4 else torch.float8_e4m3fn,
        device=matrix.device,
    )
    local = None
    if fp4:
        local = torch.zeros(
            triton.cdiv(rows, 128) * 128 * (padded_cols // 16),
            dtype=torch.float8_e4m3fn,
            device=matrix.device,
        )
    with torch.cuda.device(matrix.device):
        _pack[(padded_rows // 32, padded_cols // 128)](
            matrix, scale, encoded, local, rows, cols, *matrix.stride(), padded_cols, fp4
        )
    if fp4:
        return encoded.view(torch.float4_e2m1fn_x2), local, scale
    return encoded, scale
