"""Fused Triton W4A16 multiplication for double-quantized NF4 weights."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .quant import _Nf4Meta, _nf4_dequantize


@triton.jit
def _nf4_w4a16(
    X, Packed, Absmax, NestedAbsmax, Offset, Code, NestedCode, Out,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK: tl.constexpr, NESTED_BLOCK: tl.constexpr,
    NESTED_DTYPE: tl.constexpr, WEIGHT_DTYPE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k_lane = tl.arange(0, BK)
    offset = tl.load(Offset).to(tl.float32)
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + k_lane
        x = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
        position = n[None, :] * K + k[:, None]
        valid = (n[None, :] < N) & (k[:, None] < K)
        byte = tl.load(Packed + position // 2, valid, 0).to(tl.int32)
        # bitsandbytes stores the even index in the high nibble.
        # https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/csrc/kernels.cu
        nibble = tl.where(position % 2 == 0, byte >> 4, byte & 15)
        block = position // BLOCK
        scale_code = tl.load(Absmax + block, valid, 0).to(tl.int32)
        nested = tl.load(NestedAbsmax + block // NESTED_BLOCK, valid, 0).to(tl.float32)
        scale = (tl.load(NestedCode + scale_code).to(tl.float32) * nested).to(NESTED_DTYPE)
        scale = (scale.to(tl.float32) + offset).to(NESTED_DTYPE).to(tl.float32)
        weight = (tl.load(Code + nibble).to(tl.float32) * scale).to(WEIGHT_DTYPE).to(x.dtype)
        acc = tl.dot(x, tl.where(valid, weight, 0).to(x.dtype), acc)
    tl.store(Out + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _grouped_nf4(
    X, Packed, Absmax, Nested, Offsets, Code, NestedCode, Ends, Out,
    M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    HEIGHT: tl.constexpr, WIDTH: tl.constexpr, LANES: tl.constexpr,
    BLOCK: tl.constexpr, NESTED_BLOCK: tl.constexpr,
    NESTED_DTYPE: tl.constexpr, WEIGHT_DTYPE: tl.constexpr, TRANSPOSED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    group = tl.program_id(0)
    begin = tl.load(Ends + group - 1, group > 0, 0)
    end = tl.load(Ends + group)
    first = begin.to(tl.int64) + tl.program_id(1) * BM
    if first >= end:
        return
    m = first + tl.arange(0, BM)
    n = tl.program_id(2) * BN + tl.arange(0, BN)
    live = (m >= 0) & (m < end) & (m < M)
    elements: tl.constexpr = HEIGHT * WIDTH
    blocks: tl.constexpr = (elements + BLOCK - 1) // BLOCK
    nested_blocks: tl.constexpr = (blocks + NESTED_BLOCK - 1) // NESTED_BLOCK
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + tl.arange(0, BK)
        if TRANSPOSED:
            row = n
            col = k
        else:
            row = k
            col = n
        # A paired gate/up has two independent code streams and scale grids.
        # Keep the physical matrix row contiguous even when computing dX.
        valid = (row[:, None] < HEIGHT) & (col[None, :] < WIDTH * LANES)
        matrix = group.to(tl.int64) * LANES + col[None, :] // WIDTH
        pos = row[:, None].to(tl.int64) * WIDTH + col[None, :] % WIDTH
        byte = tl.load(Packed + matrix * tl.cdiv(elements, 2) + pos // 2, valid, 0).to(tl.int32)
        # bitsandbytes uses high nibbles first, as in _nf4_w4a16 above.
        nibble = tl.where(pos % 2 == 0, byte >> 4, byte & 15)
        block = pos // BLOCK
        scale_id = tl.load(Absmax + matrix * blocks + block, valid, 0).to(tl.int32)
        nested = tl.load(Nested + matrix * nested_blocks + block // NESTED_BLOCK, valid, 0).to(tl.float32)
        bias = tl.load(Offsets + matrix, col[None, :] < WIDTH * LANES, 0).to(tl.float32)
        scale = (tl.load(NestedCode + scale_id).to(tl.float32) * nested).to(NESTED_DTYPE)
        weight = tl.load(Code + nibble).to(tl.float32) * (scale.to(tl.float32) + bias)
        values = tl.where(valid, weight, 0).to(WEIGHT_DTYPE).to(X.dtype.element_ty)
        x = tl.load(X + m[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0)
        if TRANSPOSED:
            acc = tl.dot(x, tl.trans(values), acc)
        else:
            acc = tl.dot(x, values, acc)
    tl.store(Out + m[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


def grouped_nf4_projection(x, fields, ends, *, shape, lanes, meta, max_group_rows, transposed, out=None):
    """Run sorted NF4 groups from leased, double-quantized single or paired matrices."""
    from .grouped_fp4_triton import _validate_group_ends
    from .output_buffer import validate_output_buffer

    h, w = shape
    k, n = (w * lanes, h) if transposed else (h, w * lanes)
    formats = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
    if (
        not x.is_cuda or x.ndim != 2 or x.shape[1] != k or x.dtype not in (torch.float16, torch.bfloat16)
        or ends.ndim != 1 or ends.dtype not in (torch.int32, torch.int64) or ends.device != x.device
        or min(h, w, meta.blocksize, meta.nested_blocksize) <= 0 or lanes not in (1, 2)
        or meta.nested_dtype not in formats or meta.weight_dtype not in formats
        or (x.shape[0] and max_group_rows <= 0)
    ):
        raise ValueError("Invalid grouped NF4 projection layout.")
    count = ends.numel() * lanes
    blocks = triton.cdiv(h * w, meta.blocksize)
    sizes = (count * triton.cdiv(h * w, 2), count * blocks,
             count * triton.cdiv(blocks, meta.nested_blocksize), count, 16, 256)
    for i, (field, size) in enumerate(zip(fields, sizes, strict=True)):
        if (field.numel() != size or field.device != x.device or not field.is_contiguous()
                or (field.dtype != torch.uint8 if i < 2 else field.dtype not in formats)):
            raise ValueError("Invalid grouped NF4 packed field.")
    _validate_group_ends(ends, x.shape[0], max_group_rows)
    if out is None:
        out = x.new_empty((x.shape[0], n))
    else:
        validate_output_buffer(out, shape=(x.shape[0], n), dtype=x.dtype, device=x.device, inputs=(x, *fields, ends))
    if x.shape[0]:
        _grouped_nf4[(ends.numel(), triton.cdiv(max_group_rows, 16), triton.cdiv(n, 32))](
            x.contiguous(), *fields, ends.contiguous(), out, x.shape[0], k, n, h, w, lanes,
            meta.blocksize, meta.nested_blocksize, formats[meta.nested_dtype], formats[meta.weight_dtype],
            transposed, 16, 32, 32, enable_fp_fusion=False,
        )
    return out


def _launch(x, packed, absmax, nested_absmax, offset, code, nested_code, meta, shape):
    formats = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
    n, k = shape
    x = x.contiguous().reshape(-1, k)
    m = x.shape[0]
    out = x.new_empty((m, n))
    if not m:
        return out
    device = x.device
    fields = tuple(tensor.to(device).contiguous() for tensor in (
        packed, absmax, nested_absmax, offset, code, nested_code,
    ))
    _nf4_w4a16[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
        x, *fields, out, m, n, k, meta.blocksize, meta.nested_blocksize,
        formats[meta.nested_dtype], formats[meta.weight_dtype], 16, 32, 32,
    )
    return out


class _FusedNF4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, absmax, nested_absmax, offset, code, nested_code, meta, shape):
        ctx.save_for_backward(packed, absmax, nested_absmax, offset, code, nested_code)
        ctx.meta = meta
        ctx.shape = shape
        ctx.dtype = x.dtype
        return _launch(
            x, packed, absmax, nested_absmax, offset, code, nested_code, meta, shape,
        ).reshape(*x.shape[:-1], shape[0])

    @staticmethod
    def backward(ctx, grad):
        packed, absmax, nested_absmax, offset, code, nested_code = ctx.saved_tensors
        weight = _nf4_dequantize(
            dict(packed=packed, absmax=absmax, nested_absmax=nested_absmax, offset=offset),
            dict(code=code, nested_code=nested_code),
            ctx.meta, shape=ctx.shape, dtype=ctx.dtype, device=grad.device,
        )
        with torch.autocast(device_type=grad.device.type, enabled=False):
            dx = grad.to(ctx.dtype) @ weight
        return dx, None, None, None, None, None, None, None, None


def fused_nf4_linear(
    x: torch.Tensor, *, packed: torch.Tensor, absmax: torch.Tensor,
    nested_absmax: torch.Tensor, offset: torch.Tensor, code: torch.Tensor,
    nested_code: torch.Tensor, meta: _Nf4Meta, shape: tuple[int, int],
) -> torch.Tensor:
    from mirai.core.moe.runtime.gemm import probe_backend

    status = probe_backend("triton_nf4_w4a16", device=x.device)
    if not status.available:
        raise RuntimeError(status.reason)
    n, k = shape
    if n <= 0 or k <= 0 or x.shape[-1] != k or x.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("Fused NF4 W4A16 requires positive matrix dimensions and matching FP16/BF16 inputs.")
    if meta.blocksize <= 0 or meta.nested_blocksize <= 0:
        raise ValueError("Fused NF4 W4A16 requires positive scale block sizes.")
    supported_dtypes = {torch.float16, torch.bfloat16, torch.float32}
    if meta.nested_dtype not in supported_dtypes or meta.weight_dtype not in supported_dtypes:
        raise ValueError("Unsupported NF4 scale or weight dtype.")
    blocks = triton.cdiv(n * k, meta.blocksize)
    if (
        packed.dtype != torch.uint8 or packed.numel() != triton.cdiv(n * k, 2)
        or absmax.dtype != torch.uint8 or absmax.numel() != blocks
        or nested_absmax.numel() != triton.cdiv(blocks, meta.nested_blocksize)
        or offset.numel() != 1 or code.numel() != 16 or nested_code.numel() != 256
    ):
        raise ValueError("Invalid double-quantized NF4 payload for fused W4A16.")
    return _FusedNF4Linear.apply(
        x, packed, absmax, nested_absmax, offset, code, nested_code, meta, shape,
    )
