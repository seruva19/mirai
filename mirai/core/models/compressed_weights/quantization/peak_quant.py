"""Blockwise packed affine weights with an unquantized peak per 256 values."""

from __future__ import annotations

from functools import cache
from math import prod

import torch

PEAK_BITS = {"int2_peak": 2, "int3_peak": 3}


def pack_peak(weight, bits):
    if bits not in (2, 3) or not weight.numel() or not torch.isfinite(weight).all():
        raise ValueError("Peak quantization requires finite nonempty weights and 2 or 3 bits.")
    flat = weight.detach().float().reshape(-1)
    blocks = torch.nn.functional.pad(flat, (0, -flat.numel() % 256)).reshape(-1, 256)
    positions = blocks.abs().argmax(1, keepdim=True)
    peaks = blocks.gather(1, positions)
    low = blocks.scatter(1, positions, torch.inf).amin(1, keepdim=True)
    high = blocks.scatter(1, positions, -torch.inf).amax(1, keepdim=True)
    scale = ((high - low) / ((1 << bits) - 1)).clamp_min(torch.finfo(torch.float32).tiny)
    if not torch.isfinite(scale).all():
        raise ValueError("Peak block exceeds FP32 range.")
    codes = ((blocks - low) / scale).round().clamp_(0, (1 << bits) - 1).int()
    shifts = torch.arange(8, device=weight.device, dtype=torch.int32) * bits
    words = (codes.reshape(-1, 32, 8) << shifts).sum(-1, dtype=torch.int32)
    byte_shifts = torch.arange(bits, device=weight.device, dtype=torch.int32) * 8
    packed = (words.unsqueeze(-1) >> byte_shifts).byte().reshape(-1, 32 * bits)
    return packed, torch.cat((scale, low, peaks), dim=1), positions.squeeze(1).byte()


def _validate_layout(codes, params, positions, shape, bits):
    if codes.ndim != 3 or len(shape) != 2 or min(shape) < 1:
        raise ValueError("Invalid peak quantization payload.")
    groups, blocks = codes.shape[0], (prod(shape) + 255) // 256
    if (bits not in (2, 3) or codes.shape != (groups, blocks, 32 * bits)
            or params.shape != (groups, blocks, 3) or positions.shape != (groups, blocks)
            or codes.dtype != torch.uint8 or params.dtype != torch.float32 or positions.dtype != torch.uint8
            or not groups):
        raise ValueError("Invalid peak quantization payload.")


def validate_peak(codes, params, positions, shape, bits):
    _validate_layout(codes, params, positions, shape, bits)
    if (not torch.isfinite(params).all() or not (params[..., 0] > 0).all()
            or (prod(shape) % 256 and (positions[:, -1] >= prod(shape) % 256).any())):
        raise ValueError("Invalid peak quantization payload.")


@cache
def _decoder():
    import triton
    import triton.language as tl

    @triton.jit
    def unpack(codes, metadata, positions, output, elements, blocks, BITS: tl.constexpr):
        block = tl.program_id(0).to(tl.int64)
        group = block // blocks
        lane = tl.arange(0, 256)
        bit = lane * BITS
        source = codes + block * (32 * BITS) + bit // 8
        lo = tl.load(source).to(tl.int32)
        hi = tl.load(source + 1, mask=bit % 8 + BITS > 8, other=0).to(tl.int32)
        code = ((lo | (hi << 8)) >> (bit % 8)) & ((1 << BITS) - 1)
        value = code * tl.load(metadata + 3 * block) + tl.load(metadata + 3 * block + 1)
        value = tl.where(lane == tl.load(positions + block), tl.load(metadata + 3 * block + 2), value)
        index = block % blocks * 256 + lane
        tl.store(output + group * elements + index, value, mask=index < elements)

    return unpack


def unpack_peak(codes, params, positions, shape, bits, *, dtype, device, out=None):
    _validate_layout(codes, params, positions, shape, bits)
    codes, params, positions = (t.to(device).contiguous() for t in (codes, params, positions))
    groups, blocks = positions.shape
    elements = prod(shape)
    if out is None:
        out = torch.empty((groups, *shape), device=device, dtype=dtype)
    elif (out.shape != (groups, *shape) or out.device != codes.device or out.dtype != dtype
          or not out.is_contiguous()):
        raise ValueError("Invalid peak decode output buffer.")
    if codes.is_cuda:
        try:
            kernel = _decoder()
        except ImportError:
            pass
        else:
            with torch.cuda.device(device):
                kernel[(groups * blocks,)](codes, params, positions, out, elements, blocks, bits,
                                           enable_fp_fusion=False)
            return out
    shifts = torch.arange(bits, device=device, dtype=torch.int32) * 8
    words = (codes.reshape(groups, blocks, 32, bits).int() << shifts).sum(-1, dtype=torch.int32)
    offsets = torch.arange(8, device=device, dtype=torch.int32) * bits
    indices = ((words.unsqueeze(-1) >> offsets) & ((1 << bits) - 1)).reshape(groups, blocks, 256)
    values = indices.float() * params[..., :1] + params[..., 1:2]
    values.scatter_(2, positions.long().unsqueeze(2), params[..., 2:3])
    return out.copy_(values.flatten(1)[:, :elements].reshape(groups, *shape))
