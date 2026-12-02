"""Inference-only CUDA prefix GEMM with device-resident packed fields."""

from __future__ import annotations

import functools
import importlib.util
import math

import torch

from mirai.core.models.compressed_weights.execution.bitplane_sha256_triton import (
    MAX_SHA256_BYTES,
    sha256_device as sha256_device,
)
from mirai.core.models.compressed_weights.packed.bitplane_streaming import PrefixGeometry, PrefixSlice


_MAX_INDEX = 2**31 - 1
_VALIDATION_CHUNK = 65536


def supports(*, device: torch.device, geometry: PrefixGeometry, depth: int) -> bool:
    """Report the device and prefix layouts supported by the bundled provider."""
    if (not isinstance(device, torch.device) or device.type != "cuda"
            or not isinstance(geometry, PrefixGeometry) or type(depth) is not int or not 1 <= depth <= 8):
        return False
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        return False
    try:
        return torch.cuda.get_device_capability(device)[0] >= 8
    except (AssertionError, OSError, RuntimeError, ValueError):
        return False


def supports_device_payload(*, device: torch.device, geometry: PrefixGeometry, depth: int) -> bool:
    return (
        supports(device=device, geometry=geometry, depth=depth)
        and geometry.plane_bytes <= MAX_SHA256_BYTES
        and geometry.groups * (1 << depth) * 4 <= MAX_SHA256_BYTES
    )


def _validate_payload_layout(payload: PrefixSlice, device: torch.device) -> None:
    if not isinstance(payload, PrefixSlice) or not isinstance(payload.geometry, PrefixGeometry):
        raise ValueError("Bitplane CUDA execution requires a prefix slice and geometry.")
    geometry, depth = payload.geometry, payload.depth
    if (type(depth) is not int or not 1 <= depth <= 8
            or not isinstance(payload.planes, tuple) or len(payload.planes) != depth):
        raise ValueError("A prefix must contain precisely its requested planes.")
    for plane in payload.planes:
        if (not isinstance(plane, torch.Tensor) or plane.device != device or plane.dtype != torch.uint8
                or tuple(plane.shape) != (geometry.plane_bytes,) or not plane.is_contiguous()):
            raise ValueError("Bitplane CUDA planes must be contiguous device byte tensors.")
    book = payload.codebook
    if (not isinstance(book, torch.Tensor) or book.device != device or book.dtype != torch.float32
            or tuple(book.shape) != (geometry.groups, 1 << depth) or not book.is_contiguous()):
        raise ValueError("Bitplane CUDA codebook must be a contiguous device float32 tensor.")


def _validate_payload_values(payload: PrefixSlice) -> None:
    # Validation transfers only a scalar result; chunks bound temporary device memory.
    book = payload.codebook.reshape(-1)
    valid = torch.ones((), dtype=torch.bool, device=book.device)
    for start in range(0, book.numel(), _VALIDATION_CHUNK):
        valid = valid & torch.isfinite(book[start:start + _VALIDATION_CHUNK]).all()
    tail = payload.geometry.elements % 8
    if tail:
        for plane in payload.planes:
            valid = valid & ((plane[-1] & ((0xFF << tail) & 0xFF)) == 0)
    if not bool(valid):
        raise ValueError("Bitplane CUDA payload has nonfinite codebook values or nonzero padding bits.")


@functools.lru_cache(maxsize=1)
def _kernel():
    from .triton_moe_gemm import ensure_cc_env

    ensure_cc_env()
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

    return triton, prefix_gemm


def linear(inputs: torch.Tensor, payload: PrefixSlice) -> torch.Tensor:
    """Multiply by a prefix projection without materializing its dense weight."""
    if (not isinstance(inputs, torch.Tensor) or inputs.ndim < 1 or inputs.device.type != "cuda"
            or inputs.layout != torch.strided):
        raise ValueError("Bitplane CUDA input must be a strided CUDA tensor with a final feature dimension.")
    if inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Bitplane CUDA supports float16, bfloat16, and float32 inputs.")
    if torch.is_grad_enabled():
        raise RuntimeError("Bitplane CUDA execution does not provide a training backward contract.")
    _validate_payload_layout(payload, inputs.device)
    geometry = payload.geometry
    if inputs.shape[-1] != geometry.columns:
        raise ValueError("Bitplane CUDA input width does not match the stored projection.")
    if not supports(device=inputs.device, geometry=geometry, depth=payload.depth):
        raise RuntimeError("Bitplane CUDA requires Triton and a supported SM80+ device.")
    rows = math.prod(inputs.shape[:-1])
    if rows * geometry.columns > _MAX_INDEX or rows * geometry.rows > _MAX_INDEX:
        raise ValueError("Bitplane CUDA input or output exceeds the supported index range.")
    _validate_payload_values(payload)
    output = torch.empty((*inputs.shape[:-1], geometry.rows), device=inputs.device, dtype=inputs.dtype)
    if rows == 0:
        return output
    flat = inputs.reshape(rows, geometry.columns).contiguous()
    planes = payload.planes + (payload.planes[-1],) * (8 - payload.depth)
    with torch.cuda.device(inputs.device):
        stream = torch.cuda.current_stream(inputs.device)
        for tensor in (flat, *payload.planes, payload.codebook):
            tensor.record_stream(stream)
        triton, kernel = _kernel()
        grid = (triton.cdiv(rows, 16) * triton.cdiv(geometry.rows, 32),)
        kernel[grid](flat, *planes, payload.codebook, output, rows, geometry.rows, geometry.columns,
                     geometry.group_size, payload.depth, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32,
                     num_warps=4, num_stages=2)
    return output
