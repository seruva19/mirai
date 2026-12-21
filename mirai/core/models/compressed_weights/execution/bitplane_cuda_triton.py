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
_LUT_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def resolve_lut_dtype(lut_dtype: str | torch.dtype) -> torch.dtype:
    """Resolve and validate a prefix codebook dtype selector."""
    if isinstance(lut_dtype, torch.dtype):
        if lut_dtype in _LUT_DTYPES.values():
            return lut_dtype
        raise ValueError(f"Unsupported bitplane LUT dtype {lut_dtype!r}.")
    key = str(lut_dtype).strip().lower()
    if key not in _LUT_DTYPES:
        raise ValueError("bitplane_lut_dtype must be fp32, fp16, or bf16.")
    return _LUT_DTYPES[key]


def evaluate_lut_error(
    inputs: torch.Tensor,
    payload: PrefixSlice,
    *,
    lut_dtype: str = "fp16",
) -> dict[str, float | str]:
    """Measure codebook quantization error separately from end-to-end GEMM error."""
    import torch.nn.functional as F
    from mirai.core.models.compressed_weights.packed.bitplane_streaming import decode_prefix

    target_dtype = resolve_lut_dtype(lut_dtype)
    with torch.no_grad():
        fp32_book = payload.codebook.to(dtype=torch.float32)
        quant_book = fp32_book.to(dtype=target_dtype)
        roundtrip_book = quant_book.to(dtype=torch.float32)
        book_norm = fp32_book.norm().clamp_min(1e-12)
        lut_quant_err = float((roundtrip_book - fp32_book).norm() / book_norm)
        ref_slice = PrefixSlice(payload.geometry, payload.depth, payload.planes, fp32_book)
        q_slice = PrefixSlice(payload.geometry, payload.depth, payload.planes, roundtrip_book)
        x32 = inputs.detach().to(dtype=torch.float32)
        w_ref = decode_prefix(ref_slice, device=x32.device, dtype=torch.float32)
        w_q = decode_prefix(q_slice, device=x32.device, dtype=torch.float32)
        y_ref = F.linear(x32, w_ref)
        y_q = F.linear(x32, w_q)
        y_norm = y_ref.norm().clamp_min(1e-12)
        gemm_vs_fp32_err = float((y_q - y_ref).norm() / y_norm)
        max_abs_err = float((y_q - y_ref).abs().max()) if y_ref.numel() else 0.0
    return {
        "lut_dtype": str(lut_dtype).strip().lower(),
        "lut_quant_err": lut_quant_err,
        "gemm_vs_fp32_err": gemm_vs_fp32_err,
        "max_abs_err": max_abs_err,
    }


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


def _validate_payload_layout(payload: PrefixSlice, device: torch.device, *, expected_book_dtype: torch.dtype | None = None) -> None:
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
    allowed = (expected_book_dtype,) if expected_book_dtype is not None else (torch.float32, torch.float16, torch.bfloat16)
    if (not isinstance(book, torch.Tensor) or book.device != device or book.dtype not in allowed
            or tuple(book.shape) != (geometry.groups, 1 << depth) or not book.is_contiguous()):
        raise ValueError("Bitplane CUDA codebook must be a contiguous device float32/float16/bfloat16 tensor.")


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
    from .bitplane_cuda_kernel import prefix_gemm

    return triton, prefix_gemm


def linear(
    inputs: torch.Tensor,
    payload: PrefixSlice,
    *,
    lut_dtype: str = "fp32",
) -> torch.Tensor:
    """Multiply by a prefix projection without materializing its dense weight."""
    if (not isinstance(inputs, torch.Tensor) or inputs.ndim < 1 or inputs.device.type != "cuda"
            or inputs.layout != torch.strided):
        raise ValueError("Bitplane CUDA input must be a strided CUDA tensor with a final feature dimension.")
    if inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Bitplane CUDA supports float16, bfloat16, and float32 inputs.")
    if torch.is_grad_enabled():
        raise RuntimeError("Bitplane CUDA execution does not provide a training backward contract.")
    target_book_dtype = resolve_lut_dtype(lut_dtype)
    if not isinstance(payload, PrefixSlice) or not isinstance(payload.codebook, torch.Tensor):
        raise ValueError("Bitplane CUDA execution requires a PrefixSlice with a tensor codebook.")
    active_payload = payload
    if payload.codebook.dtype != target_book_dtype:
        cast_book = payload.codebook.to(dtype=target_book_dtype).contiguous()
        active_payload = PrefixSlice(payload.geometry, payload.depth, payload.planes, cast_book)
    _validate_payload_layout(active_payload, inputs.device, expected_book_dtype=target_book_dtype)
    geometry = active_payload.geometry
    if inputs.shape[-1] != geometry.columns:
        raise ValueError("Bitplane CUDA input width does not match the stored projection.")
    if not supports(device=inputs.device, geometry=geometry, depth=active_payload.depth):
        raise RuntimeError("Bitplane CUDA requires Triton and a supported SM80+ device.")
    rows = math.prod(inputs.shape[:-1])
    if rows * geometry.columns > _MAX_INDEX or rows * geometry.rows > _MAX_INDEX:
        raise ValueError("Bitplane CUDA input or output exceeds the supported index range.")
    if not active_payload.validated:
        _validate_payload_values(active_payload)
    output = torch.empty((*inputs.shape[:-1], geometry.rows), device=inputs.device, dtype=inputs.dtype)
    if rows == 0:
        return output
    flat = inputs.reshape(rows, geometry.columns).contiguous()
    planes = active_payload.planes + (active_payload.planes[-1],) * (8 - active_payload.depth)
    with torch.cuda.device(inputs.device):
        stream = torch.cuda.current_stream(inputs.device)
        for tensor in (flat, *active_payload.planes, active_payload.codebook):
            tensor.record_stream(stream)
        triton, kernel = _kernel()
        grid = (triton.cdiv(rows, 16) * triton.cdiv(geometry.rows, 32),)
        kernel[grid](flat, *planes, active_payload.codebook, output, rows, geometry.rows, geometry.columns,
                     geometry.group_size, active_payload.depth, BLOCK_M=16, BLOCK_N=32, BLOCK_K=32,
                     num_warps=4, num_stages=2)
    return output
