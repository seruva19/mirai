"""SM120 FP8 dX backward kernels and exact FP32-accumulating numerical references.

Supports both ``fp8`` (DeepSeek-style 128x128 block-scaled E4M3 weights) and
``nvfp4`` (decoded with block-16 scales along ``K`` and FP32 global scale, then
re-quantized along the backward reduction axis ``N`` in 128x1 blocks — never
reusing forward ``K``-axis swizzles or casting nibbles without rescaling).

Layout & numerical specification for ``dX [M, K] = dY [M, N] @ W [N, K]``:
- ``dY`` is padded along ``N`` to a multiple of ``FP8_DX_BLOCK_SIZE = 128`` and
  along ``M`` to a multiple of ``FP8_DX_MM_ALIGN = 16`` (for native tensor-core
  ``torch._scaled_mm`` alignment on arbitrary/ragged group sizes).
- Native dense BF16 operands fitting the packing budget use tensorwise E4M3
  scales and one GEMM. Packed weights retain the tiled contract below.
- Each ``1x128`` tile of ``dY`` is quantized online to FP8 E4M3 with per-tile
  FP32 scale ``amax.clamp(min=1e-12) / 448.0``.
- Native execution runs tiled ``torch._scaled_mm(left_e4m3_rowmajor,
  right_e4m3_colmajor, out_dtype=torch.float32, use_fast_accum=False)`` with
  FP32 accumulation across reduction tiles ``N // 128``, bounding temporary
  workspace to a tile pair, conversion scratch and two M-chunk FP32 matrices.
- ``native=True`` fails closed on non-SM120 / non-CUDA devices and records
  verified kernel calls via ``record_dx_kernel_call("sm120_fp8_dx")``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .blockwise_fp8 import (
    BLOCKWISE_FP8_BLOCK_SIZE,
    BlockwiseFP8Meta,
    _validate_blockwise_fp8_layout,
)
from .microscaling_quant import (
    MicroscalingMeta,
    _decode_e4m3,
    _encode_e4m3,
    _decode_e2m1,
    _nvfp4_scale_errors,
    _unpack_nibbles,
    validate_microscaling_layout,
    validate_microscaling_payload,
)

if TYPE_CHECKING:
    from .sm120_grouped_fp4 import GroupedFP4Payload


FP8_DX_BLOCK_SIZE = BLOCKWISE_FP8_BLOCK_SIZE  # 128 along reduction axis N
FP8_DX_MM_ALIGN = 16
_E4M3_MAX = 448.0
_SCALE_EPS = 1e-12
MAX_FP8_DX_TILE_WORKSPACE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class Fp8DxKernelSpec:
    """Explicit layout, alignment, accumulation, and workspace contract."""

    block_size: int = FP8_DX_BLOCK_SIZE
    mm_align: int = FP8_DX_MM_ALIGN
    accum_dtype: str = "float32"
    dy_format: str = "float8_e4m3fn"
    weight_format: str = "float8_e4m3fn"
    weight_requant_axis: str = "reduction_N_128x1"
    max_tile_workspace_bytes: int = MAX_FP8_DX_TILE_WORKSPACE_BYTES


FP8_DX_SPEC = Fp8DxKernelSpec()


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("sm120_fp8_dx requires torch.")


def _pad_multiple(value: int, align: int) -> int:
    return ((int(value) + align - 1) // align) * align


def probe_sm120_scaled_mm_backward_support(precision, *, device=None):
    """Report device and dtype support independently of individual operand layouts."""
    from mirai.core.moe.runtime.gemm import probe_backend

    backends = {"fp8_scaled_mm": "sm120_fp8_dx", "nvfp4_scaled_mm": "sm120_nvfp4_dx"}
    if precision not in backends:
        raise RuntimeError(f"Unsupported SM120 backward precision {precision!r}.")
    return probe_backend(backends[precision], device=device)


def sm120_nvfp4_dx_scaled_mm(grad_output, weight_n_k, *, native=False):
    """Reblock both operands along N, including the transposed frozen projection."""
    from .microscaling_quant import dequantize_microscaling, quantize_microscaling

    if native:
        status = probe_sm120_scaled_mm_backward_support("nvfp4_scaled_mm", device=grad_output.device)
        if not status.available:
            raise RuntimeError(status.reason)
    if weight_n_k.ndim != 2 or grad_output.shape[-1] != weight_n_k.shape[0]:
        raise ValueError("Expected matching dY [..., N] and weight [N, K].")
    n, k = weight_n_k.shape
    dy = grad_output.reshape(-1, n)
    m = dy.shape[0]
    if not m:
        return grad_output.new_empty((*grad_output.shape[:-1], k))

    if native:
        from mirai.core.moe.runtime.gemm import record_dx_kernel_call
        from .scaled_dx_triton import pack_scaled_operand

        a, sa, ga = pack_scaled_operand(dy, fp4=True)
        b, sb, gb = pack_scaled_operand(weight_n_k.to(dy.device).t(), fp4=True)
        out = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32,
                               use_fast_accum=False)
        out.mul_(ga * gb)
        record_dx_kernel_call("sm120_nvfp4_dx")
    else:
        def encode(matrix):
            matrix = F.pad(matrix, (0, -n % 16))
            payload = quantize_microscaling("nvfp4", matrix, validate_finite=False)
            return dequantize_microscaling(*payload, dtype=torch.float32, device=matrix.device)

        out = encode(dy) @ encode(weight_n_k.to(dy.device).t()).t()
    return out[:m, :k].reshape(*grad_output.shape[:-1], k).to(grad_output.dtype)


def _ensure_native_sm120_fp8_dx(device: "torch.device") -> None:
    from mirai.core.moe.runtime.gemm import probe_backend

    status = probe_backend("sm120_fp8_dx", device=device)
    if not status.available:
        raise RuntimeError(status.reason)


def _quantize_dy_tile_e4m3(tile_fp32: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize a ``[M, 128]`` FP32 gradient tile per-row to E4M3 uint8 + FP32 scale."""
    scales = tile_fp32.abs().amax(dim=-1).clamp(min=_SCALE_EPS) / _E4M3_MAX
    codes = _encode_e4m3(tile_fp32 / scales.unsqueeze(-1))
    return codes, scales


def _quantize_weight_tile_n_e4m3(tile_fp32: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    """Quantize a ``[128, K]`` FP32 weight tile along reduction axis N (128x1) to E4M3."""
    scales = tile_fp32.abs().amax(dim=-2).clamp(min=_SCALE_EPS) / _E4M3_MAX
    codes = _encode_e4m3(tile_fp32 / scales.unsqueeze(-2))
    return codes, scales


def _workspace_bytes(padded_k: int) -> tuple[int, int]:
    """Fixed and per-row live bytes, excluding inputs and the final output.

    Reserve twelve 32-bit lanes per tile element for the software E4M3 path
    (magnitude, exponent, mantissa, masks, codes and expression temporaries).
    This also covers padded weight storage and column-major repacking.
    """
    block = FP8_DX_BLOCK_SIZE
    scratch = 12 * 4 * block
    fixed = padded_k * scratch + _pad_multiple(padded_k, block) * 4 + 4
    row = 4 * (2 * padded_k + block) + scratch + 4
    return fixed, row


def _run_fp8_dx_tiled_2d(
    dy_2d: "torch.Tensor",
    n_dim: int,
    k_dim: int,
    *,
    tile_provider,
    native: bool = False,
) -> "torch.Tensor":
    """Core tiled ``dX [M, K] = dY [M, N] @ W [N, K]`` with FP32 accumulation.

    ``tile_provider(n_block, n_start, n_end, padded_k)`` returns
    ``(w_codes_uint8 [128, padded_k], w_col_scales_fp32 [padded_k])``.
    """
    m_dim = int(dy_2d.shape[0])
    if m_dim == 0:
        return dy_2d.new_empty((0, k_dim), dtype=torch.float32)
    if int(dy_2d.shape[1]) != n_dim:
        raise ValueError(f"dY width {int(dy_2d.shape[1])} does not match weight out_features {n_dim}.")
    if native:
        _ensure_native_sm120_fp8_dx(dy_2d.device)

    block = FP8_DX_BLOCK_SIZE
    padded_m = _pad_multiple(m_dim, FP8_DX_MM_ALIGN) if native else m_dim
    padded_n = _pad_multiple(n_dim, block)
    padded_k = _pad_multiple(k_dim, FP8_DX_MM_ALIGN) if native else k_dim

    fixed_bytes, row_bytes = _workspace_bytes(padded_k)
    tile_bytes = padded_m * row_bytes + fixed_bytes
    if tile_bytes > MAX_FP8_DX_TILE_WORKSPACE_BYTES:
        # Process in M-chunks to keep peak temporary tile workspace strictly bounded.
        available_row_bytes = MAX_FP8_DX_TILE_WORKSPACE_BYTES - fixed_bytes
        if available_row_bytes < FP8_DX_MM_ALIGN * row_bytes:
            raise ValueError(
                f"FP8 dX workspace budget ({MAX_FP8_DX_TILE_WORKSPACE_BYTES} B) cannot hold "
                f"weight tile and {FP8_DX_MM_ALIGN} aligned rows for padded_k={padded_k}."
            )
        max_rows = max(
            FP8_DX_MM_ALIGN,
            (available_row_bytes // row_bytes) // FP8_DX_MM_ALIGN * FP8_DX_MM_ALIGN,
        )
        if max_rows >= m_dim:
            raise ValueError(
                f"FP8 dX chunking could not shrink m_dim={m_dim} below max_rows={max_rows} "
                f"for padded_k={padded_k}."
            )
        out = dy_2d.new_empty((m_dim, k_dim))
        for row0 in range(0, m_dim, max_rows):
            row1 = min(m_dim, row0 + max_rows)
            out[row0:row1] = _run_fp8_dx_tiled_2d(
                dy_2d[row0:row1], n_dim, k_dim, tile_provider=tile_provider, native=native
            )
        return out

    accumulator = torch.zeros((padded_m, padded_k), dtype=torch.float32, device=dy_2d.device)
    unit_scale = torch.ones(1, device=dy_2d.device, dtype=torch.float32) if native else None

    for n_block in range(padded_n // block):
        n_start = n_block * block
        n_end = min(n_dim, n_start + block)
        dy_tile = dy_2d[:, n_start:n_end].float()
        if padded_m != m_dim or n_end - n_start != block:
            dy_tile = F.pad(dy_tile, (0, block - (n_end - n_start), 0, padded_m - m_dim))
        dy_codes, dy_scales = _quantize_dy_tile_e4m3(dy_tile)
        w_codes, w_col_scales = tile_provider(n_block, n_start, n_end, padded_k)

        if native:
            left = dy_codes.contiguous().view(torch.float8_e4m3fn)
            # torch._scaled_mm requires mat2 to be column-major (stride(0) == 1).
            right = w_codes.t().contiguous().t().view(torch.float8_e4m3fn)
            partial = torch._scaled_mm(
                left,
                right,
                scale_a=unit_scale,
                scale_b=unit_scale,
                out_dtype=torch.float32,
                use_fast_accum=False,
            )
            partial.mul_(dy_scales.unsqueeze(-1))
            accumulator.addcmul_(partial, w_col_scales.unsqueeze(0))
            del partial, left, right
        else:
            left_fp32 = _decode_e4m3(dy_codes) * dy_scales.unsqueeze(-1)
            right_fp32 = _decode_e4m3(w_codes) * w_col_scales.unsqueeze(0)
            accumulator.addmm_(left_fp32, right_fp32)
            del left_fp32, right_fp32
        del dy_tile, dy_codes, dy_scales, w_codes, w_col_scales

    if native:
        from mirai.core.moe.runtime.gemm import record_dx_kernel_call

        record_dx_kernel_call("sm120_fp8_dx")

    return accumulator[:m_dim, :k_dim]


def sm120_fp8_dx_blockwise(
    grad_output: "torch.Tensor",
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    meta: BlockwiseFP8Meta,
    *,
    native: bool = False,
) -> "torch.Tensor":
    """Fine-grained FP8 dX backward for ``blockwise_fp8`` (128x128 E4M3) frozen weights."""
    _require_torch()
    _validate_blockwise_fp8_layout(codes, scales, meta)
    out_features, in_features = meta.shape
    leading = tuple(int(dim) for dim in grad_output.shape[:-1])
    if int(grad_output.shape[-1]) != out_features:
        raise ValueError(
            f"grad_output last dim {int(grad_output.shape[-1])} does not match weight out_features {out_features}."
        )
    dy_2d = grad_output.reshape(-1, out_features)
    if dy_2d.shape[0] == 0:
        return grad_output.new_empty((*leading, in_features))

    block = FP8_DX_BLOCK_SIZE
    padded_out = math.ceil(out_features / block) * block
    padded_in_blocks = math.ceil(in_features / block) * block
    target_device = grad_output.device

    def tile_provider(n_block: int, n_start: int, n_end: int, padded_k: int):
        tile = codes[n_start:n_end, :].to(device=target_device)
        pad_rows = block - (n_end - n_start)
        pad_cols = padded_k - in_features
        if pad_rows > 0 or pad_cols > 0:
            tile = F.pad(tile, (0, pad_cols, 0, pad_rows))
        col_scales = scales[n_block].to(device=target_device, dtype=torch.float32).repeat_interleave(block)
        if padded_k <= padded_in_blocks:
            col_scales = col_scales[:padded_k]
        else:
            col_scales = F.pad(col_scales, (0, padded_k - padded_in_blocks), value=1.0)
        return tile, col_scales

    if padded_out == 0:  # pragma: no cover - guarded by positive shape validation
        return grad_output.new_empty((*leading, in_features))
    dx_2d = _run_fp8_dx_tiled_2d(
        dy_2d, out_features, in_features, tile_provider=tile_provider, native=native
    )
    return dx_2d.reshape(*leading, in_features).to(dtype=grad_output.dtype)


def sm120_fp8_dx_from_dense_weight(
    grad_output: "torch.Tensor",
    weight_n_k: "torch.Tensor",
    *,
    native: bool = False,
) -> "torch.Tensor":
    """Compute dense dX with tensorwise native or bounded tiled E4M3 packing."""
    _require_torch()
    if weight_n_k.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight_n_k.shape)}.")
    out_features, in_features = int(weight_n_k.shape[0]), int(weight_n_k.shape[1])
    leading = tuple(int(dim) for dim in grad_output.shape[:-1])
    dy_2d = grad_output.reshape(-1, out_features)
    if dy_2d.shape[0] == 0:
        return grad_output.new_empty((*leading, in_features))

    if native:
        _ensure_native_sm120_fp8_dx(grad_output.device)
        m = dy_2d.shape[0]
        rows = _pad_multiple(m, 32) + _pad_multiple(in_features, 32)
        if (dy_2d.dtype == torch.bfloat16 and weight_n_k.device == dy_2d.device
                and rows * _pad_multiple(out_features, 128) <= MAX_FP8_DX_TILE_WORKSPACE_BYTES):
            from mirai.core.moe.runtime.gemm import record_dx_kernel_call
            from .scaled_dx_triton import pack_scaled_operand

            a, sa = pack_scaled_operand(dy_2d, fp4=False)
            b, sb = pack_scaled_operand(weight_n_k.t(), fp4=False)
            out = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb,
                                   out_dtype=dy_2d.dtype, use_fast_accum=False)
            record_dx_kernel_call("sm120_fp8_dx")
            return out[:m, :in_features].reshape(*leading, in_features)

    block = FP8_DX_BLOCK_SIZE

    def tile_provider(n_block: int, n_start: int, n_end: int, padded_k: int):
        tile = weight_n_k[n_start:n_end, :].to(device=grad_output.device, dtype=torch.float32)
        pad_rows = block - (n_end - n_start)
        pad_cols = padded_k - in_features
        if pad_rows > 0 or pad_cols > 0:
            tile = F.pad(tile, (0, pad_cols, 0, pad_rows))
        return _quantize_weight_tile_n_e4m3(tile)

    dx_2d = _run_fp8_dx_tiled_2d(
        dy_2d, out_features, in_features, tile_provider=tile_provider, native=native
    )
    return dx_2d.reshape(*leading, in_features).to(dtype=grad_output.dtype)


def sm120_fp8_dx_nvfp4(
    grad_output: "torch.Tensor",
    codes: "torch.Tensor",
    scales: "torch.Tensor",
    global_scale: "torch.Tensor",
    meta: MicroscalingMeta,
    *,
    native: bool = False,
    dx_backend: str = "sm120_fp8_dx",
) -> "torch.Tensor":
    """FP8 dX for NVFP4 frozen weights via block-16/global decode + N-axis 128x1 requant."""
    _require_torch()
    if meta.format != "nvfp4" or len(meta.shape) != 2:
        raise ValueError("sm120_fp8_dx_nvfp4 requires a 2D NVFP4 weight matrix.")
    validate_microscaling_payload(codes, scales, global_scale, meta)
    n, k = meta.shape
    if codes.ndim != 2 or grad_output.shape[-1] != n:
        raise ValueError("Expected one NVFP4 matrix and matching grad_output width.")

    if dx_backend == "sm120_nvfp4_dx":
        from .microscaling_quant import dequantize_microscaling

        weight = dequantize_microscaling(codes, scales, global_scale, meta,
                                         dtype=torch.float32, device=grad_output.device)
        return sm120_nvfp4_dx_scaled_mm(grad_output, weight, native=native)

    def tile_provider(n_block, start, end, padded_k):
        return _nvfp4_tile(codes, scales, global_scale, start, end, k, padded_k, grad_output.device)

    result = _run_fp8_dx_tiled_2d(
        grad_output.reshape(-1, n), n, k, tile_provider=tile_provider, native=native
    )
    return result.reshape(*grad_output.shape[:-1], k).to(grad_output.dtype)


def _nvfp4_tile(codes, scales, global_scale, start, end, k, padded_k, device):
    # Every 128-row tile begins at a block-16 boundary, even for odd K.
    first, last = start * k // 16, (end * k + 15) // 16
    packed = codes[..., first:last, :].to(device)
    local = _decode_e4m3(scales[..., first:last].to(device))
    factors = local * global_scale.to(device=device, dtype=torch.float32)[..., None]
    values = _decode_e2m1(_unpack_nibbles(packed)) * factors[..., None]
    rows = end - start
    tile = values.flatten(-2)[..., :rows * k].unflatten(-1, (rows, k))
    if rows < FP8_DX_BLOCK_SIZE or k < padded_k:
        tile = F.pad(tile, (0, padded_k - k, 0, FP8_DX_BLOCK_SIZE - rows))
    return _quantize_weight_tile_n_e4m3(tile)


def _accumulate_groups(acc, left, right, a, b, unit, lengths: list[int], native: bool):
    # The grouped PyTorch operator only returns BF16. Keep the ragged FP32
    # GEMMs in a scripted loop to preserve each group's reduction order.
    for i, length in enumerate(lengths):
        if native:
            partial = torch._scaled_mm(
                left[i], right[i], scale_a=unit, scale_b=unit,
                out_dtype=torch.float32, use_fast_accum=False,
            )
            acc[i].addcmul_(partial.mul_(a[i, :, None]), b[i, None, :])
        else:
            acc[i, :length].addmm_(left[i, :length], right[i])


@lru_cache(maxsize=1)
def _group_accumulator():
    return torch.jit.script(_accumulate_groups)


def sm120_grouped_fp8_dx_nvfp4(
    grad_output: "torch.Tensor",
    payload: "GroupedFP4Payload",
    boundaries: "torch.Tensor",
    *,
    native: bool = False,
    dx_backend: str = "sm120_fp8_dx",
) -> "torch.Tensor":
    """Batch ragged experts and decode only one reduction tile per workspace chunk."""
    _require_torch()
    from .sm120_grouped_fp4 import _ends

    if grad_output.ndim != 2:
        raise ValueError("Grouped FP8 dX requires a 2D grad_output tensor.")
    if payload.meta.format != "nvfp4":
        raise ValueError("sm120_grouped_fp8_dx_nvfp4 requires NVFP4 payloads.")
    if native:
        _ensure_native_sm120_fp8_dx(grad_output.device)
    codes, scales, globals_ = payload.codes, payload.scales, payload.global_scales
    payload._validate_metadata()
    validate_microscaling_layout(codes, scales, globals_, payload.meta)
    n, k = payload.meta.shape
    m, width = grad_output.shape
    ends = _ends(
        boundaries, rows=m, columns=k, fmt="nvfp4",
        scale_errors=_nvfp4_scale_errors(scales, globals_).to(device=boundaries.device),
    ).ends
    if codes.ndim != 3 or len(ends) != len(codes) or width != n:
        raise ValueError("Expected one NVFP4 matrix per group and matching grad_output width.")
    device = grad_output.device
    out = grad_output.new_empty((m, k))
    if not m:
        return out
    if dx_backend == "sm120_nvfp4_dx":
        start = 0
        for expert, stop in enumerate(ends):
            if stop > start:
                out[start:stop] = sm120_fp8_dx_nvfp4(
                    grad_output[start:stop], codes[expert], scales[expert], globals_[expert],
                    payload.meta, native=native, dx_backend=dx_backend,
                )
            start = stop
        return out
    block = FP8_DX_BLOCK_SIZE
    padded_k = _pad_multiple(k, FP8_DX_MM_ALIGN) if native else k
    fixed, row = _workspace_bytes(padded_k)
    budget = MAX_FP8_DX_TILE_WORKSPACE_BYTES
    align = FP8_DX_MM_ALIGN
    # Prefer keeping each expert intact to avoid decoding its weights again.
    longest = max(stop - start for start, stop in zip((0, *ends), ends))
    per_group = fixed + _pad_multiple(longest, align) * row
    batch = max(1, min(len(ends), budget // per_group))
    max_rows = (budget // batch - fixed) // row // align * align
    if max_rows < align:
        raise ValueError(f"FP8 dX workspace budget ({budget} B) cannot hold an aligned group tile.")
    jobs = [
        (expert, pos, min(stop, pos + max_rows))
        for expert, (start, stop) in enumerate(zip((0, *ends), ends))
        for pos in range(start, stop, max_rows)
    ]
    unit = torch.ones(1, device=device, dtype=torch.float32)
    accumulate = _group_accumulator()
    for base in range(0, len(jobs), batch):
        chunk = jobs[base:base + batch]
        size = len(chunk)
        lengths = [stop - start for _, start, stop in chunk]
        height = max(lengths)
        if native:
            height = _pad_multiple(height, FP8_DX_MM_ALIGN)
        experts = torch.tensor([e for e, _, _ in chunk], device="cpu").to(codes.device, non_blocking=True)
        starts = torch.tensor([a for _, a, _ in chunk], device="cpu").to(device, non_blocking=True)
        rows = (starts[:, None] + torch.arange(height, device=device)).clamp_max_(m - 1)
        accumulator = grad_output.new_zeros((size, height, padded_k), dtype=torch.float32)
        global_batch = globals_.index_select(0, experts)
        for start in range(0, n, block):
            end = min(start + block, n)
            dy = grad_output[:, start:end].index_select(0, rows.flatten()).view(size, height, -1).float()
            if end - start < block:
                dy = F.pad(dy, (0, block - end + start))
            left, a = _quantize_dy_tile_e4m3(dy)
            first, last = start * k // 16, (end * k + 15) // 16
            right, b = _nvfp4_tile(
                codes[:, first:last].index_select(0, experts),
                scales[:, first:last].index_select(0, experts),
                global_batch, 0, end - start, k, padded_k, device,
            )
            if native:
                left = left.contiguous().view(torch.float8_e4m3fn)
                right = right.transpose(1, 2).contiguous().transpose(1, 2).view(torch.float8_e4m3fn)
            else:
                left = _decode_e4m3(left) * a[..., None]
                right = _decode_e4m3(right) * b[:, None, :]
            accumulate(accumulator, left, right, a, b, unit, lengths, native)
            del dy, left, right, a, b
        for index, (_, start, stop) in enumerate(chunk):
            out[start:stop] = accumulator[index, :stop-start, :k]
        del accumulator
    if native:
        from mirai.core.moe.runtime.gemm import record_dx_kernel_call

        record_dx_kernel_call("sm120_fp8_dx")
    return out


def sm120_grouped_fp8_dx_from_dense_weights(
    grad_output: "torch.Tensor",
    weights_g_n_k: "torch.Tensor",
    boundaries: "torch.Tensor",
    *,
    native: bool = False,
    dx_backend: str = "sm120_fp8_dx",
) -> "torch.Tensor":
    """Grouped FP8 dX over decoded expert weights ``[G, N, K]`` with cumulative ``boundaries``."""
    _require_torch()
    if grad_output.ndim != 2 or weights_g_n_k.ndim != 3:
        raise ValueError("Expected 2D grad_output [M, N] and 3D weights [G, N, K].")
    if native:
        _ensure_native_sm120_fp8_dx(grad_output.device)
    columns = int(weights_g_n_k.shape[2])
    out = grad_output.new_empty((grad_output.shape[0], columns))
    ends = [int(v) for v in boundaries.detach().cpu().tolist()]
    start = 0
    for expert, stop in enumerate(ends):
        if stop > start:
            kernel = sm120_nvfp4_dx_scaled_mm if dx_backend == "sm120_nvfp4_dx" else sm120_fp8_dx_from_dense_weight
            out[start:stop] = kernel(
                grad_output[start:stop],
                weights_g_n_k[expert],
                native=native,
            )
        start = stop
    return out
