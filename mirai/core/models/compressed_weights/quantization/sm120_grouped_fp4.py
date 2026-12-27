"""Routed MXFP8-by-FP4 reference and optional SM120 operator discovery.

MX formats use UE8M0 scales per 32 values. NVFP4 uses E4M3 scales per
16 values and one FP32 decode multiplier per expert. The 4over6 quantizer
selects existing payload values and does not change this decoding convention.
The SM120 mixed-MMA design is described in https://arxiv.org/abs/2611.16219.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from typing import Any, Literal
from weakref import WeakKeyDictionary

import torch

from .microscaling_quant import (
    MicroscalingMeta,
    _decode_e4m3,
    _decode_e8m0,
    _encode_e2m1,
    _encode_e4m3,
    _pack_nibbles,
    dequantize_microscaling,
    normalize_nvfp4_scale_rule,
    quantize_microscaling,
    _check_nvfp4_scale_errors,
    _nvfp4_scale_errors,
    validate_microscaling_layout,
    validate_microscaling_payload,
)


@dataclass(frozen=True)
class GroupedFP4Payload:
    """One fixed [N,K] FP4 matrix per group in Mirai's canonical layout."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scales: torch.Tensor
    meta: MicroscalingMeta
    nvfp4_scale_rule: str = "standard"

    def _validate_metadata(self) -> None:
        if self.meta.format not in {"mxfp4", "nvfp4"} or len(self.meta.shape) != 2:
            raise ValueError("grouped FP4 requires MXFP4 or NVFP4 matrix metadata")
        if any(int(size) <= 0 for size in self.meta.shape):
            raise ValueError("grouped FP4 matrix dimensions must be positive")
        if self.codes.ndim != 3 or self.scales.ndim != 2 or self.global_scales.ndim != 1:
            raise ValueError("grouped FP4 payload must have one leading expert axis")
        if not (self.codes.device == self.scales.device == self.global_scales.device):
            raise ValueError("grouped FP4 payload tensors must share a device")
        if self.global_scales.dtype != torch.float32:
            raise ValueError("grouped FP4 global scales must use FP32 decode multipliers")
        if any(t.requires_grad for t in (self.codes, self.scales, self.global_scales)):
            raise ValueError("grouped FP4 payload must be frozen")
        rule = normalize_nvfp4_scale_rule(self.nvfp4_scale_rule)
        if self.meta.format != "nvfp4" and rule != "standard":
            raise ValueError("adaptive scale rules require NVFP4")

    def validate(self) -> None:
        self._validate_metadata()
        validate_microscaling_payload(self.codes, self.scales, self.global_scales, self.meta)


@dataclass(frozen=True)
class GroupedFP4Layout:
    """Data-row endpoints and truthful CUTLASS offset-divisibility promise."""

    ends: tuple[int, ...]
    rows: int
    columns: int
    weight_format: str

    def validate(self) -> None:
        if self.rows < 0 or self.columns <= 0:
            raise ValueError("routed rows must be nonnegative and K positive")
        if self.weight_format not in {"mxfp4", "nvfp4"}:
            raise ValueError("unsupported grouped FP4 format")
        if any(v < 0 for v in self.ends) or any(b < a for a, b in zip(self.ends, self.ends[1:])):
            raise ValueError("group boundaries must be nonnegative and nondecreasing")
        if (self.ends[-1] if self.ends else 0) != self.rows:
            raise ValueError("last group boundary must equal routed rows")

    @property
    def offset_divisibility(self) -> int:
        self.validate()
        for divisor in (128, 64):
            if all(end % divisor == 0 for end in self.ends):
                return divisor
        return 1

    @property
    def row_aligned_payload(self) -> bool:
        # MXFP8 activation blocks are 32 values; FP4 bytes pack two values.
        block = 16 if self.weight_format == "nvfp4" else 32
        return self.columns % 2 == 0 and self.columns % block == 0 and self.columns % 32 == 0


def grouped_scale_atoms(blocks: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Pad each [rows, K-blocks] scale matrix independently to 128x4 atoms.

    The swizzle and per-group padding follow the CUTLASS grouped operator
    documentation: https://docs.nvidia.com/cutlass/latest/media/docs/operators/tutorials/010_moe_grouped_gemm.html
    Returned offsets are byte offsets only for one-byte scale tensors.
    """
    if not blocks:
        raise ValueError("at least one scale block is required")
    first = blocks[0]
    if first.ndim != 2 or first.element_size() != 1:
        raise ValueError("scale blocks must be rank-2 and use one-byte elements")
    chunks = []
    offsets = [0]
    for block in blocks:
        if block.ndim != 2 or block.dtype != first.dtype or block.device != first.device:
            raise ValueError("scale blocks must share rank, dtype, and device")
        rows, columns = block.shape
        if rows == 0 or columns == 0:
            chunk = block.new_empty((0,))
        else:
            padded = torch.nn.functional.pad(block, (0, (-columns) % 4, 0, (-rows) % 128))
            chunk = padded.reshape(-1, 4, 32, padded.shape[1] // 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)
        chunks.append(chunk)
        offsets.append(offsets[-1] + int(chunk.numel()))
    return torch.cat(chunks), tuple(offsets)


_WEIGHT_ATOMS: WeakKeyDictionary = WeakKeyDictionary()


def _weight_scale_atoms(scales, rows, columns, groups):
    # A storage owns at most one layout. Views and in-place updates must not alias
    # a different scale matrix. Inference-mode tensors do not track _version across
    # staging-buffer reuse, so skip caching to avoid stale scale atoms.
    if scales.is_inference():
        atoms, _ = grouped_scale_atoms(tuple(scales[g].reshape(rows, columns) for g in groups))
        return atoms
    storage = scales.untyped_storage()
    version = scales._version
    stream = torch.cuda.current_stream(scales.device).cuda_stream if scales.is_cuda else None
    key = (version, scales.storage_offset(), scales.shape, scales.stride(), scales.dtype,
           rows, columns, tuple(groups), stream)
    cached = _WEIGHT_ATOMS.get(storage)
    if cached is not None and cached[0] == key:
        return cached[1]
    atoms, _ = grouped_scale_atoms(tuple(scales[g].reshape(rows, columns) for g in groups))
    _WEIGHT_ATOMS[storage] = (key, atoms)
    return atoms


def _ends(boundaries: torch.Tensor, *, rows: int, columns: int, fmt: str, scale_errors=None) -> GroupedFP4Layout:
    if boundaries.ndim != 1 or boundaries.dtype not in (torch.int32, torch.int64):
        raise ValueError("group boundaries must be an int32 or int64 vector")
    if scale_errors is not None:
        # Validate payload values and read launch boundaries in one transfer.
        packed = torch.cat((scale_errors.to(boundaries.dtype), boundaries)).cpu()
        _check_nvfp4_scale_errors(*packed[:2].tolist())
        boundaries = packed[2:]
    layout = GroupedFP4Layout(tuple(boundaries.tolist()), rows, columns, fmt)
    layout.validate()
    return layout


@lru_cache(maxsize=128)
def _nvfp4_peak_limit(q16_count: int) -> float:
    limit = torch.finfo(torch.bfloat16).max * 0.5 / (q16_count * 43008)
    threshold = torch.tensor(limit, dtype=torch.float32, device="cpu")
    if float(threshold) < limit:
        threshold = torch.nextafter(threshold, torch.full_like(threshold, torch.inf))
    return float(threshold)


def _check_nvfp4_scales(x_codes, x_scales, weight_codes, local_scales, effective_scales, ends):
    rows, q32_count = x_scales.shape
    groups, n, q16_count = local_scales.shape
    device = x_codes.device
    x_abs = x_codes.reshape(rows, q32_count, 32) & 0x7F
    minimum = x_abs.masked_fill(x_abs == 0, 0xFF).amin(dim=-1)
    maximum = x_abs.amax(dim=-1)
    activation_error = (
        ~torch.isfinite(x_scales) | ~torch.isfinite(_decode_e4m3(maximum) * x_scales)
        | ((minimum != 0xFF) & (_decode_e4m3(minimum) * x_scales == 0))
    )

    # Repeated endpoints denote empty groups, whose weights must not affect guards.
    endpoints = torch.tensor(ends, device="cpu", dtype=torch.int64).to(device, non_blocking=True)
    row_groups = torch.searchsorted(endpoints, torch.arange(rows, device=device), right=True)
    index = row_groups[:, None].expand_as(x_scales)
    low = x_scales.new_full((groups, q32_count), torch.inf)
    high = x_scales.new_zeros((groups, q32_count))
    low.scatter_reduce_(0, index, x_scales, "amin")
    high.scatter_reduce_(0, index, x_scales, "amax")
    active = (endpoints.diff(prepend=endpoints.new_zeros(1)) > 0)[:, None]
    magnitude = effective_scales.abs()
    nonzero = ((weight_codes.reshape(groups, n, q16_count, 8) & 0x77) != 0).any(dim=-1)
    scale_error = ~torch.isfinite(magnitude) | ((local_scales != 0) & (magnitude == 0))
    decode_error = ~torch.isfinite(magnitude * 6.0) | (nonzero & (magnitude != 0) & (magnitude * 0.5 == 0))
    weight_max = magnitude.amax(dim=1)
    weight_min = magnitude.masked_fill(~(magnitude > 0), torch.inf).amin(dim=1)
    paired_max = high.repeat_interleave(2, dim=1) * weight_max
    paired_min = low.repeat_interleave(2, dim=1) * weight_min
    paired_error = ~torch.isfinite(paired_max) | (weight_min.isfinite() & (paired_min == 0))

    # E8M0 scales are powers of two. Their product with an FP32 weight is
    # exact near the bound. Round the comparison threshold upward to FP32.
    threshold = _nvfp4_peak_limit(q16_count)
    peak = high.amax(dim=1) * weight_max.amax(dim=1)
    errors = torch.stack((
        activation_error.any(),
        (active & scale_error.any(dim=1)).any(),
        (active & decode_error.any(dim=1)).any(),
        (active & paired_error).any(),
        (active[:, 0] & (~torch.isfinite(peak) | (peak >= threshold))).any(),
    ))
    messages = (
        "native mixed Q16 FP8/NVFP4 activation scales cause nonfinite or underflowed values",
        "native mixed Q16 FP8/NVFP4 local x global weight scales are nonfinite or underflowed",
        "native mixed Q16 FP8/NVFP4 decoded weight values can overflow or underflow",
        "native mixed Q16 FP8/NVFP4 activation x weight scales are nonfinite or underflowed",
        "native mixed Q16 FP8/NVFP4 scale range exceeds the finite accumulator bound",
    )
    for failed, message in zip(errors.cpu().tolist(), messages, strict=True):
        if failed:
            raise RuntimeError(message)


def _native_nvfp4_forward(inputs, codes, scales, global_scales, meta, ends):
    """Run MXFP8 x NVFP4 through two raw Q16 products per Q32 group."""
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) != (12, 0):
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires CUDA SM120")
    if inputs.dtype != torch.bfloat16:
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires BF16 activations and output")
    if meta.format != "nvfp4":
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires NVFP4 weights")
    if not GroupedFP4Layout(ends, int(inputs.shape[0]), int(meta.shape[1]), meta.format).row_aligned_payload:
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires K divisible by 32")
    if not all(hasattr(torch, name) for name in ("uint16", "uint32")):
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires PyTorch 16-bit and 32-bit unsigned views")
    with torch.cuda.device(inputs.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("native mixed Q16 FP8/NVFP4 does not support CUDA graph capture")
    if not inputs.shape[0]:
        return inputs.new_empty((0, int(meta.shape[0])))

    try:
        from .sm120_grouped_fp4_gluon import run_nvfp4_mixed_q16
    except (ImportError, OSError) as exc:
        raise RuntimeError("native mixed Q16 FP8/NVFP4 requires Triton Gluon") from exc

    return _run_nvfp4_mixed(inputs, codes, scales, global_scales, meta, ends, run_nvfp4_mixed_q16)


def _run_nvfp4_mixed(inputs, codes, scales, global_scales, meta, ends, run_nvfp4_mixed_q16):
    rows, k = map(int, inputs.shape)
    groups, n = int(codes.shape[0]), int(meta.shape[0])
    q32_count, q16_count = k // 32, k // 16
    x_codes, x_scale_codes, _, _ = quantize_microscaling("mxfp8_e4m3", inputs, validate_finite=False)
    x_codes = x_codes.reshape(rows, k).contiguous()
    x_scale_codes = x_scale_codes.reshape(rows, q32_count).contiguous()
    x_scales = _decode_e8m0(x_scale_codes).contiguous()
    weight_codes = codes.reshape(groups, n, k // 2).contiguous()
    local_scales = _decode_e4m3(scales.reshape(groups, n, q16_count))
    effective_scales = (local_scales * global_scales.reshape(groups, 1, 1)).contiguous()

    _check_nvfp4_scales(x_codes, x_scales, weight_codes, local_scales, effective_scales, ends)

    work_items = []
    start = 0
    for group, stop in enumerate(ends):
        for tile_start in range(start, stop, 16):
            work_items.append((group, tile_start, stop))
        start = stop
    if not work_items:
        raise RuntimeError("native mixed Q16 FP8/NVFP4 has routed rows but no nonempty expert tiles")
    if len(work_items) > 2**31 - 1 or (n + 7) // 8 > 65535:
        raise RuntimeError("native mixed Q16 FP8/NVFP4 launch grid exceeds CUDA grid limits")

    work = torch.tensor(work_items, dtype=torch.int64, device="cpu").to(inputs.device, non_blocking=True)
    output = torch.empty((rows, n), dtype=torch.float32, device=inputs.device)
    run_nvfp4_mixed_q16(
        inputs,
        x_codes,
        x_scales,
        weight_codes,
        effective_scales,
        work,
        output,
    )
    return output.to(inputs.dtype)


def _native_forward(inputs, codes, scales, global_scales, meta, ends):
    if meta.format == "nvfp4":
        return _native_nvfp4_forward(inputs, codes, scales, global_scales, meta, ends)
    return _cutlass_native_forward(inputs, codes, scales, global_scales, meta, ends)


def _cutlass_native_forward(inputs, codes, scales, global_scales, meta, ends):
    """Discover and run only a provider-declared SM120 mixed-operand operator."""
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) != (12, 0):
        raise RuntimeError("native grouped FP8/FP4 requires CUDA SM120")
    if inputs.dtype != torch.bfloat16:
        raise RuntimeError("native grouped FP8/FP4 requires BF16 activations and output")
    k = int(meta.shape[1])
    layout = GroupedFP4Layout(ends, int(inputs.shape[0]), k, meta.format)
    if not layout.row_aligned_payload:
        raise RuntimeError("native grouped FP8/FP4 requires row-aligned K divisible by 32")
    if not all(hasattr(torch, name) for name in ("float8_e4m3fn", "float8_e8m0fnu", "float4_e2m1fn_x2")):
        raise RuntimeError("native grouped FP8/FP4 requires PyTorch FP8, E8M0, and packed FP4 dtypes")
    try:
        import cutlass.operators as ops
    except (ImportError, OSError) as exc:
        raise RuntimeError("native grouped FP8/FP4 requires CUTLASS Operator API") from exc
    if not inputs.shape[0]:
        return inputs.new_empty((0, meta.shape[0]))
    groups, n = int(codes.shape[0]), int(meta.shape[0])
    x_codes, x_scales, _, _ = quantize_microscaling("mxfp8_e4m3", inputs, validate_finite=False)
    x_matrix = x_codes.reshape(-1, k).contiguous().view(torch.float8_e4m3fn)
    w_matrix = codes.reshape(groups, n, k // 2).contiguous().view(torch.float4_e2m1fn_x2).transpose(1, 2)
    x_scale_matrix = x_scales.reshape(-1, k // 32)
    weight_block = int(meta.block_size)
    starts = (0, *ends[:-1])
    x_atoms, _ = grouped_scale_atoms(tuple(x_scale_matrix[a:b] for a, b in zip(starts, ends)))
    w_atoms = _weight_scale_atoms(scales, n, k // weight_block, range(groups))
    x_rows = sum(((b - a + 127) // 128) * 128 for a, b in zip(starts, ends))
    x_columns = ((k // 32 + 3) // 4) * 4
    x_atoms = x_atoms.view(x_rows, x_columns).view(torch.float8_e8m0fnu)
    w_scale_dtype = torch.float8_e4m3fn if meta.format == "nvfp4" else torch.float8_e8m0fnu
    w_atoms = w_atoms.view(groups, -1).view(w_scale_dtype)
    output = torch.empty((inputs.shape[0], n), dtype=torch.bfloat16, device=inputs.device)
    boundaries = torch.tensor(ends, dtype=torch.int32, device=inputs.device)
    try:
        epilogue = None
        weight_mode = ops.ScaleMode.Blockwise1x32
        if meta.format == "nvfp4":
            weight_mode = ops.ScaleMode.Blockwise1x16
            epilogue = ops.PerGroupScaleEpilogueArguments(
                global_scale_a=torch.ones(groups, dtype=torch.float32, device=inputs.device),
                global_scale_b=global_scales,
            )
        args = ops.IndexPtrGroupedGemmArguments(
            A=ops.ScaledOperand(x_matrix, x_atoms, ops.ScaleMode.Blockwise1x32, ops.ScaleSwizzleMode.Swizzle32x4x4),
            B=ops.ScaledOperand(w_matrix, w_atoms, weight_mode, ops.ScaleSwizzleMode.Swizzle32x4x4),
            out=output, accumulator_type=torch.float32, offsets=boundaries, offsets_along="m",
            epilogue=epilogue, offsets_value_divisibility=layout.offset_divisibility,
        )
        candidates = [
            operator for operator in ops.get_operators(args)
            if operator.metadata.supports(args, target_sm="120a")
        ]
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("CUTLASS Operator API does not support this mixed FP8/FP4 contract") from exc
    if not candidates:
        raise RuntimeError("no SM120 CUTLASS grouped operator supports these mixed FP8/FP4 operands and layout")
    operator = candidates[0]
    requirement = operator.get_workspace_size(args)
    workspace = None
    if requirement.size_bytes:
        workspace = ops.workspace.Workspace(
            torch.empty(requirement.size_bytes, dtype=torch.uint8, device=inputs.device),
            alignment_bytes=requirement.ptr_alignment,
        )
        operator.initialize_workspace(args, workspace)
    operator.run(args, workspace=workspace)
    return output.to(inputs.dtype)


def _flashinfer_mxfp8_mxfp4_inputs(inputs, codes, scales, meta, ends):
    """Prepare FlashInfer's packed weights and swizzled per-group scales.

    The scale offsets and 128x4 atom layout are specified by FlashInfer 0.7.6:
    https://github.com/flashinfer-ai/flashinfer/blob/ebf047a43bf84a2d0a635d25c697b51f4addded9/include/flashinfer/gemm/group_gemm_mxfp4_groupwise_sm120.cuh
    https://github.com/flashinfer-ai/flashinfer/blob/ebf047a43bf84a2d0a635d25c697b51f4addded9/tests/gemm/test_groupwise_scaled_gemm_mxfp4.py
    """
    k, n = int(meta.shape[1]), int(meta.shape[0])
    starts = (0, *ends[:-1])
    active = [(g, start, end) for g, (start, end) in enumerate(zip(starts, ends)) if end > start]
    padded_lengths = [((end - start + 3) // 4) * 4 for _, start, end in active]
    boundaries = [0]
    for length in padded_lengths:
        boundaries.append(boundaries[-1] + length)
    if boundaries[-1] > 2**31 - 1:
        raise RuntimeError("FlashInfer grouped GEMM boundaries exceed int32")

    padded_inputs = torch.cat([
        torch.nn.functional.pad(inputs[start:end], (0, 0, 0, length - (end - start)))
        for (_, start, end), length in zip(active, padded_lengths)
    ])
    x_codes, x_scales, _, _ = quantize_microscaling("mxfp8_e4m3", padded_inputs, validate_finite=False)
    x_matrix = x_codes.reshape(-1, k).contiguous().view(torch.float8_e4m3fn)
    x_scales = x_scales.reshape(-1, k // 32)

    x_chunks = []
    current_rows = 0
    for i, length in enumerate(padded_lengths):
        # FlashInfer computes the scale pointer from the padded data offset
        # and group index; this may leave a gap between adjacent scale atoms.
        scale_start = ((boundaries[i] + i * 127) // 128) * 128
        if scale_start > current_rows:
            x_chunks.append(x_scales.new_zeros((scale_start - current_rows) * (k // 32)))
        atom, _ = grouped_scale_atoms((x_scales[boundaries[i]:boundaries[i + 1]],))
        x_chunks.append(atom)
        current_rows = scale_start + ((length + 127) // 128) * 128
    x_atoms = torch.cat(x_chunks).view(current_rows, k // 32)

    n_padded = ((n + 7) // 8) * 8
    weight_codes = codes.reshape(-1, n, k // 2)
    selected_codes = torch.stack([weight_codes[g] for g, _, _ in active])
    selected_codes = torch.nn.functional.pad(selected_codes, (0, 0, 0, n_padded - n)).contiguous()
    weight_atoms = _weight_scale_atoms(scales, n, k // 32, tuple(g for g, _, _ in active))
    padded_n_scales = ((n_padded + 127) // 128) * 128
    weight_atoms = weight_atoms.view(len(active), padded_n_scales, k // 32)
    indptr = torch.tensor(boundaries, dtype=torch.int32, device=inputs.device)
    return x_matrix, selected_codes, x_atoms, weight_atoms, indptr, active, boundaries


def _flashinfer_forward(inputs, codes, scales, meta, ends):
    """Run the versioned FlashInfer MXFP8-by-MXFP4 grouped GEMM contract."""
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) != (12, 0):
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires CUDA SM120")
    if inputs.dtype != torch.bfloat16:
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires BF16 activations and output")
    if meta.format != "mxfp4":
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires MXFP4 weights")
    if int(meta.shape[1]) % 128:
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires K divisible by 128")
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires PyTorch E4M3")
    try:
        import flashinfer
        from flashinfer.gemm import group_gemm_mxfp8_mxfp4_nt_groupwise
    except (ImportError, OSError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 grouped MXFP8/MXFP4 is required") from exc
    fi_base = str(getattr(flashinfer, "__version__", "")).split("+", 1)[0]
    if fi_base != "0.7.6" and not fi_base.startswith("0.7.6.post"):
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 requires version 0.7.6")
    if not callable(group_gemm_mxfp8_mxfp4_nt_groupwise):
        raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 entry point is not callable")
    if not inputs.shape[0]:
        return inputs.new_empty((0, int(meta.shape[0])))
    x, w, x_scale, w_scale, indptr, active, boundaries = _flashinfer_mxfp8_mxfp4_inputs(
        inputs, codes, scales, meta, ends,
    )
    output = group_gemm_mxfp8_mxfp4_nt_groupwise(
        x, w, x_scale, w_scale, indptr,
        mma_sm=1, tile_m=128, tile_n=128, tile_k=128, swap_ab=False,
        out_dtype=torch.bfloat16,
    )
    n = int(meta.shape[0])
    return torch.cat([
        output[boundaries[i]:boundaries[i] + end - start, :n]
        for i, (_, start, end) in enumerate(active)
    ])


def _flashinfer_nvfp4_inputs_with_unpad(inputs, codes, scales, global_scales, meta, ends):
    """Vectorized preparation of active groups for the FlashInfer 0.7.6 NVFP4 scale ABI."""
    k, n = int(meta.shape[1]), int(meta.shape[0])
    columns = k // 16
    device = inputs.device
    active = [(g, a, b) for g, (a, b) in enumerate(zip((0, *ends[:-1]), ends)) if b > a]
    boundaries = [0]
    for _, start, stop in active:
        boundaries.append(boundaries[-1] + (stop - start + 3) // 4 * 4)
    if boundaries[-1] > 2**31 - 1:
        raise RuntimeError("FlashInfer grouped NVFP4 boundaries exceed int32")
    num_active = len(active)
    padded_n = (n + 31) // 32 * 32
    padded_n_scales = (padded_n + 127) // 128 * 128
    padded_cols = (columns + 3) // 4 * 4
    if num_active == 0:
        return (
            codes.new_empty((0, k // 2)),
            codes.new_empty((0, padded_n, k // 2)),
            scales.new_empty((0, padded_cols)),
            scales.new_empty((0, padded_n_scales, padded_cols)),
            torch.tensor(boundaries, dtype=torch.int32, device=device),
            global_scales.new_empty((0,)),
            active,
            boundaries,
            None,
        )

    counts = [stop - start for _, start, stop in active]
    orig_starts = [start for _, start, _ in active]
    lengths = [boundaries[i + 1] - boundaries[i] for i in range(num_active)]
    scale_offsets = [(boundaries[i] + i * 127) // 128 * 128 for i in range(num_active)]
    total_padded = boundaries[-1]
    total_scale_rows = scale_offsets[-1] + (lengths[-1] + 127) // 128 * 128

    group_arange = torch.arange(num_active, dtype=torch.int64, device=device)
    # Transfer the small host layout once for all active experts.
    counts_t, orig_starts_t, padded_starts_t, lengths_t, scale_offsets_t, active_idx = torch.tensor(
        [counts, orig_starts, boundaries[:-1], lengths, scale_offsets, [g for g, _, _ in active]],
        dtype=torch.int64, device=device,
    ).unbind()

    row_group = torch.repeat_interleave(
        group_arange, counts_t, output_size=int(inputs.shape[0])
    )
    row_amax = inputs.detach().abs().amax(dim=-1).float()
    group_amax = row_amax.new_zeros((num_active,))
    group_amax.scatter_reduce_(0, row_group, row_amax, reduce="amax", include_self=True)
    x_global = (group_amax / (448.0 * 6.0)).clamp(min=1e-30)

    dst_rows = None
    if total_padded != inputs.shape[0]:
        row_idx = torch.arange(inputs.shape[0], device=device)
        dst_rows = padded_starts_t[row_group] + row_idx - orig_starts_t[row_group]

    # Quantize real rows only. Scatter compressed bytes into padded storage
    # to avoid materializing a second, full FP32 activation matrix.
    x_scales = scales.new_zeros((total_padded, columns))
    x_codes = codes.new_zeros((total_padded, k // 2))
    row_tile = max(1, (1024 * 1024) // k)
    for start in range(0, inputs.shape[0], row_tile):
        tile = slice(start, start + row_tile)
        blocks = inputs[tile].detach().float().reshape(-1, columns, 16)
        tile_global = x_global[row_group[tile]].unsqueeze(-1)
        tile_scales = _encode_e4m3((blocks.abs().amax(dim=-1) / 6.0) / tile_global)
        decoded = _decode_e4m3(tile_scales) * tile_global
        values = blocks / decoded.clamp_min(1e-30).unsqueeze(-1)
        target = tile if dst_rows is None else dst_rows[tile]
        x_scales[target] = tile_scales
        x_codes[target] = _pack_nibbles(_encode_e2m1(values)).reshape(-1, k // 2)

    padded_row_group = torch.repeat_interleave(group_arange, lengths_t, output_size=total_padded)
    padded_row_idx = torch.arange(total_padded, dtype=torch.int64, device=device)
    scale_dst_rows = scale_offsets_t[padded_row_group] + (
        padded_row_idx - padded_starts_t[padded_row_group]
    )
    scale_grid = x_scales.new_zeros((total_scale_rows, padded_cols))
    if padded_cols == columns:
        scale_grid.index_copy_(0, scale_dst_rows, x_scales)
    else:
        scale_grid.index_copy_(
            0, scale_dst_rows, torch.nn.functional.pad(x_scales, (0, padded_cols - columns))
        )
    x_atoms = (
        scale_grid.reshape(total_scale_rows // 128, 4, 32, padded_cols // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(total_scale_rows, padded_cols)
    )

    weights = codes.reshape(-1, n, k // 2).index_select(0, active_idx)
    if padded_n > n:
        weights = torch.nn.functional.pad(weights, (0, 0, 0, padded_n - n))
    weights = weights.contiguous()
    weight_atoms = _weight_scale_atoms(scales, n, columns, tuple(g for g, _, _ in active))
    weight_atoms = weight_atoms.view(num_active, padded_n_scales, padded_cols)
    alpha = x_global * global_scales.index_select(0, active_idx)
    indptr = torch.tensor(boundaries, dtype=torch.int32, device=device)
    return (
        x_codes,
        weights,
        x_atoms,
        weight_atoms,
        indptr,
        alpha,
        active,
        boundaries,
        dst_rows,
    )


def _flashinfer_nvfp4_inputs(inputs, codes, scales, global_scales, meta, ends):
    """Prepare active groups for the FlashInfer 0.7.6 NVFP4 scale ABI."""
    return _flashinfer_nvfp4_inputs_with_unpad(
        inputs, codes, scales, global_scales, meta, ends
    )[:8]


def _flashinfer_nvfp4_forward(inputs, codes, scales, global_scales, meta, ends):
    """Run the separate native NVFP4 activation and weight contract."""
    if inputs.device.type != "cuda" or torch.cuda.get_device_capability(inputs.device) != (12, 0):
        raise RuntimeError("FlashInfer grouped NVFP4 requires CUDA SM120")
    if inputs.dtype != torch.bfloat16 or meta.format != "nvfp4" or meta.shape[1] % 128:
        raise RuntimeError("FlashInfer grouped NVFP4 requires BF16 activations, NVFP4 weights and K divisible by 128")
    try:
        import flashinfer
        from flashinfer.gemm import group_gemm_nvfp4_nt_groupwise
    except (ImportError, OSError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 grouped NVFP4 is required") from exc
    version = str(getattr(flashinfer, "__version__", "")).split("+", 1)[0]
    if ((version != "0.7.6" and not version.startswith("0.7.6.post"))
            or not callable(group_gemm_nvfp4_nt_groupwise)):
        raise RuntimeError("FlashInfer 0.7.6 grouped NVFP4 is required")
    if not inputs.shape[0]:
        return inputs.new_empty((0, meta.shape[0]))
    x, w, xs, ws, indptr, alpha, _, boundaries, dst_rows = _flashinfer_nvfp4_inputs_with_unpad(
        inputs, codes, scales, global_scales, meta, ends,
    )
    output = group_gemm_nvfp4_nt_groupwise(x, w, xs, ws, indptr, alpha, out_dtype=inputs.dtype)
    if output.shape != (boundaries[-1], w.shape[1]) or output.dtype != inputs.dtype or output.device != inputs.device:
        raise RuntimeError("FlashInfer grouped NVFP4 returned an incompatible output")
    n = meta.shape[0]
    if dst_rows is None:
        return output[:, :n].contiguous()
    return output.index_select(0, dst_rows)[:, :n].contiguous()


class _GroupedFP8FP4Reference(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, codes, scales, global_scales, meta, ends, native):
        ctx.save_for_backward(codes, scales, global_scales)
        ctx.meta, ctx.ends, ctx.input_dtype = meta, ends, inputs.dtype
        if native == "flashinfer":
            return _flashinfer_forward(inputs, codes, scales, meta, ends)
        if native == "flashinfer_nvfp4":
            return _flashinfer_nvfp4_forward(inputs, codes, scales, global_scales, meta, ends)
        if native is True:
            return _native_forward(inputs, codes, scales, global_scales, meta, ends)
        activation_format = "nvfp4" if native == "nvfp4_reference" else "mxfp8_e4m3"
        pieces = []
        start = 0
        for group, stop in enumerate(ends):
            if stop > start:
                rows = inputs[start:stop]
                k = int(rows.shape[1])
                padded = torch.nn.functional.pad(rows, (0, (-k) % 32))
                x_codes = quantize_microscaling(activation_format, padded)
                x = dequantize_microscaling(*x_codes, dtype=torch.float32, device=inputs.device)[:, :k]
                weight = dequantize_microscaling(
                    codes[group], scales[group], global_scales[group], meta,
                    dtype=torch.float32, device=inputs.device,
                )
                with torch.autocast(device_type=inputs.device.type, enabled=False):
                    pieces.append(x @ weight.t())
            start = stop
        result = torch.cat(pieces) if pieces else inputs.new_empty((0, meta.shape[0]), dtype=torch.float32)
        return result.to(inputs.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        codes, scales, global_scales = ctx.saved_tensors
        pieces = []
        start = 0
        for group, stop in enumerate(ctx.ends):
            if stop > start:
                weight = dequantize_microscaling(
                    codes[group], scales[group], global_scales[group], ctx.meta,
                    dtype=torch.float32, device=grad_output.device,
                )
                with torch.autocast(device_type=grad_output.device.type, enabled=False):
                    pieces.append(grad_output[start:stop].float() @ weight)
            start = stop
        dx = torch.cat(pieces) if pieces else grad_output.new_empty((0, ctx.meta.shape[1]), dtype=torch.float32)
        return dx.to(ctx.input_dtype), None, None, None, None, None, None


def grouped_fp8_fp4_reference(
    inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
) -> torch.Tensor:
    """Quantized forward with straight-through activation gradient and frozen weights."""
    return _grouped_fp8_fp4(inputs, payload, boundaries, native=False)


def grouped_fp8_fp4_native(
    inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
) -> torch.Tensor:
    """Run an exact matching SM120 mixed-operand provider or raise without fallback."""
    return _grouped_fp8_fp4(inputs, payload, boundaries, native=True)


def grouped_mxfp8_mxfp4_flashinfer_sm120(
    inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
) -> torch.Tensor:
    """Use FlashInfer's grouped mixed GEMM, preserving the reference backward."""
    if inputs.device.type == "cuda":
        with torch.cuda.device(inputs.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FlashInfer grouped MXFP8/MXFP4 does not support CUDA graph capture")
    return _grouped_fp8_fp4(inputs, payload, boundaries, native="flashinfer")


def grouped_nvfp4_reference(inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor) -> torch.Tensor:
    """Use NVFP4 activation quantization and a frozen-weight straight-through gradient."""
    return _grouped_fp8_fp4(inputs, payload, boundaries, native="nvfp4_reference")


def grouped_nvfp4_flashinfer_sm120(
    inputs: torch.Tensor, payload: GroupedFP4Payload, boundaries: torch.Tensor,
) -> torch.Tensor:
    """Use FlashInfer's native NVFP4 grouped GEMM without fallback."""
    if inputs.device.type == "cuda":
        with torch.cuda.device(inputs.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FlashInfer grouped NVFP4 does not support CUDA graph capture")
    return _grouped_fp8_fp4(inputs, payload, boundaries, native="flashinfer_nvfp4")


def _grouped_fp8_fp4(
    inputs, payload, boundaries, *, native: bool | Literal["flashinfer", "flashinfer_nvfp4", "nvfp4_reference"],
):
    if payload.meta.format == "nvfp4":
        payload._validate_metadata()
        validate_microscaling_layout(payload.codes, payload.scales, payload.global_scales, payload.meta)
        scale_errors = _nvfp4_scale_errors(payload.scales, payload.global_scales)
    else:
        payload.validate()
        scale_errors = None
    if native in ("flashinfer_nvfp4", "nvfp4_reference") and payload.meta.format != "nvfp4":
        raise ValueError("Grouped NVFP4 requires NVFP4 weights")
    if inputs.ndim != 2 or not inputs.is_floating_point():
        raise ValueError("grouped input must be a floating-point matrix")
    if boundaries.device != inputs.device:
        raise ValueError("group boundaries and inputs must share a device")
    if int(inputs.shape[1]) != payload.meta.shape[1]:
        raise ValueError("grouped input and weight K must agree")
    if payload.codes.device != inputs.device:
        raise ValueError("grouped FP4 weights and inputs must share a device")
    layout = _ends(
        boundaries, rows=int(inputs.shape[0]), columns=int(inputs.shape[1]),
        fmt=payload.meta.format, scale_errors=scale_errors,
    )
    if len(layout.ends) != int(payload.codes.shape[0]):
        raise ValueError("group count must match packed expert weights")
    if native == "flashinfer_nvfp4" and torch.is_inference_mode_enabled():
        return _flashinfer_nvfp4_forward(
            inputs, payload.codes, payload.scales, payload.global_scales, payload.meta, layout.ends,
        )
    return _GroupedFP8FP4Reference.apply(
        inputs, payload.codes, payload.scales, payload.global_scales, payload.meta, layout.ends, native,
    )


@dataclass(frozen=True)
class Sm120NativeFp4Probe:
    supported: bool
    cuda_available: bool
    compute_capability: tuple[int, int] | None
    target_arch: str
    ptx_mma_supported: bool
    gluon_available: bool
    cutlass_available: bool
    flashinfer_mxfp8_mxfp4_available: bool
    flashinfer_nvfp4_available: bool
    scaled_mm_available: bool
    supported_activation_quants: tuple[str, ...]
    reason: str

    @property
    def flashinfer_available(self) -> bool:
        return self.flashinfer_mxfp8_mxfp4_available or self.flashinfer_nvfp4_available


@lru_cache(maxsize=None)
def _smoke_flashinfer(device_index: int, weight_format: Literal["mxfp4", "nvfp4"]) -> bool:
    target = torch.device("cuda", device_index)
    try:
        with torch.no_grad(), torch.cuda.device(target):
            x = torch.ones((4, 128), device=target, dtype=torch.bfloat16)
            weight = x.new_ones((128, 128))
            codes, scales, global_scale, meta = quantize_microscaling(weight_format, weight)
            codes, scales = codes.unsqueeze(0), scales.unsqueeze(0)
            if weight_format == "mxfp4":
                _flashinfer_forward(x, codes, scales, meta, (4,))
            else:
                _flashinfer_nvfp4_forward(x, codes, scales, global_scale.reshape(1), meta, (4,))
            torch.cuda.synchronize(target)
    except (AssertionError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False
    return True


def probe_sm120_native_fp4_support(device: Any = None) -> Sm120NativeFp4Probe:
    """Check SM120 and discover native providers before dispatch."""
    target = torch.device("cuda" if device is None else device)
    cuda = torch.cuda.is_available()
    capability = torch.cuda.get_device_capability(target) if cuda and target.type == "cuda" else None
    if target.type == "cuda" and target.index is None and cuda:
        target = torch.device("cuda", torch.cuda.current_device())
    return _probe_sm120_native_fp4(target, cuda, capability)


@lru_cache(maxsize=8)
def _probe_sm120_native_fp4(target, cuda, capability):
    scaled = callable(getattr(torch, "_scaled_mm", None))
    instruction = "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32"
    if capability != (12, 0):
        return Sm120NativeFp4Probe(
            False, cuda, capability, "sm_120a", False, False, False, False, False, scaled, (),
            f"Native packed activation quantization requires sm_120a CUDA and PTX {instruction}; got {target} {capability}.",
        )

    def available(module, symbol):
        try:
            return callable(getattr(import_module(module), symbol, None))
        except (ImportError, OSError, RuntimeError):
            return False

    gluon = available(f"{__package__}.sm120_grouped_fp4_gluon", "run_nvfp4_mixed_q16")
    cutlass = available("cutlass.operators", "get_operators")
    mx = available("flashinfer.gemm", "group_gemm_mxfp8_mxfp4_nt_groupwise") and _smoke_flashinfer(target.index, "mxfp4")
    nv = available("flashinfer.gemm", "group_gemm_nvfp4_nt_groupwise") and _smoke_flashinfer(target.index, "nvfp4")
    failures = []
    if gluon or cutlass:
        with torch.no_grad(), torch.cuda.device(target):
            x = torch.zeros((128, 128), device=target, dtype=torch.bfloat16)
            for name, enabled, operation, fmt in (
                ("Gluon PTX", gluon, _native_nvfp4_forward, "nvfp4"),
                ("CUTLASS target_sm=120a", cutlass, _cutlass_native_forward, "mxfp4"),
            ):
                if not enabled:
                    continue
                try:
                    codes, scales, global_scale, meta = quantize_microscaling(fmt, x)
                    operation(x, codes.unsqueeze(0), scales.unsqueeze(0), global_scale.reshape(1), meta, (128,))
                    torch.cuda.synchronize(target)
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    failures.append(f"{name}: {exc}")
                    if fmt == "nvfp4":
                        gluon = False
                    else:
                        cutlass = False
    quants = tuple(q for q, supported in (("fp8_e4m3", gluon or cutlass or mx), ("nvfp4", nv)) if supported)
    return Sm120NativeFp4Probe(
        bool(quants), cuda, capability, "sm_120a", gluon, gluon, cutlass, mx, nv, scaled, quants,
        "" if quants else (
            f"Install an sm_120a Gluon, CUTLASS, or FlashInfer provider supporting PTX {instruction}. "
            + " ".join(failures)
        ),

    )


def grouped_fp4_w4a16_dx_reference(grad_output, payload: GroupedFP4Payload, boundaries):
    """Exact pure-PyTorch reference for grouped W4A16 dX (``grad_output @ W``) over packed FP4 experts."""
    if grad_output.ndim != 2:
        raise ValueError("grad_output must be a 2D tensor.")
    columns = int(payload.meta.shape[1])
    out = grad_output.new_empty((grad_output.shape[0], columns))
    ends = [int(v) for v in boundaries.detach().cpu().tolist()]
    start = 0
    for expert, stop in enumerate(ends):
        if stop > start:
            weight = dequantize_microscaling(
                payload.codes[expert],
                payload.scales[expert],
                payload.global_scales[expert],
                payload.meta,
                dtype=torch.float32,
                device=grad_output.device,
            )
            out[start:stop] = (grad_output[start:stop].float() @ weight).to(dtype=grad_output.dtype)
        start = stop
    return out


class _Sm120ForwardW4A16Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, forward_fn, backward_w4a16_fn):
        ctx.backward_w4a16_fn = backward_w4a16_fn
        return forward_fn(inputs)

    @staticmethod
    def backward(ctx, grad_output):
        return ctx.backward_w4a16_fn(grad_output), None, None


def sm120_grouped_forward_w4a16_backward(
    inputs, payload=None, boundaries=None, *, activation_quant,
    allow_training_forward=False, forward_fn=None, backward_w4a16_fn=None,
    dx_backend: str = "w4a16_triton",
):
    """Use native quantized forward with an exact W4A16 or SM120 FP8 dX backward for training."""
    if activation_quant not in {"fp8_e4m3", "nvfp4"}:
        raise ValueError("activation_quant must be fp8_e4m3 or nvfp4.")
    dx_choice = str(dx_backend or "w4a16_triton").strip().lower()
    if dx_choice not in {"w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx"}:
        raise ValueError("dx_backend must be w4a16_triton or sm120_fp8_dx.")
    training = torch.is_grad_enabled() and inputs.requires_grad
    if training and not allow_training_forward:
        raise ValueError("SM120 training requires explicit opt-in.")
    if training and backward_w4a16_fn is None:
        if payload is None or boundaries is None:
            raise ValueError("SM120 training requires packed payloads or an exact W4A16 backward callback.")
        if dx_choice in {"sm120_fp8_dx", "sm120_nvfp4_dx"}:
            from .sm120_fp8_dx import sm120_grouped_fp8_dx_nvfp4

            def backward_w4a16_fn(grad_output):
                if payload.meta.format != "nvfp4":
                    raise RuntimeError(
                        f"sm120_fp8_dx grouped backward requires NVFP4 weights, got {payload.meta.format!r}."
                    )
                return sm120_grouped_fp8_dx_nvfp4(grad_output, payload, boundaries, native=True, dx_backend=dx_choice)
        else:
            from mirai.core.moe.runtime.gemm import record_dx_kernel_call
            from .grouped_fp4_triton import grouped_fp4_projection

            def backward_w4a16_fn(grad_output):
                if not grad_output.is_cuda or grad_output.dtype not in {torch.float16, torch.bfloat16}:
                    raise RuntimeError("W4A16 Triton dX backward requires CUDA FP16 or BF16 grad_output.")
                if payload.meta.format not in {"nvfp4", "mxfp4"}:
                    raise RuntimeError(f"W4A16 Triton dX backward does not support format {payload.meta.format!r}.")
                dx = grouped_fp4_projection(
                    grad_output.contiguous(), payload.codes, payload.scales, payload.global_scales, boundaries,
                    columns=payload.meta.shape[1], max_group_rows=grad_output.shape[0],
                    transposed_storage=False, format=payload.meta.format, persistent=True,
                )
                record_dx_kernel_call("w4a16_triton")
                return dx
    if forward_fn is None:
        probe = probe_sm120_native_fp4_support(inputs.device)
        if activation_quant not in probe.supported_activation_quants:
            raise RuntimeError(probe.reason or f"No sm_120a PTX provider for {activation_quant}.")
        if payload is None or boundaries is None:
            raise ValueError("Native grouped forward requires packed payload and group boundaries.")
        if activation_quant == "nvfp4":
            if payload.meta.format != "nvfp4" or not probe.flashinfer_nvfp4_available:
                raise RuntimeError("NVFP4 activation quantization requires NVFP4 weights and verified FlashInfer NVFP4.")
            native = grouped_nvfp4_flashinfer_sm120
        elif payload.meta.format == "mxfp4":
            if not (probe.cutlass_available or probe.flashinfer_mxfp8_mxfp4_available):
                raise RuntimeError("MXFP4 forward requires an sm_120a CUTLASS or FlashInfer MXFP8/MXFP4 provider.")
            native = grouped_fp8_fp4_native if probe.cutlass_available else grouped_mxfp8_mxfp4_flashinfer_sm120
        elif payload.meta.format == "nvfp4" and probe.gluon_available:
            native = grouped_fp8_fp4_native
        else:
            raise RuntimeError("NVFP4/FP8 forward requires sm_120a Gluon with mixed FP8/FP4 PTX MMA support.")

        def forward_fn(value):
            return native(value, payload, boundaries)

    if training:
        return _Sm120ForwardW4A16Backward.apply(inputs, forward_fn, backward_w4a16_fn)
    with torch.no_grad():
        return forward_fn(inputs)
