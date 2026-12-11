"""Bounded Triton MXFP4 gradient rounding and FP32 accumulation epilogue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mirai.core.training.objectives.fp4_training_recipe import PhiloxDraw

if TYPE_CHECKING:
    import torch


def _runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        import triton
        import triton.language as tl
    except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - optional runtime
        raise RuntimeError("MXFP4 gradient epilogue requires the installed Triton runtime.") from exc
    return torch, triton, tl


try:
    _torch, _triton, _tl = _runtime()
except RuntimeError:  # pragma: no cover - keep the module importable without Triton
    _torch = _triton = _tl = None


_ROW_WIDTH = 32
_MAX_ROWS = 65536 // _ROW_WIDTH
_BLOCK = 128
_FUSED_OUTPUT_ROWS = 4
_FUSED_DW_OUTPUT_ROWS = 16
_FUSED_DW_REDUCTION_ROWS = 16
_BF16_MAGNITUDE_LUT_SIZE = 1 << 15


if _triton is not None:
    from mirai.core.training.optim.philox_adamw_triton import _philox

    @_triton.jit
    def _uniform(ptr, offsets, mask, base, microbatch, key0, key1, PHILOX: _tl.constexpr):
        if PHILOX:
            bits, _ = _philox(offsets.to(_tl.uint64) + base.to(_tl.uint64), microbatch, key0, key1)
            return (bits >> 8).to(_tl.float32) * 5.960464477539063e-8
        else:
            return _tl.load(ptr + offsets, mask=mask, other=0.0).to(_tl.float32)

    @_triton.jit
    def _mxfp4_round_decode(value, row_scale, random):
        """Apply the reference stochastic E2M1 round and MXFP4 decode."""
        safe_scale = _tl.where(row_scale > 0.0, row_scale, 1.0)
        normalized = _tl.div_rn(value, safe_scale)
        magnitude = _tl.abs(normalized)

        upper = _tl.where(magnitude <= 4.0, 6, 7)
        upper = _tl.where(magnitude <= 3.0, 5, upper)
        upper = _tl.where(magnitude <= 2.0, 4, upper)
        upper = _tl.where(magnitude <= 1.5, 3, upper)
        upper = _tl.where(magnitude <= 1.0, 2, upper)
        upper = _tl.where(magnitude <= 0.5, 1, upper)
        upper = _tl.where(magnitude <= 0.0, 0, upper)

        lower_value = _tl.where(upper >= 7, 4.0, 0.0)
        lower_value = _tl.where(upper == 6, 3.0, lower_value)
        lower_value = _tl.where(upper == 5, 2.0, lower_value)
        lower_value = _tl.where(upper == 4, 1.5, lower_value)
        lower_value = _tl.where(upper == 3, 1.0, lower_value)
        lower_value = _tl.where(upper == 2, 0.5, lower_value)

        upper_value = _tl.where(upper >= 7, 6.0, 0.0)
        upper_value = _tl.where(upper == 6, 4.0, upper_value)
        upper_value = _tl.where(upper == 5, 3.0, upper_value)
        upper_value = _tl.where(upper == 4, 2.0, upper_value)
        upper_value = _tl.where(upper == 3, 1.5, upper_value)
        upper_value = _tl.where(upper == 2, 1.0, upper_value)
        upper_value = _tl.where(upper == 1, 0.5, upper_value)

        interval = upper_value - lower_value
        nonzero_interval = interval > 0.0
        safe_interval = _tl.where(nonzero_interval, interval, 1.0)
        probability = _tl.where(
            nonzero_interval,
            _tl.div_rn(magnitude - lower_value, safe_interval),
            0.0,
        )
        rounded_magnitude = _tl.where(random < probability, upper_value, lower_value)

        negative = normalized.to(_tl.int32, bitcast=True) < 0
        return _tl.where(negative, -rounded_magnitude, rounded_magnitude) * row_scale


    @_triton.jit
    def _mxfp4_gradient_epilogue_kernel(
        rows_ptr,
        scale_ptr,
        random_ptr,
        base, microbatch, key0, key1,
        prior_ptr,
        output_ptr,
        valid,
        PHILOX: _tl.constexpr,
        HAS_PRIOR: _tl.constexpr,
        BLOCK: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = offsets < valid
        row = offsets // 32

        value = _tl.load(rows_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        row_scale = _tl.load(scale_ptr + row, mask=mask, other=1.0).to(_tl.float32)
        random = _uniform(random_ptr, offsets, mask, base, microbatch, key0, key1, PHILOX)

        decoded = _mxfp4_round_decode(value, row_scale, random)
        if HAS_PRIOR:
            previous = _tl.load(prior_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
            decoded = previous + decoded
        _tl.store(output_ptr + offsets, decoded, mask=mask)


    @_triton.jit
    def _mxfp4_dw_fused_k1_kernel(
        x_ptr,
        dy_ptr,
        selected_id,
        scale_lut_ptr,
        random_ptr,
        base, microbatch, key0, key1,
        prior_ptr,
        output_ptr,
        O: _tl.constexpr,
        I: _tl.constexpr,
        HAS_ROW: _tl.constexpr,
        PHILOX: _tl.constexpr,
        HAS_PRIOR: _tl.constexpr,
        BM: _tl.constexpr,
    ):
        output_rows = (_tl.program_id(0) * BM + _tl.arange(0, BM)).to(_tl.int64)
        input_columns = (_tl.program_id(1) * 32 + _tl.arange(0, 32)).to(_tl.int64)
        row_mask = output_rows < O
        element_mask = row_mask[:, None] & (input_columns[None, :] < I)
        element_offsets = output_rows[:, None] * I + input_columns[None, :]

        if HAS_ROW:
            selected_row = selected_id.to(_tl.int64)
            dy = _tl.load(
                dy_ptr + selected_row * O + output_rows,
                mask=row_mask,
                other=0.0,
            ).to(_tl.float32)
            x = _tl.load(x_ptr + selected_row * I + input_columns).to(_tl.float32)
            product = dy[:, None] * x[None, :]
        else:
            product = _tl.full((BM, 32), 0.0, _tl.float32)

        # Match the producer's add_(0.0) before the BF16 leaf cast.
        product = _tl.where(product == 0.0, 0.0, product)
        leaf = product.to(_tl.bfloat16).to(_tl.float32)
        maxima = _tl.max(_tl.abs(leaf), axis=1)
        magnitude_bits = (
            maxima.to(_tl.bfloat16)
            .to(_tl.uint16, bitcast=True)
            .to(_tl.int32)
        )
        row_scale = _tl.load(scale_lut_ptr + magnitude_bits, mask=row_mask, other=1.0)
        random = _uniform(random_ptr, element_offsets, element_mask, base, microbatch, key0, key1, PHILOX)
        decoded = _mxfp4_round_decode(leaf, row_scale[:, None], random)

        if HAS_PRIOR:
            previous = _tl.load(prior_ptr + element_offsets, mask=element_mask, other=0.0)
            decoded = previous + decoded
        _tl.store(output_ptr + element_offsets, decoded, mask=element_mask)


    @_triton.jit
    def _mxfp4_dw_fused_block_kernel(
        x_ptr,
        dy_ptr,
        scale_lut_ptr,
        random_ptr,
        base, microbatch, key0, key1,
        prior_ptr,
        output_ptr,
        K: _tl.constexpr,
        O: _tl.constexpr,
        I: _tl.constexpr,
        PHILOX: _tl.constexpr,
        HAS_PRIOR: _tl.constexpr,
        BM: _tl.constexpr,
        BN: _tl.constexpr,
        BK: _tl.constexpr,
    ):
        output_rows = (
            _tl.program_id(0) * BM + _tl.arange(0, BM)
        ).to(_tl.int64)
        input_columns = (
            _tl.program_id(1) * BN + _tl.arange(0, BN)
        ).to(_tl.int64)
        row_mask = output_rows < O
        column_mask = input_columns < I

        accumulator = _tl.zeros((BM, BN), _tl.float32)
        for reduction_start in range(0, K, BK):
            reduction_rows = reduction_start + _tl.arange(0, BK)
            reduction_mask = reduction_rows < K

            # Load the saved [K, O] dy rows contiguously, then transpose for
            # the [O, K] left operand consumed by the native BF16 dot.
            dy_tile = _tl.load(
                dy_ptr
                + reduction_rows[:, None] * O
                + output_rows[None, :],
                mask=reduction_mask[:, None] & row_mask[None, :],
                other=0.0,
            )
            x_tile = _tl.load(
                x_ptr
                + reduction_rows[:, None] * I
                + input_columns[None, :],
                mask=reduction_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            accumulator = _tl.dot(_tl.trans(dy_tile), x_tile, accumulator)

        element_offsets = (
            output_rows[:, None] * I + input_columns[None, :]
        )
        element_mask = row_mask[:, None] & column_mask[None, :]

        # Match the producer's add_(0.0) before the BF16 leaf cast.
        accumulator = _tl.where(accumulator == 0.0, 0.0, accumulator)
        leaf = accumulator.to(_tl.bfloat16).to(_tl.float32)
        maxima = _tl.max(_tl.abs(leaf), axis=1)
        magnitude_bits = (
            maxima.to(_tl.bfloat16)
            .to(_tl.uint16, bitcast=True)
            .to(_tl.int32)
        )
        row_scale = _tl.load(
            scale_lut_ptr + magnitude_bits,
            mask=row_mask,
            other=1.0,
        )
        random = _uniform(random_ptr, element_offsets, element_mask, base, microbatch, key0, key1, PHILOX)
        decoded = _mxfp4_round_decode(leaf, row_scale[:, None], random)

        if HAS_PRIOR:
            previous = _tl.load(
                prior_ptr + element_offsets,
                mask=element_mask,
                other=0.0,
            )
            decoded = previous + decoded
        _tl.store(output_ptr + element_offsets, decoded, mask=element_mask)


def mxfp4_gradient_epilogue(
    rows: torch.Tensor,
    scale: torch.Tensor,
    random: torch.Tensor | PhiloxDraw,
    prior: torch.Tensor | None,
    *,
    valid: int,
) -> torch.Tensor:
    """Stochastically decode MXFP4 rows and optionally add prior FP32 values.

    A Philox draw generates samples at global offsets. Explicit random tensors
    support reference comparisons. Rows contain complete 32-element blocks and
    ``valid`` selects the output prefix for a ragged final block. ``scale``
    contains one positive, decoded E8M0 value per row. Input value checks and
    random-stream ownership remain with the caller.
    """
    if _torch is None or _triton is None:
        _runtime()
        raise AssertionError("unreachable")

    draw = random if isinstance(random, PhiloxDraw) else None
    if draw is not None:
        random = rows
    if not _torch.is_tensor(rows) or not _torch.is_tensor(scale) or not _torch.is_tensor(random):
        raise TypeError("MXFP4 epilogue rows, scale, and random must be tensors.")
    if prior is not None and not _torch.is_tensor(prior):
        raise TypeError("MXFP4 epilogue prior must be a tensor or None.")
    if rows.ndim != 2 or rows.shape[1] != _ROW_WIDTH or not 1 <= rows.shape[0] <= _MAX_ROWS:
        raise ValueError("MXFP4 epilogue rows must be a bounded nonempty [n, 32] tile.")
    if tuple(random.shape) != tuple(rows.shape) or tuple(scale.shape) != (rows.shape[0],):
        raise ValueError("MXFP4 epilogue random and scale shapes must match rows.")
    if type(valid) is not int or not 0 < valid <= rows.numel():
        raise ValueError("MXFP4 epilogue valid must select a nonempty prefix of rows.")

    tensors = (rows, scale, random) if prior is None else (rows, scale, random, prior)
    if any(tensor.dtype != _torch.float32 for tensor in tensors):
        raise TypeError("MXFP4 epilogue inputs must use FP32.")
    if any(tensor.device != rows.device for tensor in tensors):
        raise ValueError("MXFP4 epilogue tensors must share one device.")
    if rows.device.type != "cuda":
        raise ValueError("MXFP4 Triton epilogue requires CUDA tensors.")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("MXFP4 epilogue tensors must be contiguous.")
    if any(tensor.requires_grad for tensor in tensors):
        raise ValueError("MXFP4 epilogue tensors must not require gradients.")
    if prior is not None and tuple(prior.shape) != (valid,):
        raise ValueError("MXFP4 epilogue prior must have shape [valid].")

    capability = _torch.cuda.get_device_capability(rows.device)
    if capability < (8, 0):
        raise RuntimeError("MXFP4 Triton epilogue requires CUDA SM80 or newer.")

    output = (prior if draw is not None and prior is not None else
              _torch.empty((valid,), dtype=_torch.float32, device=rows.device))
    prior_ptr = rows if prior is None else prior
    _mxfp4_gradient_epilogue_kernel[(_triton.cdiv(valid, _BLOCK),)](
        rows,
        scale,
        random,
        *((draw.offset, draw.microbatch, *draw.key) if draw is not None else (0, 0, 0, 0)),
        prior_ptr,
        output,
        valid,
        PHILOX=draw is not None,
        HAS_PRIOR=prior is not None,
        BLOCK=_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def mxfp4_dw_fused_k1_epilogue(
    x: torch.Tensor,
    dy: torch.Tensor,
    selected_id: int | None,
    scale_lut: torch.Tensor,
    random: torch.Tensor | PhiloxDraw,
    prior: torch.Tensor | None,
    output: torch.Tensor,
) -> torch.Tensor:
    """Fuse the exact K=1 BF16 dW outer product with MXFP4 accumulation.

    ``x`` and ``dy`` are one expert's saved operands with shapes ``[T, I]``
    and ``[T, O]``. The owner supplies a selected token row, or empty operands
    and ``selected_id=None`` for an absent expert. Nonzero selected operands
    must be finite and have magnitudes in ``[2**-30, 2**30]``. ``scale_lut``
    is the canonical device FP32 table of length 32768 indexed by unsigned
    BF16 magnitude bits. Explicit RNG tensors and ``prior`` are flat expert-local slices;
    ``output`` is a fresh contiguous ``[O, I]`` FP32 result slice.

    ``I`` must be divisible by 32 so each CTA owns complete canonical
    MXFP4 scale and RNG groups. The wrapper validates tensor layout and
    hardware constraints; route selection, operand-range checks, and random
    stream ownership remain with the caller.
    """
    if _torch is None or _triton is None:
        _runtime()
        raise AssertionError("unreachable")

    draw = random if isinstance(random, PhiloxDraw) else None
    if draw is not None:
        random = scale_lut
    if not all(_torch.is_tensor(value) for value in (x, dy, scale_lut, random, output)):
        raise TypeError("Fused MXFP4 dW operands, LUT, RNG, and output must be tensors.")
    if prior is not None and not _torch.is_tensor(prior):
        raise TypeError("Fused MXFP4 dW prior must be a tensor or None.")
    if selected_id is not None and (type(selected_id) is not int or selected_id < 0):
        raise TypeError("Fused MXFP4 selected_id must be a nonnegative int or None.")

    if x.ndim != 2 or dy.ndim != 2:
        raise ValueError("Fused MXFP4 dW operands must have shapes [T, I] and [T, O].")
    token_rows, input_width = x.shape
    dy_rows, output_width = dy.shape
    if input_width < 1 or input_width % _ROW_WIDTH != 0 or output_width < 1:
        raise ValueError("Fused MXFP4 dW requires I divisible by 32 and O positive.")
    if dy_rows != token_rows:
        raise ValueError("Fused MXFP4 dW operands must share the saved token-row count.")
    has_row = selected_id is not None
    if has_row:
        if selected_id > 0x7FFFFFFF:
            raise ValueError("Fused MXFP4 selected_id must fit the signed 32-bit kernel ABI.")
        if token_rows < 1 or selected_id >= token_rows:
            raise ValueError("Fused MXFP4 selected_id must index a saved token row.")
    elif token_rows != 0:
        raise ValueError("An absent expert must provide empty [0, I] and [0, O] operands.")

    numel = output_width * input_width
    if tuple(scale_lut.shape) != (_BF16_MAGNITUDE_LUT_SIZE,):
        raise ValueError("Fused MXFP4 scale LUT must have 32768 entries.")
    if (draw is None and tuple(random.shape) != (numel,)) or tuple(output.shape) != (output_width, input_width):
        raise ValueError("Fused MXFP4 RNG and output must match the expert-local [O, I] bank.")
    if prior is not None and tuple(prior.shape) != (numel,):
        raise ValueError("Fused MXFP4 prior must be a flat expert-local [O*I] slice.")

    tensors = (
        (x, dy, scale_lut, random, output)
        if prior is None
        else (x, dy, scale_lut, random, prior, output)
    )
    if (
        x.dtype != _torch.bfloat16
        or dy.dtype != _torch.bfloat16
        or scale_lut.dtype != _torch.float32
        or random.dtype != _torch.float32
    ):
        raise TypeError("Fused MXFP4 dW requires BF16 operands and FP32 LUT/RNG.")
    if output.dtype != _torch.float32 or (prior is not None and prior.dtype != _torch.float32):
        raise TypeError("Fused MXFP4 dW prior and output must use FP32.")
    if any(tensor.device != x.device for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must share one CUDA device.")
    if x.device.type != "cuda":
        raise ValueError("Fused MXFP4 dW Triton kernel requires CUDA tensors.")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must be contiguous.")
    if any(tensor.requires_grad for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must not require gradients.")
    output_storage = output.untyped_storage().data_ptr()
    if any(
        tensor.numel() and tensor.untyped_storage().data_ptr() == output_storage
        and not (draw is not None and tensor is prior and tensor.data_ptr() == output.data_ptr())
        for tensor in tensors[:-1]
    ):
        raise ValueError("Fused MXFP4 dW output must use fresh storage.")

    capability = _torch.cuda.get_device_capability(x.device)
    if capability < (8, 0):
        raise RuntimeError("Fused MXFP4 dW Triton kernel requires CUDA SM80 or newer.")

    prior_ptr = x if prior is None else prior
    _mxfp4_dw_fused_k1_kernel[
        (_triton.cdiv(output_width, _FUSED_OUTPUT_ROWS), input_width // _ROW_WIDTH)
    ](
        x,
        dy,
        0 if selected_id is None else selected_id,
        scale_lut,
        random,
        *((draw.offset, draw.microbatch, *draw.key) if draw is not None else (0, 0, 0, 0)),
        prior_ptr,
        output,
        O=output_width,
        I=input_width,
        HAS_ROW=has_row,
        PHILOX=draw is not None,
        HAS_PRIOR=prior is not None,
        BM=_FUSED_OUTPUT_ROWS,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def mxfp4_dw_fused_block_epilogue(
    x: torch.Tensor,
    dy: torch.Tensor,
    scale_lut: torch.Tensor,
    random: torch.Tensor | PhiloxDraw,
    prior: torch.Tensor | None,
    output: torch.Tensor,
) -> torch.Tensor:
    """Fuse an exact-admitted multirow BF16 dW GEMM with MXFP4 accumulation.

    ``x`` and ``dy`` are the already-selected saved operands with shapes
    ``[K, I]`` and ``[K, O]``, where ``2 <= K <= 256``. Their caller must
    certify that all nonzero BF16 feature exponents are in ``[-30, 30]`` and
    that the common-lattice integer bound keeps every FP32 partial sum exact.
    This proof is required because a different GEMM reduction tree is only
    equivalent to the reference when every partial sum is exact.

    ``scale_lut`` is the canonical device FP32 table of length 32768 indexed
    by unsigned BF16 magnitude bits. Explicit RNG tensors and ``prior`` are flat
    expert-local ``[O*I]`` slices, and ``output`` is a fresh contiguous
    ``[O, I]`` FP32 result. ``I`` must be divisible by 32 so each output row
    aligns with the canonical flat MXFP4 scale and RNG groups. Selection,
    numerical admission, and random-stream ownership remain with the caller.
    """
    if _torch is None or _triton is None:
        _runtime()
        raise AssertionError("unreachable")

    draw = random if isinstance(random, PhiloxDraw) else None
    if draw is not None:
        random = scale_lut
    if not all(_torch.is_tensor(value) for value in (x, dy, scale_lut, random, output)):
        raise TypeError("Fused MXFP4 dW operands, LUT, RNG, and output must be tensors.")
    if prior is not None and not _torch.is_tensor(prior):
        raise TypeError("Fused MXFP4 dW prior must be a tensor or None.")
    if x.ndim != 2 or dy.ndim != 2:
        raise ValueError("Fused MXFP4 dW operands must have shapes [K, I] and [K, O].")
    reduction_rows, input_width = x.shape
    dy_rows, output_width = dy.shape
    if not 2 <= reduction_rows <= 256 or dy_rows != reduction_rows:
        raise ValueError("Fused MXFP4 dW requires matching 2 <= K <= 256 operands.")
    if input_width < 1 or input_width % _ROW_WIDTH != 0 or output_width < 1:
        raise ValueError("Fused MXFP4 dW requires I divisible by 32 and O positive.")

    numel = output_width * input_width
    if tuple(scale_lut.shape) != (_BF16_MAGNITUDE_LUT_SIZE,):
        raise ValueError("Fused MXFP4 scale LUT must have 32768 entries.")
    if (draw is None and tuple(random.shape) != (numel,)) or tuple(output.shape) != (output_width, input_width):
        raise ValueError("Fused MXFP4 RNG and output must match the expert-local [O, I] bank.")
    if prior is not None and tuple(prior.shape) != (numel,):
        raise ValueError("Fused MXFP4 prior must be a flat expert-local [O*I] slice.")

    tensors = (
        (x, dy, scale_lut, random, output)
        if prior is None
        else (x, dy, scale_lut, random, prior, output)
    )
    if (
        x.dtype != _torch.bfloat16
        or dy.dtype != _torch.bfloat16
        or scale_lut.dtype != _torch.float32
        or random.dtype != _torch.float32
    ):
        raise TypeError("Fused MXFP4 dW requires BF16 operands and FP32 LUT/RNG.")
    if output.dtype != _torch.float32 or (prior is not None and prior.dtype != _torch.float32):
        raise TypeError("Fused MXFP4 dW prior and output must use FP32.")
    if any(tensor.device != x.device for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must share one CUDA device.")
    if x.device.type != "cuda":
        raise ValueError("Fused MXFP4 dW Triton kernel requires CUDA tensors.")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must be contiguous.")
    if any(tensor.requires_grad for tensor in tensors):
        raise ValueError("Fused MXFP4 dW tensors must not require gradients.")
    output_storage = output.untyped_storage().data_ptr()
    if any(
        tensor.numel() and tensor.untyped_storage().data_ptr() == output_storage
        and not (draw is not None and tensor is prior and tensor.data_ptr() == output.data_ptr())
        for tensor in tensors[:-1]
    ):
        raise ValueError("Fused MXFP4 dW output must use fresh storage.")

    capability = _torch.cuda.get_device_capability(x.device)
    if capability < (8, 0):
        raise RuntimeError("Fused MXFP4 dW Triton kernel requires CUDA SM80 or newer.")

    prior_ptr = x if prior is None else prior
    _mxfp4_dw_fused_block_kernel[
        (
            _triton.cdiv(output_width, _FUSED_DW_OUTPUT_ROWS),
            input_width // _ROW_WIDTH,
        )
    ](
        x,
        dy,
        scale_lut,
        random,
        *((draw.offset, draw.microbatch, *draw.key) if draw is not None else (0, 0, 0, 0)),
        prior_ptr,
        output,
        K=reduction_rows,
        O=output_width,
        I=input_width,
        PHILOX=draw is not None,
        HAS_PRIOR=prior is not None,
        BM=_FUSED_DW_OUTPUT_ROWS,
        BN=_ROW_WIDTH,
        BK=_FUSED_DW_REDUCTION_ROWS,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


__all__ = [
    "mxfp4_gradient_epilogue",
    "mxfp4_dw_fused_k1_epilogue",
    "mxfp4_dw_fused_block_epilogue",
]
