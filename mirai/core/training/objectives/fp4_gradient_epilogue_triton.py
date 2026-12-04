"""Bounded Triton MXFP4 gradient rounding and FP32 accumulation epilogue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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


if _triton is not None:

    @_triton.jit
    def _mxfp4_gradient_epilogue_kernel(
        rows_ptr,
        scale_ptr,
        random_ptr,
        prior_ptr,
        output_ptr,
        valid,
        HAS_PRIOR: _tl.constexpr,
        BLOCK: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = offsets < valid
        row = offsets // 32

        value = _tl.load(rows_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        row_scale = _tl.load(scale_ptr + row, mask=mask, other=1.0).to(_tl.float32)
        random = _tl.load(random_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)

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
        decoded = _tl.where(negative, -rounded_magnitude, rounded_magnitude) * row_scale
        if HAS_PRIOR:
            previous = _tl.load(prior_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
            decoded = previous + decoded
        _tl.store(output_ptr + offsets, decoded, mask=mask)


def mxfp4_gradient_epilogue(
    rows: torch.Tensor,
    scale: torch.Tensor,
    random: torch.Tensor,
    prior: torch.Tensor | None,
    *,
    valid: int,
) -> torch.Tensor:
    """Stochastically decode MXFP4 rows and optionally add prior FP32 values.

    ``rows`` and ``random`` contain complete row-major 32-element blocks;
    ``valid`` selects the output prefix for a ragged final block. ``scale``
    contains one positive, decoded E8M0 value per row. Input value checks and
    random-stream ownership remain with the caller.
    """
    if _torch is None or _triton is None:
        _runtime()
        raise AssertionError("unreachable")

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

    output = _torch.empty((valid,), dtype=_torch.float32, device=rows.device)
    prior_ptr = rows if prior is None else prior
    _mxfp4_gradient_epilogue_kernel[(_triton.cdiv(valid, _BLOCK),)](
        rows,
        scale,
        random,
        prior_ptr,
        output,
        valid,
        HAS_PRIOR=prior is not None,
        BLOCK=_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


__all__ = ["mxfp4_gradient_epilogue"]
