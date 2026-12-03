"""Validation for caller-owned output tensors used by packed kernels."""

from __future__ import annotations

import torch


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = end = tensor.data_ptr()
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        delta = (size - 1) * stride * tensor.element_size()
        start += min(delta, 0)
        end += max(delta, 0)
    return start, end + tensor.element_size()


def validate_output_buffer(
    out: torch.Tensor, *, shape: tuple[int, ...], dtype: torch.dtype,
    device: torch.device, inputs: tuple[torch.Tensor, ...],
) -> None:
    """Require a contiguous, disjoint destination without changing tensor data."""
    if (not isinstance(out, torch.Tensor) or out.shape != shape or out.dtype != dtype
            or out.device != device or not out.is_contiguous() or out.requires_grad):
        raise ValueError("Output buffer must have the expected shape, dtype, device and contiguous layout.")
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in inputs):
        raise ValueError("Caller-owned output buffers require no-grad execution.")
    if not out.numel():
        return
    begin, end = _byte_span(out)
    for tensor in inputs:
        if tensor.device != device or not tensor.numel():
            continue
        other_begin, other_end = _byte_span(tensor)
        if begin < other_end and other_begin < end:
            raise ValueError("Output buffer must not overlap any input tensor.")
