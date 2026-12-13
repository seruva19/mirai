"""Fused CUDA SwiGLU7 activation kernels for MAGI-2 expert execution."""

from __future__ import annotations

from typing import Any


def _runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        import triton
        import triton.language as tl
    except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - runtime gate
        raise RuntimeError(
            "MAGI-2 Triton SwiGLU7 execution requires the installed Triton runtime."
        ) from exc
    return torch, triton, tl


try:
    _torch, _triton, _tl = _runtime()
except RuntimeError:  # pragma: no cover - import remains usable for policy validation
    _torch = _triton = _tl = None


if _triton is not None:

    @_triton.jit
    def _swiglu7_forward_kernel(
        gate_ptr,
        up_ptr,
        output_ptr,
        elements,
        PAIR_WIDTH: _tl.constexpr,
        BLOCK: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = offsets < elements
        if PAIR_WIDTH:
            source = offsets.to(_tl.int64) + (offsets // PAIR_WIDTH).to(_tl.int64) * PAIR_WIDTH
        else:
            source = offsets
        gate = _tl.load(gate_ptr + source, mask=mask, other=0.0).to(_tl.float32)
        up = _tl.load(up_ptr + source, mask=mask, other=0.0).to(_tl.float32)
        gate = _tl.minimum(gate, 7.0)
        up = _tl.maximum(_tl.minimum(up, 7.0), -7.0)
        sigmoid = 1.0 / (1.0 + _tl.exp(-1.702 * gate))
        _tl.store(output_ptr + offsets, gate * sigmoid * (up + 1.0), mask=mask)


    @_triton.jit
    def _swiglu7_backward_kernel(
        gate_ptr,
        up_ptr,
        grad_output_ptr,
        grad_gate_ptr,
        grad_up_ptr,
        elements,
        PAIR_WIDTH: _tl.constexpr,
        PAIRED_INPUT: _tl.constexpr,
        PAIRED_OUTPUT: _tl.constexpr,
        BLOCK: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = offsets < elements
        if PAIR_WIDTH:
            paired = offsets.to(_tl.int64) + (offsets // PAIR_WIDTH).to(_tl.int64) * PAIR_WIDTH
        else:
            paired = offsets
        source = paired if PAIRED_INPUT else offsets
        target = paired if PAIRED_OUTPUT else offsets
        raw_gate = _tl.load(gate_ptr + source, mask=mask, other=0.0).to(_tl.float32)
        raw_up = _tl.load(up_ptr + source, mask=mask, other=0.0).to(_tl.float32)
        grad_output = _tl.load(
            grad_output_ptr + offsets, mask=mask, other=0.0
        ).to(_tl.float32)
        gate = _tl.minimum(raw_gate, 7.0)
        up = _tl.maximum(_tl.minimum(raw_up, 7.0), -7.0)
        sigmoid = 1.0 / (1.0 + _tl.exp(-1.702 * gate))
        activated_gate = gate * sigmoid
        gate_derivative = sigmoid + 1.702 * gate * sigmoid * (1.0 - sigmoid)
        gate_derivative = _tl.where(raw_gate <= 7.0, gate_derivative, 0.0)
        up_derivative = (raw_up >= -7.0) & (raw_up <= 7.0)
        _tl.store(
            grad_gate_ptr + target,
            grad_output * gate_derivative * (up + 1.0),
            mask=mask,
        )
        _tl.store(
            grad_up_ptr + target,
            grad_output * activated_gate * up_derivative,
            mask=mask,
        )


    @_triton.jit
    def _project_pair_kernel(
        x, weights, ends, grad, output, M, K: _tl.constexpr, N: _tl.constexpr,
        GROUPS: _tl.constexpr, STEPS: _tl.constexpr, BACKWARD: _tl.constexpr,
        BM: _tl.constexpr, BN: _tl.constexpr, BK: _tl.constexpr,
    ):
        # Prefix floor(end / BM) + group + 1 reserves at least ceil(count / BM)
        # tiles per group, including tails, without a host read of the offsets.
        tile = _tl.program_id(0)
        low = 0
        high = GROUPS - 1
        for _ in _tl.static_range(STEPS):
            mid = (low + high) // 2
            before = tile < _tl.load(ends + mid) // BM + mid + 1
            high = _tl.where(before, mid, high)
            low = _tl.where(before, low, mid + 1)
        group = low.to(_tl.int64)
        start = _tl.load(ends + group - 1, mask=group > 0, other=0).to(_tl.int64)
        stop = _tl.minimum(_tl.load(ends + group), M)
        first = start + (tile - start // BM - group) * BM
        if first >= 0 and first < stop:
            rows = first + _tl.arange(0, BM)
            cols = _tl.program_id(1) * BN + _tl.arange(0, BN)
            a = _tl.zeros((BM, BN), _tl.float32)
            b = _tl.zeros((BM, BN), _tl.float32)
            for k in range(0, K, BK):
                ks = k + _tl.arange(0, BK)
                xv = _tl.load(x + rows[:, None] * K + ks[None, :],
                              mask=(rows[:, None] < stop) & (ks[None, :] < K), other=0.)
                ptr = weights + (group * K + ks[:, None]) * (2 * N) + cols[None, :]
                valid = (ks[:, None] < K) & (cols[None, :] < N)
                a = _tl.dot(xv, _tl.load(ptr, mask=valid, other=0.), a)
                b = _tl.dot(xv, _tl.load(ptr + N, mask=valid, other=0.), b)
            # Preserve the projection rounding boundary before FP32 clamping.
            raw_gate = a.to(x.dtype.element_ty).to(_tl.float32)
            raw_up = b.to(x.dtype.element_ty).to(_tl.float32)
            gate = _tl.minimum(raw_gate, 7.)
            up = _tl.maximum(_tl.minimum(raw_up, 7.), -7.)
            sigmoid = 1. / (1. + _tl.exp(-1.702 * gate))
            activated = gate * sigmoid
            mask = (rows[:, None] < stop) & (cols[None, :] < N)
            pos = rows[:, None] * N + cols[None, :]
            if BACKWARD:
                dy = _tl.load(grad + pos, mask=mask, other=0.).to(_tl.float32)
                derivative = sigmoid + 1.702 * gate * sigmoid * (1. - sigmoid)
                paired = output + rows[:, None] * (2 * N) + cols[None, :]
                _tl.store(paired, dy * _tl.where(raw_gate <= 7., derivative, 0.) * (up + 1.), mask=mask)
                _tl.store(paired + N, dy * activated * ((raw_up >= -7.) & (raw_up <= 7.)), mask=mask)
            else:
                _tl.store(output + pos, activated * (up + 1.), mask=mask)


def project_pair_swiglu7(rows, weight, ends, *, grad_hidden=None):
    """Frozen grouped [gate | up] projection, or its recomputed activation VJP."""
    if _triton is None:
        _runtime()
    if (_torch.is_grad_enabled() or not rows.is_cuda or rows.ndim != 2 or weight.ndim != 3
            or rows.dtype not in (_torch.float16, _torch.bfloat16) or weight.dtype != rows.dtype
            or weight.device != rows.device or weight.shape[1] != rows.shape[1] or weight.shape[2] % 2
            or min(weight.shape) <= 0 or ends.shape != (weight.shape[0],) or ends.device != rows.device
            or ends.dtype not in (_torch.int32, _torch.int64)):
        raise ValueError("Expected frozen CUDA gate/up weights, matching rows and cumulative group ends.")
    groups, k, twice_n = weight.shape
    m, n = rows.shape[0], twice_n // 2
    backward = grad_hidden is not None
    if backward and (grad_hidden.shape != (m, n) or grad_hidden.device != rows.device
                     or grad_hidden.dtype != rows.dtype):
        raise ValueError("Invalid grouped SwiGLU7 upstream gradient.")
    output = rows.new_empty((m, twice_n if backward else n))
    with _torch.cuda.device(rows.device):
        _torch._assert_async((ends[0] >= 0) & (ends[-1] == m) & (ends[1:] >= ends[:-1]).all(),
                             "Invalid grouped SwiGLU7 offsets.")
        if m:
            _project_pair_kernel[(m // 32 + groups, _triton.cdiv(n, 64))](
                rows.contiguous(), weight.contiguous(), ends.contiguous(),
                grad_hidden.contiguous() if backward else rows, output,
                m, k, n, groups, groups.bit_length(), backward, 32, 64, 32,
                num_warps=4, num_stages=3,
            )
    return output


def _paired_input(gate: Any, up: Any) -> bool:
    return gate.ndim == 2 and gate.stride() == up.stride() == (2 * gate.shape[1], 1)


def _validate(gate: Any, up: Any) -> None:
    if _torch is None or _triton is None:
        _runtime()
        raise AssertionError("unreachable")
    if gate.shape != up.shape:
        raise ValueError("MAGI-2 SwiGLU7 gate/up shapes must match.")
    if not gate.is_cuda or not up.is_cuda or gate.device != up.device:
        raise ValueError("MAGI-2 Triton SwiGLU7 requires CUDA tensors on one device.")
    if not _paired_input(gate, up) and (not gate.is_contiguous() or not up.is_contiguous()):
        raise ValueError("MAGI-2 Triton SwiGLU7 requires contiguous tensors.")


def triton_swiglu7(gate: Any, up: Any, *, output_dtype: Any, out: Any = None) -> Any:
    _validate(gate, up)
    if out is None:
        output = _torch.empty(gate.shape, dtype=output_dtype, device=gate.device)
    else:
        from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

        validate_output_buffer(out, shape=tuple(gate.shape), dtype=output_dtype, device=gate.device, inputs=(gate, up))
        output = out
    elements = int(gate.numel())
    if not elements:
        return output
    _swiglu7_forward_kernel[(_triton.cdiv(elements, 256),)](
        gate,
        up,
        output,
        elements=elements,
        PAIR_WIDTH=gate.shape[1] if _paired_input(gate, up) else 0,
        BLOCK=256,
        num_warps=4,
    )
    return output


def triton_swiglu7_backward(gate: Any, up: Any, grad_output: Any, *, paired_out: Any = None) -> tuple[Any, Any]:
    _validate(gate, up)
    paired_input = _paired_input(gate, up)
    if grad_output.shape != gate.shape or not grad_output.is_contiguous() or grad_output.device != gate.device:
        raise ValueError(
            "MAGI-2 Triton SwiGLU7 gradient must be contiguous and match gate/up shape and device."
        )
    width = 0
    if paired_out is None:
        grad_gate = _torch.empty_like(gate)
        grad_up = _torch.empty_like(up)
    else:
        from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

        if gate.ndim != 2 or gate.dtype != up.dtype or not gate.shape[1]:
            raise ValueError("Paired gradients require matrices of matching dtype and positive width.")
        width = gate.shape[1]
        validate_output_buffer(
            paired_out, shape=(gate.shape[0], 2 * width), dtype=gate.dtype, device=gate.device,
            inputs=(gate, up, grad_output),
        )
        grad_gate, grad_up = paired_out.chunk(2, dim=-1)
    elements = int(gate.numel())
    if not elements:
        return grad_gate, grad_up
    _swiglu7_backward_kernel[(_triton.cdiv(elements, 256),)](
        gate,
        up,
        grad_output,
        grad_gate,
        grad_up,
        elements=elements,
        PAIR_WIDTH=gate.shape[1] if paired_input else width,
        PAIRED_INPUT=paired_input,
        PAIRED_OUTPUT=paired_out is not None,
        BLOCK=256,
        num_warps=4,
    )
    return grad_gate, grad_up


__all__ = ["triton_swiglu7", "triton_swiglu7_backward"]
