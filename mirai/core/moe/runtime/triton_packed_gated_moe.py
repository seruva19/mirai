"""Packed NVFP4 gated activation producer for CUDA SM120.

Each call consumes one expert's already-gathered rows and separate packed gate
and up projections. The producer quantizes activations with Mirai's canonical
NVFP4 preparation and applies independent gate/up global scales. The default
fused strategy activates both accumulators in the CTA; the explicit PDL strategy
stages the FP32 projections and activates them in a same-stream consumer.

This is an inference-only numeric contract for one expert at a time. Routing,
expert scoring, and output scatter remain with the caller. Rows must be gathered
in the order expected by the caller, and the returned rows preserve that order.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton as _triton
    import triton.language as _tl
    from triton.backends.nvidia.compiler import CUDAOptions as _CudaOptions
except (ImportError, OSError):  # pragma: no cover - optional runtime dependency
    _triton = _tl = _CudaOptions = None

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    quantize_microscaling,
    validate_microscaling_payload,
)


_SUPPORTED_COMPUTE_CAPABILITY = (12, 0)
_SUPPORTED_ACTIVATIONS = frozenset({"silu", "swiglu7"})
_BLOCK_M = 32
_BLOCK_N = 32
_BLOCK_K_PACKED = 32
_PACKED_PDL_STAGING_LIMIT_BYTES = 128 * 1024 * 1024


def _has_pdl_api() -> bool:
    if _triton is None or _tl is None or _CudaOptions is None:
        return False
    cuda_language = getattr(getattr(_tl, "extra", None), "cuda", None)
    options = getattr(_CudaOptions, "__dataclass_fields__", {})
    return (
        callable(getattr(cuda_language, "gdc_launch_dependents", None))
        and callable(getattr(cuda_language, "gdc_wait", None))
        and "launch_pdl" in options
    )


@dataclass(frozen=True)
class NVFP4ProjectionPayload:
    """One frozen expert projection in canonical microscaling storage.

    ``codes`` and ``scales`` may use the flat shapes emitted by
    :func:`quantize_microscaling` (``[blocks, 8]`` and ``[blocks]``) or their
    row-major views (``[out, in/2]`` and ``[out, in/16]``). ``meta.shape`` is
    the logical ``[out, in]`` shape; ``global_scale`` is one scalar for this
    projection and expert.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    meta: MicroscalingMeta

    def validate(self, *, device: torch.device, output_width: int, input_width: int) -> None:
        if (tuple(self.codes.shape) == (output_width, input_width // 2)
                and tuple(self.scales.shape) == (output_width, input_width // 16)):
            codes = self.codes.reshape(-1, 8)
            scales = self.scales.reshape(-1)
        else:
            codes, scales = self.codes, self.scales
        validate_microscaling_payload(codes, scales, self.global_scale, self.meta)
        if self.meta.format != "nvfp4" or self.meta.block_size != 16 or self.meta.padding:
            raise ValueError("packed gated projections require unpadded NVFP4 metadata")
        if tuple(self.meta.shape) != (output_width, input_width):
            raise ValueError("packed gated projection metadata must match its logical [out, in] shape")
        if self.codes.device != device or self.scales.device != device or self.global_scale.device != device:
            raise ValueError("packed gated projection payloads must be on the row device")
        if self.global_scale.dtype != torch.float32 or self.global_scale.ndim != 0:
            raise ValueError("packed gated projection global scale must be one FP32 scalar")
        if not self.codes.is_contiguous() or not self.scales.is_contiguous():
            raise ValueError("packed gated projection payloads must be contiguous")


if _triton is not None and _tl is not None:

    @_triton.jit
    def _packed_nvfp4_project_gate_up(
        x_codes_ptr,
        x_scales_ptr,
        x_global_ptr,
        gate_codes_ptr,
        gate_scales_ptr,
        gate_global_ptr,
        up_codes_ptr,
        up_scales_ptr,
        up_global_ptr,
        rows,
        cols,
        M,
        N,
        K_PACKED,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        BLOCK_K_PACKED: _tl.constexpr,
    ):
        k = _tl.arange(0, BLOCK_K_PACKED)
        scale_k = _tl.arange(0, BLOCK_K_PACKED // 8)
        acc_gate = _tl.zeros((BLOCK_M, BLOCK_N), dtype=_tl.float32)
        acc_up = _tl.zeros((BLOCK_M, BLOCK_N), dtype=_tl.float32)

        for k_start in range(0, K_PACKED, BLOCK_K_PACKED):
            k_offsets = k_start + k
            scale_offsets = k_start // 8 + scale_k
            x_mask = (rows[:, None] < M) & (k_offsets[None, :] < K_PACKED)
            left_codes = _tl.load(
                x_codes_ptr + rows[:, None] * K_PACKED + k_offsets[None, :],
                mask=x_mask,
                other=0,
            )
            left_scales = _tl.load(
                x_scales_ptr + rows[:, None] * (K_PACKED // 8) + scale_offsets[None, :],
                mask=(rows[:, None] < M) & (scale_offsets[None, :] < K_PACKED // 8),
                other=0,
            ).to(_tl.float8e4nv, bitcast=True)

            right_mask = (cols[None, :] < N) & (k_offsets[:, None] < K_PACKED)
            gate_codes = _tl.load(
                gate_codes_ptr + cols[None, :] * K_PACKED + k_offsets[:, None],
                mask=right_mask,
                other=0,
            )
            up_codes = _tl.load(
                up_codes_ptr + cols[None, :] * K_PACKED + k_offsets[:, None],
                mask=right_mask,
                other=0,
            )
            right_scale_mask = (cols[:, None] < N) & (scale_offsets[None, :] < K_PACKED // 8)
            gate_scales = _tl.load(
                gate_scales_ptr + cols[:, None] * (K_PACKED // 8) + scale_offsets[None, :],
                mask=right_scale_mask,
                other=0,
            ).to(_tl.float8e4nv, bitcast=True)
            up_scales = _tl.load(
                up_scales_ptr + cols[:, None] * (K_PACKED // 8) + scale_offsets[None, :],
                mask=right_scale_mask,
                other=0,
            ).to(_tl.float8e4nv, bitcast=True)

            acc_gate = _tl.dot_scaled(
                left_codes, left_scales, "e2m1", gate_codes, gate_scales, "e2m1", acc=acc_gate
            )
            acc_up = _tl.dot_scaled(
                left_codes, left_scales, "e2m1", up_codes, up_scales, "e2m1", acc=acc_up
            )

        x_scale = _tl.load(x_global_ptr)
        gate = acc_gate * (x_scale * _tl.load(gate_global_ptr))
        up = acc_up * (x_scale * _tl.load(up_global_ptr))
        return gate, up


    @_triton.jit
    def _packed_nvfp4_activate(gate, up, ACTIVATION: _tl.constexpr):
        if ACTIVATION == "silu":
            activated = (gate / (1.0 + _tl.exp(-gate))) * up
        elif ACTIVATION == "swiglu7":
            gate = _tl.minimum(gate, 7.0, propagate_nan=_tl.PropagateNan.ALL)
            up = _tl.maximum(
                _tl.minimum(up, 7.0, propagate_nan=_tl.PropagateNan.ALL),
                -7.0,
                propagate_nan=_tl.PropagateNan.ALL,
            )
            sigmoid = 1.0 / (1.0 + _tl.exp(-1.702 * gate))
            activated = (gate * sigmoid) * (up + 1.0)
        else:
            _tl.static_assert(False, "unsupported packed NVFP4 gated activation")
        return activated

    @_triton.jit
    def _packed_nvfp4_gated_kernel(
        x_codes_ptr,
        x_scales_ptr,
        x_global_ptr,
        gate_codes_ptr,
        gate_scales_ptr,
        gate_global_ptr,
        up_codes_ptr,
        up_scales_ptr,
        up_global_ptr,
        output_ptr,
        M,
        N,
        K_PACKED,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        BLOCK_K_PACKED: _tl.constexpr,
        ACTIVATION: _tl.constexpr,
    ):
        rows = _tl.program_id(0) * BLOCK_M + _tl.arange(0, BLOCK_M)
        cols = _tl.program_id(1) * BLOCK_N + _tl.arange(0, BLOCK_N)
        gate, up = _packed_nvfp4_project_gate_up(
            x_codes_ptr,
            x_scales_ptr,
            x_global_ptr,
            gate_codes_ptr,
            gate_scales_ptr,
            gate_global_ptr,
            up_codes_ptr,
            up_scales_ptr,
            up_global_ptr,
            rows,
            cols,
            M,
            N,
            K_PACKED,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K_PACKED=BLOCK_K_PACKED,
        )
        activated = _packed_nvfp4_activate(gate, up, ACTIVATION)
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        _tl.store(output_ptr + rows[:, None] * N + cols[None, :], activated, mask=output_mask)


if _triton is not None and _tl is not None and _has_pdl_api():

    @_triton.jit
    def _packed_nvfp4_gated_pdl_producer(
        x_codes_ptr,
        x_scales_ptr,
        x_global_ptr,
        gate_codes_ptr,
        gate_scales_ptr,
        gate_global_ptr,
        up_codes_ptr,
        up_scales_ptr,
        up_global_ptr,
        gate_output_ptr,
        up_output_ptr,
        M,
        N,
        K_PACKED,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        BLOCK_K_PACKED: _tl.constexpr,
    ):
        rows = _tl.program_id(0) * BLOCK_M + _tl.arange(0, BLOCK_M)
        cols = _tl.program_id(1) * BLOCK_N + _tl.arange(0, BLOCK_N)
        gate, up = _packed_nvfp4_project_gate_up(
            x_codes_ptr,
            x_scales_ptr,
            x_global_ptr,
            gate_codes_ptr,
            gate_scales_ptr,
            gate_global_ptr,
            up_codes_ptr,
            up_scales_ptr,
            up_global_ptr,
            rows,
            cols,
            M,
            N,
            K_PACKED,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K_PACKED=BLOCK_K_PACKED,
        )
        _tl.extra.cuda.gdc_launch_dependents()
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        offsets = rows[:, None] * N + cols[None, :]
        _tl.store(gate_output_ptr + offsets, gate, mask=output_mask)
        _tl.store(up_output_ptr + offsets, up, mask=output_mask)


    @_triton.jit
    def _packed_nvfp4_gated_pdl_consumer(
        gate_ptr,
        up_ptr,
        output_ptr,
        M,
        N,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        ACTIVATION: _tl.constexpr,
    ):
        rows = _tl.program_id(0) * BLOCK_M + _tl.arange(0, BLOCK_M)
        cols = _tl.program_id(1) * BLOCK_N + _tl.arange(0, BLOCK_N)
        offsets = rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < N)

        _tl.extra.cuda.gdc_wait()
        gate = _tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        up = _tl.load(up_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        activated = _packed_nvfp4_activate(gate, up, ACTIVATION)
        _tl.store(output_ptr + offsets, activated, mask=mask)


class TritonPackedNVFP4GatedKernel:
    """SM120 packed NVFP4 gate/up projection with fused or PDL activation."""

    def __init__(self, activation: str, *, strategy: str = "fused") -> None:
        normalized = str(activation).strip().lower()
        if normalized not in _SUPPORTED_ACTIVATIONS:
            raise ValueError("packed NVFP4 gated producer supports silu and swiglu7 only")
        normalized_strategy = str(strategy).strip().lower()
        if normalized_strategy not in {"fused", "pdl"}:
            raise ValueError("packed NVFP4 gated strategy must be fused or pdl")
        self.activation = normalized
        self.strategy = normalized_strategy

    @staticmethod
    def check_available(*, strategy: str = "fused") -> None:
        if (
            _triton is None
            or _tl is None
            or not callable(getattr(_tl, "dot_scaled", None))
            or not hasattr(_tl, "float8e4nv")
        ):
            raise RuntimeError("packed NVFP4 gated execution requires Triton dot_scaled and E4M3 scale support")
        if strategy == "pdl" and not _has_pdl_api():
            raise RuntimeError(
                "packed NVFP4 PDL requires Triton GDC intrinsics and launch_pdl support"
            )

    def run(
        self,
        rows: torch.Tensor,
        gate: NVFP4ProjectionPayload,
        up: NVFP4ProjectionPayload,
    ) -> torch.Tensor:
        """Project one expert's rows through packed gate/up weights and activate."""
        self.check_available(strategy=self.strategy)
        if torch.is_grad_enabled() or rows.requires_grad:
            raise RuntimeError("packed NVFP4 gated execution is inference-only and requires gradients disabled")
        if (
            rows.ndim != 2
            or rows.shape[0] <= 0
            or rows.shape[1] <= 0
            or rows.dtype != torch.bfloat16
            or not rows.is_cuda
        ):
            raise ValueError("packed NVFP4 gated execution requires nonempty CUDA BF16 rows")
        if not rows.is_contiguous():
            raise ValueError("packed NVFP4 gated execution requires contiguous rows")
        m, k = map(int, rows.shape)
        if k % 32:
            raise ValueError("packed NVFP4 gated input width must be divisible by 32")
        n = int(gate.meta.shape[0])
        if n <= 0 or tuple(up.meta.shape) != (n, k):
            raise ValueError("packed NVFP4 gate and up projection shapes must match [N, K]")
        gate.validate(device=rows.device, output_width=n, input_width=k)
        up.validate(device=rows.device, output_width=n, input_width=k)
        if any(tensor.requires_grad for tensor in (gate.codes, gate.scales, gate.global_scale, up.codes, up.scales, up.global_scale)):
            raise RuntimeError("packed NVFP4 gate/up payloads must be frozen")
        if torch.cuda.current_device() != rows.device.index:
            raise RuntimeError("packed NVFP4 gated execution requires the row device to be current")
        if tuple(torch.cuda.get_device_capability(rows.device)) != _SUPPORTED_COMPUTE_CAPABILITY:
            raise RuntimeError("packed NVFP4 gated execution requires CUDA SM120")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("packed NVFP4 gated execution does not support CUDA autocast")
        with torch.cuda.device(rows.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("packed NVFP4 gated execution does not support CUDA graph capture")

        if self.strategy == "pdl" and 8 * m * n > _PACKED_PDL_STAGING_LIMIT_BYTES:
            raise ValueError("packed NVFP4 PDL gate/up staging exceeds 128 MiB for one expert")

        x_codes, x_scales, x_global, x_meta = quantize_microscaling("nvfp4", rows)
        if x_meta.padding or tuple(x_meta.shape) != (m, k):
            raise RuntimeError("canonical NVFP4 activation quantization produced unexpected metadata")
        gate_alpha = x_global * gate.global_scale
        up_alpha = x_global * up.global_scale
        if not bool(torch.isfinite(gate_alpha).item()) or not bool((gate_alpha > 0).item()):
            raise ValueError("packed NVFP4 gate activation/global scale product must be finite and positive")
        if not bool(torch.isfinite(up_alpha).item()) or not bool((up_alpha > 0).item()):
            raise ValueError("packed NVFP4 up activation/global scale product must be finite and positive")

        packed_k = k // 2
        if any(size >= 2**31 for size in (m * packed_k, n * packed_k, m * n)):
            raise ValueError("packed NVFP4 gated tensor indices must fit signed 32-bit offsets")
        grid = (_triton.cdiv(m, _BLOCK_M), _triton.cdiv(n, _BLOCK_N))
        if grid[1] > 65535:
            raise ValueError("packed NVFP4 gated N grid exceeds the CUDA Y-axis limit")

        output = torch.empty((m, n), dtype=rows.dtype, device=rows.device)
        packed_args = (
            x_codes.view(m, packed_k),
            x_scales.view(m, k // 16),
            x_global,
            gate.codes.view(n, packed_k),
            gate.scales.view(n, k // 16),
            gate.global_scale,
            up.codes.view(n, packed_k),
            up.scales.view(n, k // 16),
            up.global_scale,
        )
        if self.strategy == "pdl":
            gate_projection = torch.empty((m, n), dtype=torch.float32, device=rows.device)
            up_projection = torch.empty_like(gate_projection)
            _packed_nvfp4_gated_pdl_producer[grid](
                *packed_args,
                gate_projection,
                up_projection,
                m,
                n,
                packed_k,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                BLOCK_K_PACKED=_BLOCK_K_PACKED,
                num_warps=4,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
            _packed_nvfp4_gated_pdl_consumer[grid](
                gate_projection,
                up_projection,
                output,
                m,
                n,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                ACTIVATION=self.activation,
                num_warps=4,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
        else:
            _packed_nvfp4_gated_kernel[grid](
                *packed_args,
                output,
                m,
                n,
                packed_k,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=_BLOCK_N,
                BLOCK_K_PACKED=_BLOCK_K_PACKED,
                ACTIVATION=self.activation,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return output


__all__ = ["NVFP4ProjectionPayload", "TritonPackedNVFP4GatedKernel"]
