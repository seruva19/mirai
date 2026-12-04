"""Opt-in Triton dependent-launch and native derivative path for gated experts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

try:
    import triton as _triton
    import triton.language as _tl
    from triton.backends.nvidia.compiler import CUDAOptions as _CudaOptions
except (ImportError, OSError):  # pragma: no cover - optional runtime dependency
    _triton = _tl = _CudaOptions = None

from mirai.core.moe.runtime.fused_gated_moe import (
    DenseGatedSource,
    GatedKernelCapabilities,
    GatedKernelMode,
    FrozenGatedSource,
    _validate,
    gated_activation,
    gated_moe_recompute,
    run_gated_kernel,
)


_SUPPORTED_COMPUTE_CAPABILITIES = frozenset({(9, 0), (10, 0), (12, 0)})
_SCRATCH_LIMIT_BYTES = 128 * 1024 * 1024
_MAX_ROWS_PER_LAUNCH = 256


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


if _has_pdl_api():

    @_triton.jit
    def _gated_projection_producer(
        rows_ptr,
        gate_weight_ptr,
        up_weight_ptr,
        gate_ptr,
        up_ptr,
        M,
        N,
        K,
        BM: _tl.constexpr,
        BN: _tl.constexpr,
        BK: _tl.constexpr,
    ):
        pid_m = _tl.program_id(0)
        pid_n = _tl.program_id(1)
        rows = pid_m * BM + _tl.arange(0, BM)
        cols = pid_n * BN + _tl.arange(0, BN)
        reduction = _tl.arange(0, BK)
        acc_gate = _tl.zeros((BM, BN), dtype=_tl.float32)
        acc_up = _tl.zeros((BM, BN), dtype=_tl.float32)

        for k_block in range(_tl.cdiv(K, BK)):
            inner = k_block * BK + reduction
            row_mask = rows[:, None] < M
            k_mask = inner[None, :] < K
            x = _tl.load(
                rows_ptr + rows[:, None] * K + inner[None, :],
                mask=row_mask & k_mask,
                other=0.0,
            )
            weight_mask = (cols[None, :] < N) & (inner[:, None] < K)
            gate_weight = _tl.load(
                gate_weight_ptr + cols[None, :] * K + inner[:, None],
                mask=weight_mask,
                other=0.0,
            )
            up_weight = _tl.load(
                up_weight_ptr + cols[None, :] * K + inner[:, None],
                mask=weight_mask,
                other=0.0,
            )
            acc_gate = _tl.dot(x, gate_weight, acc_gate)
            acc_up = _tl.dot(x, up_weight, acc_up)

        _tl.extra.cuda.gdc_launch_dependents()
        output_mask = (rows[:, None] < M) & (cols[None, :] < N)
        _tl.store(gate_ptr + rows[:, None] * N + cols[None, :], acc_gate, mask=output_mask)
        _tl.store(up_ptr + rows[:, None] * N + cols[None, :], acc_up, mask=output_mask)


    @_triton.jit
    def _gated_activation_consumer(
        gate_ptr,
        up_ptr,
        output_ptr,
        M,
        N,
        BM: _tl.constexpr,
        BN: _tl.constexpr,
        ACTIVATION: _tl.constexpr,
    ):
        rows = _tl.program_id(0) * BM + _tl.arange(0, BM)
        cols = _tl.program_id(1) * BN + _tl.arange(0, BN)
        offsets = rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        _tl.extra.cuda.gdc_wait()
        gate = _tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        up = _tl.load(up_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)

        if ACTIVATION == "swiglu7":
            gate = _tl.minimum(gate, 7.0, propagate_nan=_tl.PropagateNan.ALL)
            up = _tl.maximum(
                _tl.minimum(up, 7.0, propagate_nan=_tl.PropagateNan.ALL),
                -7.0,
                propagate_nan=_tl.PropagateNan.ALL,
            )
            sigmoid = 1.0 / (1.0 + _tl.exp(-1.702 * gate))
            activated = (gate * sigmoid) * (up + 1.0)
        elif ACTIVATION == "silu":
            silu = (gate / (1.0 + _tl.exp(-gate))).to(gate_ptr.dtype.element_ty).to(_tl.float32)
            activated = silu * up
        else:
            _tl.static_assert(False, "unsupported gated activation")

        _tl.store(output_ptr + offsets, activated, mask=mask)


    @_triton.jit
    def _gated_activation_derivative(
        gate_ptr,
        up_ptr,
        silu_ptr,
        grad_output_ptr,
        grad_gate_ptr,
        grad_up_ptr,
        elements,
        ACTIVATION: _tl.constexpr,
        BLOCK: _tl.constexpr,
    ):
        offsets = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        mask = offsets < elements
        raw_gate = _tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        raw_up = _tl.load(up_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
        grad_output = _tl.load(
            grad_output_ptr + offsets, mask=mask, other=0.0
        ).to(_tl.float32)

        if ACTIVATION == "swiglu7":
            gate = _tl.minimum(raw_gate, 7.0, propagate_nan=_tl.PropagateNan.ALL)
            up = _tl.maximum(
                _tl.minimum(raw_up, 7.0, propagate_nan=_tl.PropagateNan.ALL),
                -7.0,
                propagate_nan=_tl.PropagateNan.ALL,
            )
            sigmoid = 1.0 / (1.0 + _tl.exp(-1.702 * gate))
            activated_gate = gate * sigmoid
            gate_derivative = sigmoid + 1.702 * gate * sigmoid * (1.0 - sigmoid)
            # The reference clamp derivative is one at the inclusive upper edge.
            gate_derivative = _tl.where(raw_gate <= 7.0, gate_derivative, 0.0)
            up_derivative = (raw_up >= -7.0) & (raw_up <= 7.0)
            grad_gate = grad_output * gate_derivative * (up + 1.0)
            grad_up = grad_output * activated_gate * up_derivative
        elif ACTIVATION == "silu":
            sigmoid = 1.0 / (1.0 + _tl.exp(-raw_gate))
            silu = _tl.load(silu_ptr + offsets, mask=mask, other=0.0).to(_tl.float32)
            grad_silu = (grad_output * raw_up).to(gate_ptr.dtype.element_ty).to(_tl.float32)
            silu_derivative = sigmoid * (1.0 + raw_gate * (1.0 - sigmoid))
            grad_gate = grad_silu * silu_derivative
            grad_up = grad_output * silu
        else:
            _tl.static_assert(False, "unsupported gated activation derivative")

        _tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)
        _tl.store(grad_up_ptr + offsets, grad_up, mask=mask)


class TritonPDLGatedKernel:
    """Inference-only BF16 gate/up projection and activation with a real PDL edge."""

    capabilities = GatedKernelCapabilities(
        modes=frozenset({GatedKernelMode.SPLIT}),
        activations=frozenset({"silu", "swiglu7"}),
        supports_backward=False,
        supports_mask=False,
        supports_ragged=False,
        supported_compute_capabilities=_SUPPORTED_COMPUTE_CAPABILITIES,
        pdl_same_stream=True,
        pdl_producer_trigger=True,
        pdl_consumer_wait=True,
    )

    def __init__(self, activation: str) -> None:
        if activation not in self.capabilities.activations:
            raise ValueError("Triton PDL gated producer supports silu and swiglu7 only")
        self.activation = activation

    @staticmethod
    def check_available() -> None:
        if not _has_pdl_api():
            raise RuntimeError(
                "Triton PDL gated execution requires Triton with GDC intrinsics and launch_pdl support."
            )

    def run(
        self,
        *,
        mode: GatedKernelMode,
        pdl: bool,
        rows: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        if kwargs:
            raise TypeError("Triton PDL gated producer received unsupported arguments")
        if mode is not GatedKernelMode.SPLIT or not pdl:
            raise RuntimeError("Triton gated producer requires split execution with PDL enabled")
        self.check_available()
        if torch.is_grad_enabled():
            raise RuntimeError("Triton PDL gated producer requires torch.no_grad() or inference_mode()")
        if (rows.ndim != 2 or rows.shape[0] <= 0 or rows.shape[1] <= 0
                or rows.dtype != torch.bfloat16 or not rows.is_cuda):
            raise ValueError("Triton PDL gated producer requires a nonempty CUDA BF16 row matrix")
        if (gate_weight.ndim != 2 or gate_weight.shape != up_weight.shape
                or gate_weight.shape[0] <= 0 or gate_weight.shape[1] != rows.shape[1]
                or gate_weight.dtype != rows.dtype or up_weight.dtype != rows.dtype
                or gate_weight.device != rows.device or up_weight.device != rows.device):
            raise ValueError("Triton PDL gated weights must be matching CUDA BF16 [width, K] matrices")
        if not rows.is_contiguous() or not gate_weight.is_contiguous() or not up_weight.is_contiguous():
            raise ValueError("Triton PDL gated producer requires contiguous rows and weights")
        m, k = map(int, rows.shape)
        n = int(gate_weight.shape[0])
        if any(size >= 2**31 for size in (m * k, n * k, m * n)):
            raise ValueError("Triton PDL gated tensor indices must fit signed 32-bit offsets")
        if torch.cuda.current_device() != rows.device.index:
            raise RuntimeError("Triton PDL gated producer requires the input device to be current")
        if tuple(torch.cuda.get_device_capability(rows.device)) not in self.capabilities.supported_compute_capabilities:
            raise RuntimeError("Triton PDL gated producer requires a declared SM90+ architecture")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("Triton PDL gated producer does not support CUDA autocast")
        with torch.cuda.device(rows.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Triton PDL gated producer does not support CUDA graph capture")

        gate = torch.empty((m, n), dtype=rows.dtype, device=rows.device)
        up = torch.empty_like(gate)
        output = torch.empty_like(gate)
        block_m, block_n, block_k = 16, 64, 32
        grid = (_triton.cdiv(m, block_m), _triton.cdiv(n, block_n))
        if grid[1] > 65535:
            raise ValueError("Triton PDL gated producer N grid exceeds the CUDA Y-axis limit")
        _gated_projection_producer[grid](
            rows,
            gate_weight,
            up_weight,
            gate,
            up,
            m,
            n,
            k,
            BM=block_m,
            BN=block_n,
            BK=block_k,
            num_warps=4,
            launch_pdl=True,
        )
        _gated_activation_consumer[grid](
            gate,
            up,
            output,
            m,
            n,
            BM=block_m,
            BN=block_n,
            ACTIVATION=self.activation,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        return output


class _TritonGatedActivation(torch.autograd.Function):
    """Canonical BF16 activation forward with a native Triton derivative epilogue."""

    @staticmethod
    def forward(ctx, gate, up, activation, output_dtype):
        silu = F.silu(gate) if activation == "silu" else gate
        ctx.activation = activation
        ctx.save_for_backward(gate, up, silu)
        return gated_activation(gate, up, activation, output_dtype=output_dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gate, up, silu = ctx.saved_tensors
        if grad_output is None:
            return torch.zeros_like(gate), torch.zeros_like(up), None, None
        if grad_output.shape != gate.shape or grad_output.device != gate.device:
            raise ValueError("Triton gated activation gradient must match its BF16 gate/up inputs")
        if not grad_output.is_floating_point():
            raise ValueError("Triton gated activation gradient must be floating point")
        grad_gate = torch.empty_like(gate)
        grad_up = torch.empty_like(up)
        elements = int(gate.numel())
        _gated_activation_derivative[(_triton.cdiv(elements, 256),)](
            gate,
            up,
            silu,
            grad_output.contiguous(),
            grad_gate,
            grad_up,
            elements,
            ACTIVATION=ctx.activation,
            BLOCK=256,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return grad_gate, grad_up, None, None


def gated_activation_with_triton_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Use the reference BF16 forward and a native Triton gate/up derivative."""
    if activation not in {"silu", "swiglu7"}:
        raise ValueError("Triton gated activation backward supports silu and swiglu7 only")
    if gate.shape != up.shape or gate.device != up.device:
        raise ValueError("Triton gated activation gate/up tensors must match shape and device")
    if (gate.device.type != "cuda" or gate.dtype != torch.bfloat16
            or up.dtype != torch.bfloat16):
        raise ValueError("Triton gated activation backward requires CUDA BF16 gate/up tensors")
    if not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("Triton gated activation backward requires contiguous gate/up tensors")
    if output_dtype not in {None, torch.bfloat16}:
        raise ValueError("Triton gated activation backward preserves BF16 output rounding")
    if int(gate.numel()) >= 2**31:
        raise ValueError("Triton gated activation offsets must fit signed 32-bit indices")
    if not _has_pdl_api():
        raise RuntimeError("Triton gated activation backward requires the Triton PDL runtime")
    if torch.is_autocast_enabled("cuda"):
        raise RuntimeError("Triton gated activation backward does not support CUDA autocast")
    if not gate.numel():
        return gated_activation(gate, up, activation, output_dtype=output_dtype)
    return _TritonGatedActivation.apply(
        gate, up, activation, gate.dtype if output_dtype is None else output_dtype,
    )


def gated_moe_triton_pdl(
    tokens: torch.Tensor,
    scores: torch.Tensor,
    layout: Any,
    spec: Any,
    source: FrozenGatedSource | DenseGatedSource,
    *,
    mask: torch.Tensor | None = None,
    loras: tuple[Any | None, Any | None, Any | None] = (None, None, None),
    widths: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Run Triton PDL inference or frozen-generation recompute with native activation gradients."""
    if tokens.device.type != "cuda":
        raise RuntimeError("Triton PDL gated experts require CUDA tensors")
    if mask is not None:
        raise RuntimeError("Triton PDL gated experts do not support expert masks")
    training = torch.is_grad_enabled()
    if not training and any(lora is not None for lora in loras):
        raise RuntimeError("Triton PDL gated experts do not support expert LoRA")
    default_mask = torch.ones_like(scores, dtype=torch.bool)
    names, actual_widths, output_width = _validate(
        tokens, scores, layout, default_mask, spec, source, loras, widths
    )
    if len(set(actual_widths)) > 1:
        raise RuntimeError("Triton PDL gated experts do not support ragged intermediate widths")
    if tokens.dtype != torch.bfloat16:
        raise ValueError("Triton PDL gated experts require BF16 routed tokens")
    validate = getattr(source, "validate", None)
    if callable(validate):
        validate()
    payloads = source.packed_tensors() if hasattr(source, "packed_tensors") else source.weights
    if not payloads or any(tensor.requires_grad for tensor in payloads):
        raise RuntimeError("Triton PDL gated experts require frozen source weights")

    kernel = TritonPDLGatedKernel(spec.activation)
    if training:
        # Keep the PDL producer/consumer inference-only; replay packed bases for input grads.
        if isinstance(source, DenseGatedSource):
            raise RuntimeError("Triton PDL backward requires resident frozen packed expert storage")
        if any(tensor.device != tokens.device for tensor in payloads):
            raise RuntimeError("Triton PDL backward requires resident packed weights on the token device")
        if any(
            lora is not None and (lora.a.device != tokens.device or lora.b.device != tokens.device)
            for lora in loras
        ):
            raise RuntimeError("Triton PDL backward requires CUDA expert LoRA factors on the token device")
        if layout.token_count * layout.top_k * actual_widths[0] >= 2**31:
            raise ValueError("Triton PDL gated activation offsets must fit signed 32-bit indices")
        TritonPDLGatedKernel.check_available()
        if torch.cuda.current_device() != tokens.device.index:
            raise RuntimeError("Triton PDL gated backward requires the input device to be current")
        if tuple(torch.cuda.get_device_capability(tokens.device)) not in kernel.capabilities.supported_compute_capabilities:
            raise RuntimeError("Triton PDL gated backward requires a declared SM90+ architecture")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("Triton PDL gated backward does not support CUDA autocast")
        with torch.cuda.device(tokens.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Triton PDL gated backward does not support CUDA graph capture")
        return gated_moe_recompute(
            tokens, scores, layout, spec, source, mask=default_mask, loras=loras, widths=widths,
            _native_activation_backward=True,
        )

    TritonPDLGatedKernel.check_available()
    output = torch.zeros((layout.token_count, output_width), device=tokens.device, dtype=torch.float32)
    flat_mask = default_mask.reshape(-1)
    flat_scores = scores.reshape(-1)
    row_bytes = actual_widths[0] * 6
    if row_bytes > _SCRATCH_LIMIT_BYTES:
        raise ValueError("Triton PDL gated scratch exceeds 128 MiB for one routed row")
    rows_per_chunk = min(_MAX_ROWS_PER_LAUNCH, _SCRATCH_LIMIT_BYTES // row_bytes)

    start = 0
    for group, stop in enumerate(layout.boundaries.detach().cpu().tolist()):
        group_slots = layout.assignment_rows[start:stop].long()
        start = stop
        group_slots = group_slots[flat_mask.index_select(0, group_slots)]
        if not group_slots.numel():
            continue
        width = actual_widths[group]
        gate_weight = source.materialize(names[0], group, dtype=torch.bfloat16, device=tokens.device)
        up_weight = source.materialize(names[1], group, dtype=torch.bfloat16, device=tokens.device)
        down_weight = source.materialize(names[2], group, dtype=torch.bfloat16, device=tokens.device)
        for index, (weight, name) in enumerate(zip((gate_weight, up_weight, down_weight), names)):
            if weight.requires_grad or tuple(weight.shape) != source.projection_shape(name)[1:]:
                raise ValueError("materialized gated bases must be frozen and match their declared shape")
            if weight.dtype != torch.bfloat16 or weight.device != tokens.device:
                raise ValueError("Triton PDL gated bases must materialize as CUDA BF16 weights")
        gate_weight = gate_weight[:width].contiguous()
        up_weight = up_weight[:width].contiguous()
        down_weight = down_weight[:, :width].contiguous()

        for chunk_start in range(0, int(group_slots.numel()), rows_per_chunk):
            slots = group_slots[chunk_start:chunk_start + rows_per_chunk]
            token_ids = torch.div(slots, layout.top_k, rounding_mode="floor")
            rows = tokens.index_select(0, token_ids).contiguous()
            hidden = run_gated_kernel(
                kernel,
                mode=GatedKernelMode.SPLIT,
                activation=spec.activation,
                device=tokens.device,
                training=False,
                masked=False,
                ragged=False,
                pdl=True,
                rows=rows,
                gate_weight=gate_weight,
                up_weight=up_weight,
            )
            value = F.linear(hidden, down_weight)
            weighted = value.float() * flat_scores.index_select(0, slots).float().unsqueeze(1)
            output.index_add_(0, token_ids, weighted)
    return output.to(tokens.dtype)


__all__ = [
    "TritonPDLGatedKernel",
    "gated_activation_with_triton_backward",
    "gated_moe_triton_pdl",
]
