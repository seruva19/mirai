"""Opt-in split Triton producer/consumer path for gated expert projections."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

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


class TritonPDLGatedKernel:
    """BF16 split gate/up projection and activation with a real PDL edge."""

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
    """Run an opt-in inference-only routed gated MLP through Triton PDL."""
    if tokens.device.type != "cuda":
        raise RuntimeError("Triton PDL gated experts require CUDA tensors")
    if torch.is_grad_enabled():
        raise RuntimeError("Triton PDL gated experts require torch.no_grad() or inference_mode()")
    if mask is not None:
        raise RuntimeError("Triton PDL gated experts do not support expert masks")
    if any(lora is not None for lora in loras):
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


__all__ = ["TritonPDLGatedKernel", "gated_moe_triton_pdl"]
