"""cuDNN Frontend grouped GEMM/GLU producers.

Contract: https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/docs/operations/gemm_fusions/grouped_gemm_glu.md
The epilogue consumes FP32 accumulators before BF16 conversion. A separate
BF16 linear followed by a gated activation rounds its projections first, so the
two routes are numerically comparable but not bit-identical.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from importlib import metadata

import torch

from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling
from mirai.core.moe.runtime.fused_gated_moe import GatedKernelCapabilities, GatedKernelMode


class CudnnBf16GatedKernel:
    """Produce gated activations on the current CUDA stream, without autograd."""

    capabilities = GatedKernelCapabilities(
        modes=frozenset({GatedKernelMode.FUSED}),
        activations=frozenset({"silu", "swiglu7"}),
        supports_backward=False,
        supports_mask=False,
        supports_ragged=False,
        supported_compute_capabilities=frozenset({(10, 0), (10, 3)}),
    )

    def __init__(self, activation: str) -> None:
        if activation not in self.capabilities.activations:
            raise ValueError("cuDNN gated producer supports silu and swiglu7 only")
        self.activation = activation
        self._provider = None

    def check_available(self) -> None:
        if self._provider is not None:
            return
        try:
            version = metadata.version("nvidia-cudnn-frontend")
            if version != "1.33.0":
                raise RuntimeError(f"cuDNN gated producer requires nvidia-cudnn-frontend==1.33.0, got {version}")
            wrapper = getattr(importlib.import_module("cudnn"), "grouped_gemm_glu_wrapper_sm100")
            cuda = importlib.import_module("cuda.bindings.driver")
        except (ImportError, AttributeError, metadata.PackageNotFoundError) as exc:
            raise RuntimeError("cuDNN gated producer requires nvidia-cudnn-frontend[cutedsl]==1.33.0") from exc
        if not callable(wrapper) or not getattr(wrapper, "supports_bf16_canonical_layouts", False):
            raise RuntimeError("cuDNN Frontend lacks canonical BF16 grouped GEMM GLU support")
        self._provider = (wrapper, cuda)

    def run(
        self, *, mode: GatedKernelMode, pdl: bool, rows: torch.Tensor,
        gate_weight: torch.Tensor, up_weight: torch.Tensor,
    ) -> torch.Tensor:
        if mode is not GatedKernelMode.FUSED or pdl:
            raise RuntimeError("cuDNN gated producer supports fused execution without PDL only")
        if torch.is_grad_enabled():
            raise RuntimeError("cuDNN gated producer requires torch.no_grad() or inference_mode()")
        if rows.device.type != "cuda" or rows.dtype != torch.bfloat16 or rows.ndim != 2:
            raise ValueError("cuDNN gated producer requires a CUDA BF16 row matrix")
        if tuple(torch.cuda.get_device_capability(rows.device)) not in self.capabilities.supported_compute_capabilities:
            raise RuntimeError("cuDNN gated producer requires SM100 or SM103")
        if torch.cuda.current_device() != rows.device.index:
            raise RuntimeError("cuDNN gated producer requires the input device to be current")
        if (gate_weight.ndim != 2 or gate_weight.shape != up_weight.shape
                or gate_weight.shape[1] != rows.shape[1] or gate_weight.shape[0] <= 0
                or gate_weight.shape[0] % 32 or rows.shape[1] <= 0 or rows.shape[1] % 8
                or gate_weight.dtype != torch.bfloat16 or up_weight.dtype != torch.bfloat16
                or gate_weight.device != rows.device or up_weight.device != rows.device):
            raise ValueError("cuDNN gated weights must be CUDA BF16 [width, K], with width divisible by 32 and K by 8")
        if rows.shape[0] <= 0 or rows.shape[0] > (2**31 - 1) - 255:
            raise ValueError("cuDNN gated producer needs a positive int32-addressable row count")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("cuDNN gated producer does not support CUDA autocast")
        with torch.cuda.device(rows.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("cuDNN gated producer does not support CUDA graph capture")
        self.check_available()
        wrapper, cuda = self._provider

        # Dense B uses [expert, N, K], with alternating gate/up blocks of 32.
        width, k = gate_weight.shape
        interleaved = torch.stack((gate_weight.reshape(-1, 32, k), up_weight.reshape(-1, 32, k)), dim=1)
        weights = interleaved.reshape(1, 2 * width, k).contiguous()
        padded_rows = ((rows.shape[0] + 255) // 256) * 256
        padded = torch.zeros((padded_rows, k), device=rows.device, dtype=torch.bfloat16)
        padded[:rows.shape[0]].copy_(rows)
        offsets = torch.tensor([padded_rows], device=rows.device, dtype=torch.int32)
        alpha = torch.ones((1,), device=rows.device, dtype=torch.float32)
        probability = torch.ones((padded_rows,), device=rows.device, dtype=torch.float32)
        stream = cuda.CUstream(torch.cuda.current_stream(rows.device).cuda_stream)
        result = wrapper(
            a_tensor=padded, sfa_tensor=None, padded_offsets=offsets, alpha_tensor=alpha,
            b_tensor=weights, sfb_tensor=None, prob_tensor=probability,
            acc_dtype=torch.float32, c_dtype=torch.bfloat16, d_dtype=torch.bfloat16,
            sf_vec_size=16, m_aligned=256, discrete_col_sfd=False,
            act_func="swiglu" if self.activation == "silu" else "geglu",
            linear_offset=0.0 if self.activation == "silu" else 1.0,
            use_dynamic_sched=False, current_stream=stream, generate_c=False,
        )
        c, hidden, d_col, amax, sfd_row, sfd_col = result
        if (c is not None or any(value is not None for value in (d_col, amax, sfd_row, sfd_col))
                or not isinstance(hidden, torch.Tensor) or hidden.shape != (padded_rows, width)
                or hidden.device != rows.device or hidden.dtype != torch.bfloat16):
            raise RuntimeError("cuDNN grouped GEMM GLU returned an unexpected BF16 result")
        return hidden[:rows.shape[0]]


@dataclass(frozen=True)
class CudnnFP4Activation:
    """Row-major packed activations and logical row/block scales."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor


def quantize_cudnn_fp4_activation(rows: torch.Tensor, quant_format: str) -> CudnnFP4Activation:
    """Quantize BF16 rows with the same flat E2M1 contract as frozen weights."""
    if quant_format not in {"mxfp4", "nvfp4"}:
        raise ValueError("cuDNN packed FP4 activation quantization requires MXFP4 or NVFP4")
    if rows.ndim != 2 or rows.dtype != torch.bfloat16 or rows.device.type != "cuda":
        raise ValueError("cuDNN packed FP4 activation quantization requires CUDA BF16 rows")
    width = int(rows.shape[1])
    if width <= 0 or width % 32:
        raise ValueError("cuDNN packed FP4 activation K must be positive and divisible by 32")
    block = 32 if quant_format == "mxfp4" else 16
    packed, scales, global_scale, meta = quantize_microscaling(
        quant_format, rows, nvfp4_scale_rule="standard"
    )
    if meta.padding or tuple(global_scale.shape) != ():
        raise RuntimeError("cuDNN packed FP4 activation quantization produced unexpected metadata")
    codes = packed.reshape(rows.shape[0], width // block, block // 2).reshape(rows.shape[0], width // 2).contiguous()
    logical_scales = scales.reshape(rows.shape[0], width // block).contiguous()
    return CudnnFP4Activation(codes, logical_scales, global_scale)


def pack_cudnn_scale_factors(scales: torch.Tensor, scale_dtype: torch.dtype) -> torch.Tensor:
    """Pack logical [rows, k-blocks] scales into cuDNN's physical 128x4 atom order.

    cuDNN v1.33.0 expects nested coordinates ``m = m2*128 + m1*32 + m0``
    and ``k = k1*4 + k0`` stored as ``[group, m2, k1, m0, m1, k0]``.
    Padding rows and K blocks carry zero scale bytes.
    """
    if scales.dtype != torch.uint8 or scales.ndim not in {2, 3} or not scales.is_contiguous():
        raise ValueError("cuDNN scale packing requires contiguous uint8 row/block scales")
    if scale_dtype not in {torch.float8_e8m0fnu, torch.float8_e4m3fn}:
        raise ValueError("cuDNN scale packing requires an FP8 scale dtype")
    logical = scales.unsqueeze(0) if scales.ndim == 2 else scales
    groups, rows, kblocks = map(int, logical.shape)
    if min(groups, rows, kblocks) <= 0:
        raise ValueError("cuDNN scale packing requires nonempty scales")
    padded_rows = ((rows + 127) // 128) * 128
    padded_blocks = ((kblocks + 3) // 4) * 4
    storage = torch.zeros((groups, padded_rows, padded_blocks), dtype=torch.uint8, device=scales.device)
    storage[:, :rows, :kblocks].copy_(logical)
    physical = (storage.view(groups, padded_rows // 128, 4, 32, padded_blocks // 4, 4)
                .permute(0, 1, 4, 3, 2, 5).contiguous())
    return physical.view(scale_dtype)


def interleave_cudnn_fp4_gate_up(
    gate_codes: torch.Tensor, up_codes: torch.Tensor,
    gate_scales: torch.Tensor, up_scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave separate gate/up rows as alternating 32-row blocks."""
    if (gate_codes.ndim != 2 or gate_codes.shape != up_codes.shape
            or gate_scales.ndim != 2 or gate_scales.shape != up_scales.shape
            or gate_codes.dtype != torch.uint8 or up_codes.dtype != torch.uint8
            or gate_scales.dtype != torch.uint8 or up_scales.dtype != torch.uint8):
        raise ValueError("cuDNN packed FP4 gate/up operands must be matching uint8 matrices")
    width, packed_k = map(int, gate_codes.shape)
    if width <= 0 or width % 32 or packed_k <= 0:
        raise ValueError("cuDNN packed FP4 width must be positive and divisible by 32")
    blocks = width // 32
    interleaved_codes = torch.stack(
        (gate_codes.reshape(blocks, 32, packed_k), up_codes.reshape(blocks, 32, packed_k)), dim=1
    ).reshape(2 * width, packed_k).contiguous()
    scale_blocks = int(gate_scales.shape[1])
    interleaved_scales = torch.stack(
        (gate_scales.reshape(blocks, 32, scale_blocks), up_scales.reshape(blocks, 32, scale_blocks)), dim=1
    ).reshape(2 * width, scale_blocks).contiguous()
    return interleaved_codes, interleaved_scales


def _require_16_byte_aligned(tensor: torch.Tensor, name: str) -> None:
    if tensor.data_ptr() % 16:
        raise ValueError(f"cuDNN packed FP4 requires 16-byte aligned {name}")


_FP4_STAGING_LIMIT_BYTES = 256 * 1024 * 1024
_INT32_MAX = 2**31 - 1


def cudnn_fp4_padded_ends(row_counts: tuple[int, ...]) -> tuple[int, ...]:
    """Return cuDNN's cumulative, 256-row aligned ends for nonempty groups."""
    if not row_counts or any(count <= 0 for count in row_counts):
        raise ValueError("cuDNN packed FP4 groups must have positive row counts")
    ends = []
    end = 0
    for count in row_counts:
        end += ((count + 255) // 256) * 256
        if end > _INT32_MAX:
            raise ValueError("cuDNN packed FP4 padded rows must fit in int32")
        ends.append(end)
    return tuple(ends)


def cudnn_fp4_staging_bytes(
    row_counts: tuple[int, ...], k: int, intermediate: int, block_size: int,
) -> int:
    """Bound the tensor payloads explicitly materialized for one grouped launch.

    This includes gathered BF16 rows, packed inputs, logical and physical scale
    copies, the wrapper's BF16 outputs, probability and interleave scratch.
    Allocator, quantizer and cuDNN-internal workspaces are outside this bound.
    """
    ends = cudnn_fp4_padded_ends(row_counts)
    if k <= 0 or k % 32 or intermediate <= 0 or intermediate % 32 or block_size not in {16, 32}:
        raise ValueError("cuDNN packed FP4 staging requires aligned positive dimensions")
    groups, total_m = len(row_counts), ends[-1]
    n = 2 * intermediate
    kblocks = k // block_size
    padded_kblocks = ((kblocks + 3) // 4) * 4
    padded_n = ((n + 127) // 128) * 128
    gathered_rows = sum(row_counts) * k * 2
    activation = total_m * (k // 2 + kblocks + 2 * padded_kblocks)
    weights = groups * (n * (k // 2 + kblocks) + 2 * padded_n * padded_kblocks)
    interleave_scratch = n * (k // 2 + kblocks)
    quantized_group = max(row_counts) * (k // 2 + kblocks)
    # The pinned FP4 wrapper allocates C, D, and D_col even with generate_c=False.
    result_and_control = total_m * (intermediate * 8 + 4) + groups * 32
    return gathered_rows + activation + weights + interleave_scratch + quantized_group + result_and_control


@dataclass(frozen=True)
class CudnnFP4Group:
    rows: torch.Tensor
    gate_codes: torch.Tensor
    up_codes: torch.Tensor
    gate_scales: torch.Tensor
    up_scales: torch.Tensor
    gate_global_scale: torch.Tensor | None = None
    up_global_scale: torch.Tensor | None = None


def cudnn_fp4_alphas(
    quant_format: str, activations: tuple[torch.Tensor, ...],
    gates: tuple[torch.Tensor | None, ...], ups: tuple[torch.Tensor | None, ...],
    *, device: torch.device,
) -> torch.Tensor:
    """Form the per-expert alpha without mixing NVFP4 matrix scales."""
    if not activations or len(activations) != len(gates) or len(gates) != len(ups):
        raise ValueError("cuDNN packed FP4 alpha requires one scale tuple per group")
    if quant_format == "mxfp4":
        return torch.ones((len(activations),), device=device, dtype=torch.float32)
    if quant_format != "nvfp4":
        raise ValueError("cuDNN packed FP4 alpha requires MXFP4 or NVFP4")
    products = []
    for activation, gate, up in zip(activations, gates, ups):
        if gate is None or up is None:
            raise ValueError("cuDNN packed NVFP4 requires gate/up global scales")
        if any(value.device != device or value.numel() != 1 for value in (activation, gate, up)):
            raise ValueError("cuDNN packed NVFP4 global scales must be scalars on the input device")
        if not torch.equal(gate.reshape(-1), up.reshape(-1)):
            raise RuntimeError("cuDNN packed NVFP4 requires identical gate/up global scales per expert")
        products.append(activation.reshape(()) * gate.reshape(()))
    alpha = torch.stack(products).to(torch.float32)
    if not bool((torch.isfinite(alpha) & (alpha > 0)).all().item()):
        raise ValueError("cuDNN packed NVFP4 activation/weight scale product must be finite and positive")
    return alpha


class CudnnPackedFP4GatedKernel:
    """Produce gated activations from packed FP4 operands for active experts."""

    def __init__(self, activation: str, quant_format: str) -> None:
        if activation not in {"silu", "swiglu7"}:
            raise ValueError("cuDNN packed FP4 producer supports silu and swiglu7 only")
        if quant_format not in {"mxfp4", "nvfp4"}:
            raise ValueError("cuDNN packed FP4 producer supports MXFP4 and NVFP4 only")
        self.activation = activation
        self.quant_format = quant_format
        self.block_size = 32 if quant_format == "mxfp4" else 16
        self.scale_dtype = torch.float8_e8m0fnu if quant_format == "mxfp4" else torch.float8_e4m3fn
        self._provider = None

    def check_available(self) -> None:
        if self._provider is not None:
            return
        try:
            version = metadata.version("nvidia-cudnn-frontend")
            if version != "1.33.0":
                raise RuntimeError(f"cuDNN packed FP4 producer requires nvidia-cudnn-frontend==1.33.0, got {version}")
            wrapper = getattr(importlib.import_module("cudnn"), "grouped_gemm_glu_wrapper_sm100")
            cuda = importlib.import_module("cuda.bindings.driver")
        except (ImportError, AttributeError, metadata.PackageNotFoundError) as exc:
            raise RuntimeError("cuDNN packed FP4 producer requires nvidia-cudnn-frontend[cutedsl]==1.33.0") from exc
        if not callable(wrapper) or not getattr(wrapper, "supports_canonical_layouts", False):
            raise RuntimeError("cuDNN Frontend lacks canonical packed grouped GEMM GLU support")
        self._provider = (wrapper, cuda)

    def run(
        self, *, rows: torch.Tensor,
        gate_codes: torch.Tensor, up_codes: torch.Tensor,
        gate_scales: torch.Tensor, up_scales: torch.Tensor,
        gate_global_scale: torch.Tensor | None = None,
        up_global_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        group = CudnnFP4Group(rows, gate_codes, up_codes, gate_scales, up_scales,
                              gate_global_scale, up_global_scale)
        return self.run_grouped(groups=(group,))[0]

    def run_grouped(self, *, groups: tuple[CudnnFP4Group, ...]) -> tuple[torch.Tensor, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError("cuDNN packed FP4 producer requires torch.no_grad() or inference_mode()")
        if not groups:
            raise ValueError("cuDNN packed FP4 producer requires nonempty groups")
        rows = groups[0].rows
        if rows.device.type != "cuda" or rows.dtype != torch.bfloat16 or rows.ndim != 2:
            raise ValueError("cuDNN packed FP4 producer requires a CUDA BF16 row matrix")
        if tuple(torch.cuda.get_device_capability(rows.device)) not in {(10, 0), (10, 3)}:
            raise RuntimeError("cuDNN packed FP4 producer requires SM100 or SM103")
        if torch.cuda.current_device() != rows.device.index:
            raise RuntimeError("cuDNN packed FP4 producer requires the input device to be current")
        width = int(rows.shape[1])
        if width <= 0 or width % 32:
            raise ValueError("cuDNN packed FP4 producer requires K divisible by 32")
        for group in groups:
            if (group.rows.device != rows.device or group.rows.dtype != torch.bfloat16
                    or group.rows.ndim != 2 or group.rows.shape[1] != width):
                raise ValueError("cuDNN packed FP4 groups must have matching CUDA BF16 row matrices")
        row_counts = tuple(int(group.rows.shape[0]) for group in groups)
        ends = cudnn_fp4_padded_ends(row_counts)
        if groups[0].gate_codes.ndim != 2:
            raise ValueError("cuDNN packed FP4 weight geometry does not match activation K")
        intermediate = int(groups[0].gate_codes.shape[0])
        if cudnn_fp4_staging_bytes(row_counts, width, intermediate, self.block_size) > _FP4_STAGING_LIMIT_BYTES:
            raise ValueError("cuDNN packed FP4 grouped staging exceeds 256 MiB")
        for group in groups:
            for tensor in (group.gate_codes, group.up_codes, group.gate_scales, group.up_scales):
                if tensor.device != rows.device:
                    raise ValueError("cuDNN packed FP4 operands must be resident on the input device")
            if (group.gate_codes.shape != (intermediate, width // 2)
                    or group.up_codes.shape != group.gate_codes.shape
                    or group.gate_scales.shape != (intermediate, width // self.block_size)
                    or group.up_scales.shape != group.gate_scales.shape
                    or any(tensor.dtype != torch.uint8 for tensor in
                           (group.gate_codes, group.up_codes, group.gate_scales, group.up_scales))):
                raise ValueError("cuDNN packed FP4 weight geometry does not match activation K")
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("cuDNN packed FP4 producer does not support CUDA autocast")
        with torch.cuda.device(rows.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("cuDNN packed FP4 producer does not support CUDA graph capture")
        self.check_available()
        wrapper, cuda = self._provider
        total_m = ends[-1]
        a_tensor = torch.zeros((total_m, width // 2), device=rows.device, dtype=torch.uint8)
        activation_scales = torch.zeros((total_m, width // self.block_size), device=rows.device, dtype=torch.uint8)
        b_tensor = torch.empty((len(groups), 2 * intermediate, width // 2), device=rows.device, dtype=torch.uint8)
        weight_scales = torch.empty((len(groups), 2 * intermediate, width // self.block_size),
                                    device=rows.device, dtype=torch.uint8)
        activation_globals = []
        starts = (0,) + ends[:-1]
        for index, (group, start, count) in enumerate(zip(groups, starts, row_counts)):
            activation = quantize_cudnn_fp4_activation(group.rows, self.quant_format)
            a_tensor[start:start + count].copy_(activation.codes)
            activation_scales[start:start + count].copy_(activation.scales)
            activation_globals.append(activation.global_scale)
            codes, scales = interleave_cudnn_fp4_gate_up(
                group.gate_codes, group.up_codes, group.gate_scales, group.up_scales
            )
            b_tensor[index].copy_(codes)
            weight_scales[index].copy_(scales)
            del activation, codes, scales
        alpha = cudnn_fp4_alphas(
            self.quant_format, tuple(activation_globals),
            tuple(group.gate_global_scale for group in groups),
            tuple(group.up_global_scale for group in groups), device=rows.device,
        )
        sfa_tensor = pack_cudnn_scale_factors(activation_scales, self.scale_dtype)
        sfb_tensor = pack_cudnn_scale_factors(weight_scales, self.scale_dtype)
        offsets = torch.tensor(ends, device=rows.device, dtype=torch.int32)
        probability = torch.ones((total_m,), device=rows.device, dtype=torch.float32)
        for tensor, name in ((a_tensor, "activation codes"), (sfa_tensor, "activation scales"),
                             (b_tensor, "weight codes"), (sfb_tensor, "weight scales")):
            _require_16_byte_aligned(tensor, name)
        stream = cuda.CUstream(torch.cuda.current_stream(rows.device).cuda_stream)
        result = wrapper(
            a_tensor=a_tensor, sfa_tensor=sfa_tensor, padded_offsets=offsets, alpha_tensor=alpha,
            b_tensor=b_tensor, sfb_tensor=sfb_tensor, prob_tensor=probability,
            norm_const_tensor=None, acc_dtype=torch.float32, c_dtype=torch.bfloat16,
            d_dtype=torch.bfloat16, sf_vec_size=self.block_size, m_aligned=256,
            discrete_col_sfd=False, act_func="swiglu" if self.activation == "silu" else "geglu",
            linear_offset=0.0 if self.activation == "silu" else 1.0,
            use_dynamic_sched=False, current_stream=stream, generate_c=False,
        )
        hidden = result["d_tensor"]
        if (not isinstance(hidden, torch.Tensor) or hidden.shape != (total_m, intermediate)
                or hidden.device != rows.device or hidden.dtype != torch.bfloat16):
            raise RuntimeError("cuDNN packed FP4 grouped GEMM GLU returned an unexpected result")
        return tuple(hidden[start:start + count] for start, count in zip(starts, row_counts))
