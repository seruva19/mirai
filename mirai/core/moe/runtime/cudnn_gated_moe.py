"""cuDNN Frontend BF16 grouped GEMM/GLU producer for a single active expert.

Contract: https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/docs/operations/gemm_fusions/grouped_gemm_glu.md
The epilogue consumes FP32 accumulators before BF16 conversion. A separate
BF16 linear followed by a gated activation rounds its projections first, so the
two routes are numerically comparable but not bit-identical.
"""

from __future__ import annotations

import importlib
from importlib import metadata

import torch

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
