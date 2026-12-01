# SPDX-License-Identifier: Apache-2.0
"""Explicit FlashInfer 0.7.6 MXFP4 routed-expert execution boundary.

The upstream layouts and call contract are documented at
https://docs.flashinfer.ai/api/fused_moe.html. Weight codes remain unchanged;
the first projection is reordered from separate up/gate tensors to [up, gate].
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class FlashinferFusedMoeLoraBackendPolicy:
    enabled: bool = False

    def requests_runtime_behavior(self) -> bool:
        return self.enabled


@dataclass(frozen=True)
class MXFP4Projection:
    """Mirai E2M1 bytes and row-major UE8M0 scales for [E, N, K]."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scales: torch.Tensor
    shape: tuple[int, int, int]
    padding: int


@dataclass(frozen=True)
class FlashinferMXFP4Pack:
    """B12x operands; scale tensors have FlashInfer's strided 6-D MMA layout."""

    w1: torch.Tensor
    w1_scales: torch.Tensor
    w2: torch.Tensor
    w2_scales: torch.Tensor
    w1_alpha: torch.Tensor
    w2_alpha: torch.Tensor
    experts: int
    hidden: int
    intermediate: int


def _projection_view(projection: MXFP4Projection, device: torch.device):
    experts, rows, columns = projection.shape
    if min(experts, rows, columns) <= 0 or columns % 32 or projection.padding:
        raise ValueError("FlashInfer MXFP4 requires unpadded 32-element rows.")
    if any(t.device != device for t in (projection.codes, projection.scales, projection.global_scales)):
        raise ValueError("FlashInfer MXFP4 requires resident weights on the input device.")
    if projection.codes.dtype != torch.uint8 or projection.scales.dtype != torch.uint8:
        raise ValueError("FlashInfer MXFP4 requires uint8 E2M1 codes and UE8M0 scales.")
    if not projection.codes.is_contiguous() or not projection.scales.is_contiguous():
        raise ValueError("FlashInfer MXFP4 source buffers must be contiguous.")
    if tuple(projection.codes.shape) != (experts, rows * columns // 32, 16):
        raise ValueError("FlashInfer MXFP4 code storage disagrees with its shape.")
    if tuple(projection.scales.shape) != (experts, rows * columns // 32):
        raise ValueError("FlashInfer MXFP4 scale storage disagrees with its shape.")
    if tuple(projection.global_scales.shape) != (experts,):
        raise ValueError("FlashInfer MXFP4 global scale shape is invalid.")
    if not projection.global_scales.is_floating_point():
        raise ValueError("FlashInfer MXFP4 global scales must be floating point.")
    if not bool(torch.all(projection.global_scales == 1).item()):
        raise ValueError("FlashInfer MXFP4 requires unit global scales.")
    return (
        projection.codes.view(experts, rows, columns // 2),
        projection.scales.view(experts, rows, columns // 32),
    )


def prepare_mxfp4_pack(
    gate: MXFP4Projection,
    up: MXFP4Projection,
    down: MXFP4Projection,
    *,
    device: torch.device,
    convert_scales: Any,
) -> FlashinferMXFP4Pack:
    """Reorder stored codes and swizzle scales without requantizing weights."""
    if gate.shape != up.shape:
        raise ValueError("FlashInfer requires matching gate and up projection shapes.")
    experts, intermediate, hidden = gate.shape
    if down.shape != (experts, hidden, intermediate):
        raise ValueError("FlashInfer down projection shape does not match the MLP.")
    if hidden % 128 or intermediate % 32:
        raise ValueError("FlashInfer MXFP4 requires hidden % 128 == 0 and intermediate % 32 == 0.")
    gate_codes, gate_scales = _projection_view(gate, device)
    up_codes, up_scales = _projection_view(up, device)
    down_codes, down_scales = _projection_view(down, device)
    w1 = torch.cat((up_codes, gate_codes), dim=1).contiguous()
    w1_row_scales = torch.cat((up_scales, gate_scales), dim=1).contiguous()
    w1_scales = convert_scales(
        w1_row_scales, m=2 * intermediate, k=hidden,
        num_groups=experts, sf_vec_size=32,
    )
    w2_scales = convert_scales(
        down_scales, m=hidden, k=intermediate,
        num_groups=experts, sf_vec_size=32,
    )
    ones = torch.ones(experts, dtype=torch.float32, device=device)
    return FlashinferMXFP4Pack(
        w1, w1_scales, down_codes, w2_scales, ones, ones.clone(),
        experts, hidden, intermediate,
    )


def _flashinfer_api(device: torch.device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlashInfer B12x requires a CUDA SM120 or SM121 device.")
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability not in {(12, 0), (12, 1)}:
        raise RuntimeError("FlashInfer B12x requires CUDA SM120 or SM121.")
    try:
        flashinfer = importlib.import_module("flashinfer")
        version = str(getattr(flashinfer, "__version__", ""))
        if version.split("+")[0] != "0.7.6":
            raise RuntimeError(f"FlashInfer 0.7.6 is required; found {version or 'unknown'}.")
        fused = importlib.import_module("flashinfer.fused_moe")
        utils = importlib.import_module("flashinfer.cute_dsl.utils")
        wrapper = fused.B12xMoEWrapper
        convert = utils.convert_row_major_sf_to_mma_layout
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 B12x and its CuTe DSL dependencies are required.") from exc
    return wrapper, convert


def _source_projection(experts: Any, role: str) -> MXFP4Projection:
    key = experts.projection_for_role(role)
    meta = experts._microscaling_meta.get(key)
    shape = experts._microscaling_shapes.get(key)
    if (meta is None or shape is None or meta.format != "mxfp4" or meta.block_size != 32
            or tuple(meta.shape) != tuple(shape[1:])):
        raise RuntimeError("FlashInfer requires resident Mirai MXFP4 expert tensors.")
    try:
        return MXFP4Projection(
            getattr(experts, f"{key}_mx"),
            getattr(experts, f"{key}_mx_scale"),
            getattr(experts, f"{key}_mx_global"),
            tuple(shape),
            int(meta.padding),
        )
    except AttributeError as exc:
        raise RuntimeError("FlashInfer does not support streamed or missing expert buffers.") from exc


def _source_version(projections: tuple[MXFP4Projection, ...]):
    versions = []
    for projection in projections:
        versions.append((projection.shape, projection.padding))
        for tensor in (projection.codes, projection.scales, projection.global_scales):
            try:
                version = tensor._version
            except RuntimeError:
                return None
            versions.append((id(tensor), tensor.data_ptr(), version, tensor.device))
    return tuple(versions)


@dataclass
class _DeviceRuntime:
    device: torch.device
    stream: int
    source_version: tuple[Any, ...] | None
    top_k: int
    capacity: int
    pack: FlashinferMXFP4Pack
    wrapper: Any


def execute_mxfp4_experts(experts: Any, tokens: torch.Tensor, scores: torch.Tensor,
                           indices: torch.Tensor) -> torch.Tensor:
    """Execute a resident inference-only MXFP4 expert MLP using B12x."""
    if experts._quant_format != "mxfp4":
        raise RuntimeError("FlashInfer currently supports only Mirai MXFP4 expert storage.")
    spec = experts.expert_mlp_spec
    if spec.activation != "silu" or not spec.uses_gated_product:
        raise RuntimeError("FlashInfer requires canonical SiLU gated experts; SwiGLU7 is unsupported.")
    if experts.expert_lora or experts._routed_adapter_gate is not None:
        raise RuntimeError("FlashInfer fused MLP does not support expert LoRA inference.")
    if (
        experts.has_logical_expert_aliases()
        or experts.has_ragged_intermediate_widths()
        or experts._physical_weight_provider is not None
        or experts._prototype_calibration_observer is not None
        or experts._whitening_calibration_observer is not None
        or experts._flexmoe_taylor_observer is not None
        or experts.flexmoe_channel_mask_active
        or experts.active_routed_output_observer() is not None
        or experts.active_routed_intermediate_observer() is not None
        or getattr(experts, "_temporal_expert_run", None) is not None
    ):
        raise RuntimeError("FlashInfer does not support expert remapping, masks, observers, or streaming.")
    if tokens.ndim != 2 or tokens.dtype != torch.bfloat16 or tokens.device.type != "cuda":
        raise ValueError("FlashInfer requires CUDA BF16 [tokens, hidden] activations.")
    if indices.ndim != 2 or scores.shape != indices.shape or indices.shape[0] != tokens.shape[0]:
        raise ValueError("FlashInfer routes require matching [tokens, top_k] tensors.")
    if indices.device != tokens.device or scores.device != tokens.device:
        raise ValueError("FlashInfer routes and activations must be on the same device.")
    if indices.dtype not in (torch.int32, torch.int64) or not scores.is_floating_point():
        raise ValueError("FlashInfer requires integer expert IDs and floating routing weights.")
    if indices.shape[1] == 0 or tokens.shape[0] == 0:
        raise ValueError("FlashInfer requires at least one token and one route slot.")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer route validation is not supported during CUDA graph capture.")
    if bool(((indices < -1) | (indices >= experts.num_experts)).any().item()):
        raise ValueError("FlashInfer expert IDs must be -1 or a valid expert index.")
    wrapper_type, convert = _flashinfer_api(tokens.device)
    projections = tuple(_source_projection(experts, role) for role in ("gate", "up", "down"))
    version = _source_version(projections)
    stream = int(torch.cuda.current_stream(tokens.device).cuda_stream)
    runtime = getattr(experts, "_flashinfer_mxfp4_runtime", None)
    if runtime is not None and runtime.device == tokens.device and runtime.stream != stream:
        raise RuntimeError("FlashInfer expert workspace is bound to a different CUDA stream.")
    top_k = int(indices.shape[1])
    if (runtime is None or runtime.device != tokens.device or version is None
            or runtime.source_version != version or runtime.top_k != top_k
            or runtime.capacity < int(tokens.shape[0])):
        pack = prepare_mxfp4_pack(*projections, device=tokens.device, convert_scales=convert)
        if pack.hidden != int(tokens.shape[1]):
            raise ValueError("FlashInfer input width does not match expert weights.")
        wrapper = wrapper_type(
            num_experts=pack.experts, top_k=top_k, hidden_size=pack.hidden,
            intermediate_size=pack.intermediate, quant_mode="mxfp4",
            use_cuda_graph=True, max_num_tokens=int(tokens.shape[0]), device=str(tokens.device),
        )
        runtime = _DeviceRuntime(tokens.device, stream, version, top_k, int(tokens.shape[0]), pack, wrapper)
        experts._flashinfer_mxfp4_runtime = runtime
    pack = runtime.pack
    if pack.hidden != int(tokens.shape[1]):
        raise ValueError("FlashInfer input width does not match expert weights.")
    output = runtime.wrapper.run(
        tokens.contiguous(), pack.w1, pack.w1_scales, pack.w2, pack.w2_scales,
        indices.to(torch.int32).contiguous(), scores.float().contiguous(),
        w1_alpha=pack.w1_alpha, w2_alpha=pack.w2_alpha,
    )
    # The wrapper owns a reusable output buffer; callers own the returned value.
    return output.clone()
