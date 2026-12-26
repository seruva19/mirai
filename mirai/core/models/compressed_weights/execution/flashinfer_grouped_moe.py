# SPDX-License-Identifier: Apache-2.0
"""FlashInfer 0.7.6 zero-padding grouped FP8 routed experts.

Scale layouts and gated projection order follow the pinned upstream contracts:
https://docs.flashinfer.ai/generated/flashinfer.grouped_mm.moe_gemm_fp8_nt_groupwise.html
https://docs.flashinfer.ai/generated/flashinfer.grouped_mm.moe_gemm_mxfp8_nt_groupwise.html
https://github.com/flashinfer-ai/flashinfer/tree/v0.7.6/tests/grouped_mm
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .flashinfer_moe import _pack_cache, _tensor_versions


_MAX_PREPARATION_BYTES = 4 * 1024**3


@dataclass(frozen=True)
class FlashinferGroupedMoePolicy:
    enabled: bool = False

    def requests_runtime_behavior(self) -> bool:
        return self.enabled


@dataclass(frozen=True)
class GroupedProjection:
    codes: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, int, int]
    format: str
    buffers: tuple[torch.Tensor, ...] = ()


@dataclass(frozen=True)
class GroupedWeights:
    first: torch.Tensor
    first_scale: torch.Tensor
    down: torch.Tensor
    down_scale: torch.Tensor
    format: str


@dataclass(frozen=True)
class GroupedRoutes:
    tokens: torch.Tensor
    scores: torch.Tensor
    token_indices: torch.Tensor
    expert_indices: torch.Tensor
    indptr: torch.Tensor


def _grouped_api(device: torch.device, fmt: str):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlashInfer grouped FP8 requires CUDA SM120.")
    if tuple(torch.cuda.get_device_capability(device)) != (12, 0):
        raise RuntimeError("FlashInfer grouped FP8 requires CUDA SM120.")
    try:
        package = importlib.import_module("flashinfer")
        version = str(getattr(package, "__version__", ""))
        base = version.split("+", 1)[0]
        if base != "0.7.6" and not base.startswith("0.7.6.post"):
            raise RuntimeError(f"FlashInfer 0.7.6 is required; found {version or 'unknown'}.")
        utils = importlib.import_module("flashinfer.utils")
        if not utils.is_sm120a_supported(device):
            raise RuntimeError("FlashInfer grouped FP8 requires SM120 and CUDA 12.8 or newer.")
        grouped = importlib.import_module("flashinfer.grouped_mm")
        if fmt == "fp8":
            return grouped.moe_gemm_fp8_nt_groupwise
        return grouped.moe_gemm_mxfp8_nt_groupwise
    except (ImportError, AttributeError, OSError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 grouped FP8 and its CuTe DSL dependencies are required.") from exc


def _pack_ue8m0(scales: torch.Tensor) -> torch.Tensor:
    """Pack four K-axis UE8M0 bytes into each int32."""
    if scales.dtype != torch.uint8:
        raise ValueError("MXFP8 scale codes must be uint8.")
    padding = (-int(scales.shape[-1])) % 4
    if padding:
        scales = F.pad(scales, (0, padding))
    return scales.contiguous().view(torch.int32)


def _mxfp8_weight_scales(scales: torch.Tensor) -> torch.Tensor:
    """Return [E, N, K/128] packed scales with MN-major TMA strides."""
    packed = _pack_ue8m0(scales)
    experts, rows, packed_k = packed.shape
    aligned_rows = (int(rows) + 3) // 4 * 4
    storage = torch.zeros((experts, packed_k, aligned_rows), dtype=torch.int32, device=scales.device)
    storage[:, :, :rows] = packed.transpose(1, 2)
    return storage.transpose(1, 2)[:, :rows, :]


def _source_projection(experts: Any, role: str, device: torch.device) -> GroupedProjection:
    key = experts.projection_for_role(role)
    fmt = experts._quant_format
    if fmt == "mxfp8_e4m3":
        meta = experts._microscaling_meta.get(key)
        shape = experts._microscaling_shapes.get(key)
        if (meta is None or shape is None or meta.format != fmt or meta.block_size != 32
                or tuple(meta.shape) != tuple(shape[1:]) or meta.padding != 0):
            raise RuntimeError("FlashInfer grouped requires unpadded MXFP8 expert metadata.")
        try:
            codes = getattr(experts, f"{key}_mx")
            scales = getattr(experts, f"{key}_mx_scale")
            global_scales = getattr(experts, f"{key}_mx_global")
        except AttributeError as exc:
            raise RuntimeError("FlashInfer grouped requires resident expert buffers.") from exc
        e, n, k = shape
        if k % 32:
            raise ValueError("FlashInfer grouped MXFP8 requires complete 32-element rows.")
        if (tuple(codes.shape) != (e, n * k // 32, 32)
                or tuple(scales.shape) != (e, n * k // 32)
                or tuple(global_scales.shape) != (e,) or global_scales.device != device
                or not bool((global_scales == 1).all().item())):
            raise ValueError("FlashInfer grouped MXFP8 payload has an invalid shape or global scale.")
        buffers = (codes, scales, global_scales)
        codes, scales = codes.view(e, n, k), scales.view(e, n, k // 32)
    elif fmt == "fp8":
        meta = experts._blockwise_fp8_meta.get(key)
        shape = experts._blockwise_fp8_shapes.get(key)
        if (meta is None or shape is None or tuple(meta.shape) != tuple(shape[1:])
                or tuple(meta.weight_block) != (128, 128) or meta.activation_block != 128):
            raise RuntimeError("FlashInfer grouped requires blockwise 128x128 FP8 metadata.")
        try:
            codes = getattr(experts, f"{key}_fp8")
            scales = getattr(experts, f"{key}_fp8_scale")
        except AttributeError as exc:
            raise RuntimeError("FlashInfer grouped requires resident expert buffers.") from exc
        e, n, k = shape
        buffers = (codes, scales)
        if tuple(codes.shape) != (e, n, k) or tuple(scales.shape) != (e, (n + 127) // 128, (k + 127) // 128):
            raise ValueError("FlashInfer grouped FP8 payload shape disagrees with its metadata.")
    else:
        raise RuntimeError("FlashInfer grouped requires FP8 or MXFP8 expert storage.")
    if (codes.device != device or scales.device != device or codes.dtype != torch.uint8
            or scales.dtype != (torch.uint8 if fmt == "mxfp8_e4m3" else torch.float32)
            or not codes.is_contiguous() or not scales.is_contiguous()):
        raise ValueError("FlashInfer grouped requires contiguous resident codes and scales.")
    return GroupedProjection(codes, scales, tuple(shape), fmt, buffers)


def _validate_projection_shapes(gate: GroupedProjection, up: GroupedProjection,
                                down: GroupedProjection) -> None:
    if gate.format not in {"fp8", "mxfp8_e4m3"} or gate.format != up.format or gate.format != down.format:
        raise ValueError("FlashInfer grouped projection formats must match.")
    if gate.shape != up.shape:
        raise ValueError("FlashInfer grouped gate and up projection shapes must match.")
    experts, intermediate, hidden = gate.shape
    if min(experts, intermediate, hidden) <= 0 or down.shape != (experts, hidden, intermediate):
        raise ValueError("FlashInfer grouped down projection shape does not match the MLP.")
    if hidden % 128 or intermediate % 128:
        raise ValueError("FlashInfer grouped requires hidden and intermediate widths divisible by 128.")


def prepare_grouped_weights(gate: GroupedProjection, up: GroupedProjection,
                            down: GroupedProjection) -> GroupedWeights:
    _validate_projection_shapes(gate, up, down)
    first = torch.cat((up.codes, gate.codes), dim=1).contiguous().view(torch.float8_e4m3fn)
    down_codes = down.codes.contiguous().view(torch.float8_e4m3fn)
    first_scale = torch.cat((up.scales, gate.scales), dim=1)
    if gate.format == "fp8":
        first_scale = first_scale.transpose(1, 2).contiguous()
        down_scale = down.scales.transpose(1, 2).contiguous()
    else:
        first_scale = _mxfp8_weight_scales(first_scale)
        down_scale = _mxfp8_weight_scales(down.scales)
    return GroupedWeights(first, first_scale, down_codes, down_scale, gate.format)


def _cached_grouped_weights(experts, projections, stream: int) -> GroupedWeights:
    tensors = tuple(t for p in projections for t in (p.buffers or (p.codes, p.scales)))
    versions = _tensor_versions(tensors)
    version = None if versions is None else (tuple((p.format, p.shape) for p in projections), versions)
    entries = _pack_cache(experts, version, stream, tensors)
    if "grouped" not in entries:
        entries["grouped"] = prepare_grouped_weights(*projections)
    return entries["grouped"]


def preparation_bytes(shape: tuple[int, int, int], token_count: int,
                      route_slots: int, fmt: str) -> int:
    """Bound PyTorch packing and expanded-activation estimates before allocation."""
    experts, intermediate, hidden = shape
    code_bytes = 2 * experts * intermediate * hidden
    if fmt == "fp8":
        first_scale = experts * (2 * intermediate // 128) * (hidden // 128) * 4
        down_scale = experts * (hidden // 128) * (intermediate // 128) * 4
    else:
        first_scale = 2 * experts * intermediate * hidden // 32
        down_scale = experts * hidden * intermediate // 32
    # Covers both scale reorder buffers and eager activation quantization temporaries.
    return (code_bytes + 2 * first_scale + down_scale
            + route_slots * (32 * max(hidden, intermediate) + 128)
            + token_count * hidden * 8)


def route_grouped(tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor,
                  num_experts: int) -> GroupedRoutes:
    """Stable expert grouping without padding tokens or discarding signed scores."""
    slots = torch.nonzero(indices.reshape(-1) >= 0, as_tuple=False).reshape(-1)
    selected = indices.reshape(-1).index_select(0, slots).to(torch.int64)
    order = torch.argsort(selected, stable=True)
    slots = slots.index_select(0, order)
    selected = selected.index_select(0, order)
    token_indices = torch.div(slots, int(indices.shape[1]), rounding_mode="floor")
    counts = torch.bincount(selected, minlength=num_experts)
    indptr = torch.cat((torch.zeros(1, dtype=torch.int32, device=tokens.device),
                        torch.cumsum(counts, 0, dtype=torch.int32)))
    return GroupedRoutes(tokens.index_select(0, token_indices).contiguous(),
                         scores.reshape(-1).index_select(0, slots), token_indices,
                         selected, indptr)


def quantize_grouped_activations(x: torch.Tensor, routes: GroupedRoutes, fmt: str):
    """Quantize rows and place scales at each expert's aligned scale offset."""
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("FlashInfer grouped activation quantization requires finite values.")
    rows, width = x.shape
    block = 128 if fmt == "fp8" else 32
    tiles = x.float().reshape(rows, width // block, block)
    scales = tiles.abs().amax(dim=-1).clamp(min=1e-4) / 448.0
    if fmt == "mxfp8_e4m3":
        scales = torch.pow(2.0, torch.ceil(torch.log2(scales)))
    codes = (tiles / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    codes = codes.reshape(rows, width).contiguous()
    experts = int(routes.indptr.numel()) - 1
    padded_rows = (int(rows) + 3 * experts) // 4 * 4
    starts = routes.indptr[:-1].to(torch.int64)
    padded_starts = torch.div(starts + 3 * torch.arange(experts, device=x.device), 4, rounding_mode="floor") * 4
    position = (torch.arange(rows, device=x.device) - starts.index_select(0, routes.expert_indices)
                + padded_starts.index_select(0, routes.expert_indices))
    if fmt == "fp8":
        storage = torch.zeros((width // 128, padded_rows), dtype=torch.float32, device=x.device)
        storage.index_copy_(1, position, scales.transpose(0, 1))
        return codes, storage
    scale_bytes = ((scales.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    packed = _pack_ue8m0(scale_bytes)
    storage = torch.zeros((packed.shape[1], padded_rows), dtype=torch.int32, device=x.device)
    storage.index_copy_(1, position, packed.transpose(0, 1))
    return codes, storage.transpose(0, 1)


def execute_grouped_experts(experts: Any, tokens: torch.Tensor, scores: torch.Tensor,
                            indices: torch.Tensor) -> torch.Tensor:
    if (experts.expert_lora or experts._routed_adapter_gate is not None
            or experts.has_logical_expert_aliases() or experts.has_ragged_intermediate_widths()
            or experts._physical_weight_provider is not None or experts.flexmoe_channel_mask_active
            or experts._prototype_calibration_observer is not None
            or experts._whitening_calibration_observer is not None
            or experts._flexmoe_taylor_observer is not None
            or experts.active_routed_output_observer() is not None
            or experts.active_routed_intermediate_observer() is not None
            or getattr(experts, "_temporal_expert_run", None) is not None):
        raise RuntimeError("FlashInfer grouped inference does not support adapters, expert overrides, observers, or streaming.")
    if tokens.ndim != 2 or tokens.dtype != torch.bfloat16 or tokens.device.type != "cuda":
        raise ValueError("FlashInfer grouped requires CUDA BF16 [tokens, hidden] activations.")
    if (indices.ndim != 2 or scores.shape != indices.shape or indices.shape[0] != tokens.shape[0]
            or indices.device != tokens.device or scores.device != tokens.device
            or indices.dtype not in (torch.int32, torch.int64) or not scores.is_floating_point()):
        raise ValueError("FlashInfer grouped requires matching device-local routes and floating scores.")
    if indices.numel() >= 2**31 or indices.shape[1] == 0 or tokens.shape[0] == 0:
        raise ValueError("FlashInfer grouped requires nonempty routes within the int32 slot range.")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer grouped route validation is not supported during CUDA graph capture.")
    if bool(((indices < -1) | (indices >= experts.num_experts)).any().item()):
        raise ValueError("FlashInfer expert IDs must be -1 or a valid expert index.")
    projections = tuple(_source_projection(experts, role, tokens.device) for role in ("gate", "up", "down"))
    if projections[0].shape[0] != experts.num_experts or projections[0].shape[2] != tokens.shape[1]:
        raise ValueError("FlashInfer grouped expert shapes do not match the input.")
    kernel = _grouped_api(tokens.device, experts._quant_format)
    _validate_projection_shapes(*projections)
    if preparation_bytes(projections[0].shape, int(tokens.shape[0]), int(indices.numel()),
                         experts._quant_format) > _MAX_PREPARATION_BYTES:
        raise RuntimeError("FlashInfer grouped preparation exceeds the 4 GiB temporary allocation budget.")
    routes = route_grouped(tokens, scores, indices, experts.num_experts)
    if routes.tokens.shape[0] == 0:
        return torch.zeros_like(tokens)
    weights = _cached_grouped_weights(experts, projections, int(torch.cuda.current_stream(tokens.device).cuda_stream))
    granularity = (1, 128, 128) if weights.format == "fp8" else (1, 1, 32)
    a, a_scale = quantize_grouped_activations(routes.tokens, routes, weights.format)
    hidden = kernel(a, weights.first, a_scale, weights.first_scale, routes.indptr,
                    scale_granularity_mnk=granularity, out_dtype=torch.bfloat16, is_gated=True)
    a, a_scale = quantize_grouped_activations(hidden, routes, weights.format)
    output = kernel(a, weights.down, a_scale, weights.down_scale, routes.indptr,
                    scale_granularity_mnk=granularity, out_dtype=torch.bfloat16)
    restored = torch.zeros_like(tokens, dtype=torch.float32)
    restored.index_add_(0, routes.token_indices, output.float() * routes.scores.float().unsqueeze(1))
    return restored.to(tokens.dtype)
