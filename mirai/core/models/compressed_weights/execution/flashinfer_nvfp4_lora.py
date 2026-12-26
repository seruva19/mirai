# SPDX-License-Identifier: Apache-2.0
"""FlashInfer NVFP4 base projections and per-expert BF16 LoRA at inference.

The operand and scale contract is from FlashInfer 0.7.6:
https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/flashinfer/gemm/cake_quant_lora_gemm.py
https://docs.flashinfer.ai/generated/flashinfer.gemm.mm_nvfp4_lora.html
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from mirai.core.models.adapters.lora_allocation import lora_scale

from .active_expert_lora import ActiveExpertLoRA
from .flashinfer_moe import _nvfp4_projection_view, _pack_cache, _source_nvfp4_projection, _source_version


_MAX_PROJECTION_PACK_BYTES = 1024**3
_MAX_ROUTE_BYTES = 64 * 1024**2
_MAX_SCALE_CHECK_BYTES = 16 * 1024**2
_RANKS = frozenset({32, 64, 128})


@dataclass(frozen=True)
class FlashinferNVFP4LoRAApi:
    quantize: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    interleave: Callable[..., torch.Tensor]
    mm: Callable[..., torch.Tensor]


@dataclass(frozen=True)
class FlashinferNVFP4LoRASource:
    codes: torch.Tensor
    scales: torch.Tensor
    dequant_scales: torch.Tensor
    shape: tuple[int, int, int]
    swizzled: dict[int, torch.Tensor] | None = None


@dataclass(frozen=True)
class FlashinferNVFP4LoRAProjection:
    codes: torch.Tensor
    scales: torch.Tensor
    dequant_scale: torch.Tensor


def _nvfp4_lora_api(device: torch.device) -> FlashinferNVFP4LoRAApi:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlashInfer NVFP4 LoRA requires CUDA SM100 or SM103.")
    if tuple(torch.cuda.get_device_capability(device)) not in {(10, 0), (10, 3)}:
        raise RuntimeError("FlashInfer NVFP4 LoRA requires CUDA SM100 or SM103.")
    try:
        package = importlib.import_module("flashinfer")
        version = str(getattr(package, "__version__", ""))
        base = version.split("+", 1)[0]
        if base != "0.7.6" and not base.startswith("0.7.6.post"):
            raise RuntimeError(f"FlashInfer 0.7.6 is required; found {version or 'unknown'}.")
        quant = importlib.import_module("flashinfer.quantization")
        gemm = importlib.import_module("flashinfer.gemm")
        return FlashinferNVFP4LoRAApi(quant.fp4_quantize, quant.block_scale_interleave, gemm.mm_nvfp4_lora)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 NVFP4 LoRA and its CUDA dependencies are required.") from exc


def _require_alignment(tensor: torch.Tensor, name: str) -> None:
    if tensor.data_ptr() % 16:
        raise ValueError(f"FlashInfer NVFP4 LoRA requires 16-byte aligned {name}.")


def _validate_adapters(experts: Any, roles: tuple[str, str, str]) -> None:
    if set(experts.expert_lora) - set(roles):
        raise RuntimeError("FlashInfer NVFP4 LoRA only supports gate, up, and down expert adapters.")
    for key, adapter in experts.expert_lora.items():
        if type(adapter) is not ActiveExpertLoRA:
            raise RuntimeError("FlashInfer NVFP4 LoRA requires standard active expert LoRA factors.")
        if (adapter.has_condenser() or adapter._expert_selection_active or adapter._lora_fa_enabled
                or adapter._timestep_mask_uniform is not None or adapter._timestep_mask_per_sample is not None
                or adapter._tc_gate_hypernet is not None or adapter._activation_calibration_observer is not None
                or (adapter.training and (adapter._rank_dropout > 0 or adapter._lora_parameter_dropout > 0))):
            raise RuntimeError("FlashInfer NVFP4 LoRA does not support composite adapters, masks, observers, or active dropout.")
        shape = experts.expert_weight_shape(key)
        if len(shape) != 3:
            raise RuntimeError("FlashInfer NVFP4 LoRA requires three-dimensional expert weights.")
        count, output_width, input_width = shape
        if (count != experts.num_experts or adapter.rank not in _RANKS
                or tuple(adapter.lora_a.shape) != (count, adapter.rank, input_width)
                or tuple(adapter.lora_b.shape) != (count, output_width, adapter.rank)):
            raise RuntimeError("FlashInfer NVFP4 LoRA requires matching expert factors with rank 32, 64, or 128.")
        scale = (lora_scale(adapter._alpha(), adapter.rank, use_rslora=adapter.use_rslora)
                 * adapter._lora_scale * adapter._rank_schedule_scale)
        finfo = torch.finfo(torch.float32)
        if not math.isfinite(scale) or abs(scale) > finfo.max or (scale != 0 and abs(scale) < finfo.tiny):
            raise ValueError("FlashInfer NVFP4 LoRA requires a finite, normal FP32 adapter scale or zero.")


def prepare_nvfp4_lora_projection(
    source: FlashinferNVFP4LoRASource, expert: int, *, device: torch.device,
    api: FlashinferNVFP4LoRAApi,
) -> FlashinferNVFP4LoRAProjection:
    """Swizzle one expert's scale bytes without changing its packed weights."""
    if expert < 0 or expert >= source.shape[0]:
        raise ValueError("FlashInfer NVFP4 LoRA expert index is out of range.")
    packed = source.codes[expert]
    cache = source.swizzled
    swizzled = cache.get(expert) if cache is not None else None
    if swizzled is None:
        swizzled = api.interleave(source.scales[expert].contiguous())
    _, rows, columns = source.shape
    scale_bytes = ((rows + 127) // 128) * 128 * (columns // 16)
    if (swizzled.device != device or swizzled.dtype != torch.uint8
            or not swizzled.is_contiguous() or swizzled.numel() != scale_bytes):
        raise RuntimeError("FlashInfer returned invalid NVFP4 weight scales.")
    _require_alignment(packed, "weight codes")
    _require_alignment(swizzled, "weight scales")
    if cache is not None and expert not in cache:
        # All entries in this projection have the same padded byte count.
        if len(cache) * scale_bytes + scale_bytes > _MAX_PROJECTION_PACK_BYTES:
            cache.pop(next(iter(cache)))
        cache[expert] = swizzled
    return FlashinferNVFP4LoRAProjection(packed, swizzled, source.dequant_scales[expert:expert + 1])


def _project(
    x: torch.Tensor, source: FlashinferNVFP4LoRASource, expert: int,
    adapter: ActiveExpertLoRA | None, api: FlashinferNVFP4LoRAApi,
) -> torch.Tensor:
    projection = prepare_nvfp4_lora_projection(source, expert, device=x.device, api=api)
    # FlashInfer quantizes with a multiplier; Mirai stores the reciprocal as
    # the weight's dequantization scale. LoRA A consumes x before quantization.
    maximum = x.float().abs().amax()
    dequant_scale = torch.where(
        maximum == 0, torch.ones_like(maximum), (maximum / (448.0 * 6.0)).clamp(min=1e-30)
    ).reshape(1)
    quant_scale = dequant_scale.reciprocal()
    alpha = projection.dequant_scale / quant_scale
    valid = torch.isfinite(maximum) & (
        torch.isfinite(alpha) & (alpha >= torch.finfo(torch.float32).tiny)
    ).all()
    message = "FlashInfer NVFP4 LoRA requires a positive normal FP32 base scale."
    if alpha.is_cuda and torch.cuda.is_current_stream_capturing():
        torch._assert_async(valid, message)
    elif not bool(valid):
        raise ValueError(message)
    a, a_sf = api.quantize(
        x.contiguous(), quant_scale, sf_vec_size=16, sf_use_ue8m0=False,
        is_sf_swizzled_layout=True, is_sf_8x4_layout=False,
        is_global_scale_inversed=False, backend="cuda", nvfp4_4over6=None,
    )
    if adapter is None:
        d = b = scale = None
    else:
        a_lora = adapter.lora_a[expert].to(device=x.device, dtype=torch.bfloat16).contiguous()
        b = adapter.lora_b[expert].to(device=x.device, dtype=torch.bfloat16).contiguous()
        d = F.linear(x, a_lora).contiguous()
        value = (lora_scale(adapter._alpha(), adapter.rank, use_rslora=adapter.use_rslora)
                 * adapter._lora_scale * adapter._rank_schedule_scale)
        scale = torch.tensor([value], dtype=torch.float32, device=x.device)
        _require_alignment(d, "LoRA down output")
        _require_alignment(b, "LoRA up weight")
    _require_alignment(a, "activation codes")
    _require_alignment(a_sf, "activation scales")
    result = api.mm(a, projection.codes, a_sf, projection.scales, alpha, d, b, scale)
    expected = (int(x.shape[0]), source.shape[1])
    if result.device != x.device or result.dtype != torch.bfloat16 or tuple(result.shape) != expected:
        raise RuntimeError("FlashInfer NVFP4 LoRA returned an unexpected output shape, device, or dtype.")
    return result


def _execute_nvfp4_lora_routes(
    experts: Any, tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor,
    sources: tuple[FlashinferNVFP4LoRASource, FlashinferNVFP4LoRASource, FlashinferNVFP4LoRASource],
    adapters: tuple[ActiveExpertLoRA | None, ActiveExpertLoRA | None, ActiveExpertLoRA | None],
    api: FlashinferNVFP4LoRAApi, *, chunk_size: int,
) -> torch.Tensor:
    gate_source, up_source, down_source = sources
    output = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    top_k = int(indices.shape[1])
    for start in range(0, int(indices.numel()), chunk_size):
        routes = torch.arange(start, min(start + chunk_size, indices.numel()), device=tokens.device)
        token_ids = torch.div(routes, top_k, rounding_mode="floor")
        slots = torch.remainder(routes, top_k)
        selected = indices[token_ids, slots]
        order = torch.argsort(selected, stable=True)
        sorted_ids = selected.index_select(0, order)
        # The first endpoint skips the masked (-1) prefix.
        ends = torch.searchsorted(sorted_ids, torch.arange(
            -1, experts.num_experts, device=selected.device, dtype=selected.dtype,
        ), right=True).tolist()
        for expert, (begin, end) in enumerate(zip(ends, ends[1:])):
            if begin == end:
                continue
            rows = order[begin:end]
            ids = token_ids.index_select(0, rows)
            route_slots = slots.index_select(0, rows)
            x = tokens.index_select(0, ids).contiguous()
            gate_value = _project(x, gate_source, expert, adapters[0], api)
            up_value = _project(x, up_source, expert, adapters[1], api)
            hidden_value = experts._combine_expert_inputs(gate_value, up_value).contiguous()
            result = _project(hidden_value, down_source, expert, adapters[2], api)
            weights = scores[ids, route_slots].float().unsqueeze(1)
            output.index_add_(0, ids, result.float() * weights)
    return output.to(dtype=tokens.dtype)


def _lora_sources(experts, projections, device, stream):
    tensors = tuple(t for p in projections for t in (p.codes, p.scales, p.global_scales))
    entries = _pack_cache(experts, _source_version(projections), stream, tensors)
    sources = []
    for index, projection in enumerate(projections):
        codes, scales = _nvfp4_projection_view(
            projection, device, mode="nvfp4", validate_scale_values=False,
            validate_global_scales=index not in entries,
        )
        if index not in entries:
            flat_scales = scales.reshape(-1)
            invalid = torch.zeros((), dtype=torch.bool, device=device)
            for offset in range(0, flat_scales.numel(), _MAX_SCALE_CHECK_BYTES):
                invalid.logical_or_((flat_scales[offset:offset + _MAX_SCALE_CHECK_BYTES] >= 0x7f).any())
            if bool(invalid.item()):
                raise ValueError("FlashInfer NVFP4 LoRA requires finite nonnegative UE4M3 block scales.")
            entries[index] = {}
        sources.append(FlashinferNVFP4LoRASource(
            codes, scales, projection.global_scales, projection.shape, entries[index],
        ))
    return tuple(sources)


def execute_nvfp4_lora_experts(
    experts: Any, tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor,
) -> torch.Tensor:
    """Run independent expert projections and apply each real routing weight once."""
    if (experts._quant_format != "nvfp4" or experts._nvfp4_scale_rule != "standard"
            or not experts.is_fully_loaded()):
        raise RuntimeError("FlashInfer NVFP4 LoRA requires resident NVFP4 weights with standard scaling.")
    if (experts.expert_mlp_spec.activation != "silu" or not experts.expert_mlp_spec.uses_gated_product):
        raise RuntimeError("FlashInfer NVFP4 LoRA requires SiLU gated experts.")
    if (experts._routed_adapter_gate is not None or experts.has_logical_expert_aliases()
            or experts.has_ragged_intermediate_widths() or experts._physical_weight_provider is not None
            or experts._packed_source is not None or experts._expert_device_cache.enabled
            or getattr(experts, "_microbatch_weight_cache", None) is not None
            or experts._expert_rotation_keys or experts._prototype_calibration_observer is not None
            or experts._whitening_calibration_observer is not None or experts._flexmoe_taylor_observer is not None
            or experts.flexmoe_channel_mask_active or experts.active_routed_output_observer() is not None
            or experts.active_routed_intermediate_observer() is not None
            or getattr(experts, "_temporal_expert_run", None) is not None):
        raise RuntimeError("FlashInfer NVFP4 LoRA does not support remapping, caches, masks, observers, or streaming.")
    if tokens.ndim != 2 or tokens.dtype != torch.bfloat16 or tokens.device.type != "cuda":
        raise ValueError("FlashInfer NVFP4 LoRA requires CUDA BF16 [tokens, hidden] activations.")
    if (indices.ndim != 2 or scores.shape != indices.shape or indices.shape[0] != tokens.shape[0]
            or indices.device != tokens.device or scores.device != tokens.device
            or indices.dtype not in (torch.int32, torch.int64) or not scores.is_floating_point()):
        raise ValueError("FlashInfer NVFP4 LoRA requires integer IDs and floating scores shaped [tokens, top_k].")
    if tokens.shape[0] == 0 or indices.shape[1] == 0:
        raise ValueError("FlashInfer NVFP4 LoRA requires at least one token and one route slot.")
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
    with torch.cuda.device(tokens.device):
        if is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FlashInfer NVFP4 LoRA does not support compilation or CUDA graph capture.")
    if bool(((indices < -1) | (indices >= experts.num_experts)).any().item()):
        raise ValueError("FlashInfer expert IDs must be -1 or a valid expert index.")
    roles = tuple(experts.projection_for_role(role) for role in ("gate", "up", "down"))
    _validate_adapters(experts, roles)
    adapters = tuple(experts.expert_lora[key] if key in experts.expert_lora else None for key in roles)
    projections = tuple(_source_nvfp4_projection(experts, role) for role in ("gate", "up", "down"))
    gate, up, down = projections
    count, intermediate, hidden = gate.shape
    if (count != experts.num_experts or up.shape != gate.shape
            or down.shape != (count, hidden, intermediate) or hidden != tokens.shape[1]
            or hidden % 256 or intermediate % 256):
        raise ValueError("FlashInfer NVFP4 LoRA requires matching expert shapes with both widths divisible by 256.")
    for projection, key in zip(projections, roles, strict=True):
        _, rows, columns = projection.shape
        rank = experts.expert_lora[key].rank if key in experts.expert_lora else 0
        pack_bytes = ((rows + 127) // 128) * 128 * (columns // 16) + 8 * rank * (rows + columns)
        if pack_bytes > _MAX_PROJECTION_PACK_BYTES:
            raise RuntimeError("FlashInfer NVFP4 LoRA projection preparation exceeds 1 GiB.")
    sources = _lora_sources(experts, projections, tokens.device, int(torch.cuda.current_stream(tokens.device).cuda_stream))
    row_bytes = 16 * (hidden + intermediate) + 2048
    if row_bytes > _MAX_ROUTE_BYTES:
        raise RuntimeError("FlashInfer NVFP4 LoRA route workspace exceeds 64 MiB per row.")
    chunk_size = min(2048, _MAX_ROUTE_BYTES // row_bytes)
    api = _nvfp4_lora_api(tokens.device)
    return _execute_nvfp4_lora_routes(
        experts, tokens, scores, indices, sources, adapters, api, chunk_size=chunk_size
    )
