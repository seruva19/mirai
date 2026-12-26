# SPDX-License-Identifier: Apache-2.0
"""Explicit FlashInfer 0.7.6 FP4 routed-expert execution boundary.

The upstream layouts and call contract are documented at
https://docs.flashinfer.ai/api/fused_moe.html. Weight codes remain unchanged;
the first projection is reordered from separate up/gate tensors to [up, gate].
"""

from __future__ import annotations

import importlib
import weakref
from dataclasses import dataclass
from threading import Lock
from typing import Any

import torch
import torch.nn.functional as F

from mirai.core.models.adapters.lora_allocation import lora_scale


# Portable BGMV's compiled dimensions in FlashInfer v0.7.6:
# https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/csrc/bgmv_moe/moe_bgmv_config.h
_BGMV_WIDTHS = frozenset({
    384, 736, 768, 1024, 1344, 1472, 1536, 1856, 2048, 2112, 2688, 2816,
    2880, 2944, 3072, 4096, 5120, 5888, 7168, 8192, 10240, 14336, 16384, 28672,
})
_BGMV_RANKS = frozenset({8, 16, 32, 64})
_MAX_NVFP4_PREPARATION_BYTES = 4 * 1024**3
_MAX_GRAPH_STAGING_BYTES = 64 * 1024**2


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


@dataclass(frozen=True)
class NVFP4Projection:
    """Mirai E2M1 bytes, UE4M3 block scales and FP32 global scales."""

    codes: torch.Tensor
    scales: torch.Tensor
    global_scales: torch.Tensor
    shape: tuple[int, int, int]
    padding: int


@dataclass(frozen=True)
class FlashinferNVFP4Pack:
    w1: torch.Tensor
    w1_scales: torch.Tensor
    w2: torch.Tensor
    w2_scales: torch.Tensor
    w1_alpha: torch.Tensor
    w2_alpha: torch.Tensor
    activation_scale: torch.Tensor
    experts: int
    hidden: int
    intermediate: int


def _nvfp4_projection_view(
    projection: NVFP4Projection, device: torch.device, *, mode: str,
    validate_scale_values: bool = True, validate_global_scales: bool = True,
):
    experts, rows, columns = projection.shape
    if min(experts, rows, columns) <= 0 or columns % 16 or projection.padding:
        raise ValueError("FlashInfer NVFP4 requires unpadded 16-element rows.")
    if any(t.device != device for t in (projection.codes, projection.scales, projection.global_scales)):
        raise ValueError("FlashInfer NVFP4 requires resident weights on the input device.")
    if projection.codes.dtype != torch.uint8 or projection.scales.dtype != torch.uint8:
        raise ValueError("FlashInfer NVFP4 requires uint8 E2M1 codes and UE4M3 scales.")
    if not all(t.is_contiguous() for t in (projection.codes, projection.scales, projection.global_scales)):
        raise ValueError("FlashInfer NVFP4 source buffers must be contiguous.")
    if tuple(projection.codes.shape) != (experts, rows * columns // 16, 8):
        raise ValueError("FlashInfer NVFP4 code storage disagrees with its shape.")
    if tuple(projection.scales.shape) != (experts, rows * columns // 16):
        raise ValueError("FlashInfer NVFP4 scale storage disagrees with its shape.")
    if tuple(projection.global_scales.shape) != (experts,) or projection.global_scales.dtype != torch.float32:
        raise ValueError("FlashInfer NVFP4 requires one FP32 global scale per expert.")
    if validate_global_scales and not bool(
        (torch.isfinite(projection.global_scales) & (projection.global_scales > 0)).all().item()
    ):
        raise ValueError("FlashInfer NVFP4 global scales must be finite and positive.")
    if validate_scale_values and bool((projection.scales >= 0x7f).any().item()):
        raise ValueError("FlashInfer NVFP4 requires finite nonnegative UE4M3 block scales.")
    # Upstream W4A16's BF16 scale repacker can flush E4M3 subnormals.
    if mode == "w4a16" and bool(((projection.scales > 0) & (projection.scales < 8)).any().item()):
        raise ValueError("FlashInfer W4A16 cannot preserve E4M3 subnormal block scales.")
    if mode == "w4a16" and bool((projection.global_scales > torch.finfo(torch.float32).max / (2.0**119)).any().item()):
        raise ValueError("FlashInfer W4A16 global scales exceed the FP32 repacking range.")
    return (
        projection.codes.view(experts, rows, columns // 2),
        projection.scales.view(experts, rows, columns // 16),
    )


def nvfp4_preparation_bytes(shape: tuple[int, int, int], token_count: int, top_k: int) -> int:
    """Conservative budget for Mirai packing and route-related temporaries."""
    experts, intermediate, hidden = shape
    return (8 * experts * intermediate * hidden
            + token_count * top_k * (32 * max(hidden, intermediate) + 128)
            + token_count * hidden * 8)


def prepare_nvfp4_pack(
    gate: NVFP4Projection,
    up: NVFP4Projection,
    down: NVFP4Projection,
    *,
    device: torch.device,
    convert_scales: Any,
    mode: str,
) -> FlashinferNVFP4Pack:
    """Swizzle existing UE4M3 bytes without changing FP4 or block-scale values."""
    if mode not in {"nvfp4", "w4a16"}:
        raise ValueError("FlashInfer NVFP4 mode must be nvfp4 or w4a16.")
    if gate.shape != up.shape:
        raise ValueError("FlashInfer NVFP4 gate and up projection shapes must match.")
    experts, intermediate, hidden = gate.shape
    if down.shape != (experts, hidden, intermediate):
        raise ValueError("FlashInfer NVFP4 down projection shape does not match the MLP.")
    if hidden % 128 or intermediate % 16:
        raise ValueError("FlashInfer NVFP4 requires hidden % 128 == 0 and intermediate % 16 == 0.")
    if mode == "w4a16" and intermediate % 32:
        raise ValueError("FlashInfer W4A16 requires intermediate % 32 == 0.")
    if nvfp4_preparation_bytes(gate.shape, 0, 0) > _MAX_NVFP4_PREPARATION_BYTES:
        raise RuntimeError("FlashInfer NVFP4 preparation estimate exceeds 4 GiB.")
    gate_codes, gate_scales = _nvfp4_projection_view(gate, device, mode=mode)
    up_codes, up_scales = _nvfp4_projection_view(up, device, mode=mode)
    down_codes, down_scales = _nvfp4_projection_view(down, device, mode=mode)
    if not torch.equal(gate.global_scales, up.global_scales):
        raise ValueError("FlashInfer NVFP4 requires identical gate/up global scales per expert.")
    first = torch.cat((up_codes, gate_codes), dim=1).contiguous()
    first_scales = torch.cat((up_scales, gate_scales), dim=1).contiguous()
    w1_scales = convert_scales(first_scales, m=2 * intermediate, k=hidden,
                               num_groups=experts, sf_vec_size=16)
    w2_scales = convert_scales(down_scales, m=hidden, k=intermediate,
                               num_groups=experts, sf_vec_size=16)
    return FlashinferNVFP4Pack(
        first, w1_scales, down_codes, w2_scales,
        gate.global_scales.clone(), down.global_scales.clone(),
        torch.ones(experts, dtype=torch.float32, device=device), experts, hidden, intermediate,
    )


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
        base = version.split("+", 1)[0]
        if base != "0.7.6" and not base.startswith("0.7.6.post"):
            raise RuntimeError(f"FlashInfer 0.7.6 is required; found {version or 'unknown'}.")
        fused = importlib.import_module("flashinfer.fused_moe")
        utils = importlib.import_module("flashinfer.cute_dsl.utils")
        wrapper = fused.B12xMoEWrapper
        convert = utils.convert_row_major_sf_to_mma_layout
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 B12x and its CuTe DSL dependencies are required.") from exc
    return wrapper, convert


def _bgmv_api(device: torch.device):
    """Use the portable BGMV kernels on upstream-tested device families."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlashInfer BGMV requires CUDA SM90, SM100, SM103, or SM107.")
    if tuple(torch.cuda.get_device_capability(device)) not in {(9, 0), (10, 0), (10, 3), (10, 7)}:
        raise RuntimeError("FlashInfer BGMV requires CUDA SM90, SM100, SM103, or SM107.")
    try:
        flashinfer = importlib.import_module("flashinfer")
        version = str(getattr(flashinfer, "__version__", ""))
        base = version.split("+", 1)[0]
        if base != "0.7.6" and not base.startswith("0.7.6.post"):
            raise RuntimeError(f"FlashInfer 0.7.6 is required; found {version or 'unknown'}.")
        return importlib.import_module("flashinfer.fused_moe").bgmv_moe
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 BGMV and its CUDA dependencies are required.") from exc


def _bgmv_width(width: int) -> int:
    if width == 512:
        return 736
    if width not in _BGMV_WIDTHS:
        raise RuntimeError(f"FlashInfer BGMV has no compiled width for {width}.")
    return width


def _validate_bgmv_adapters(experts: Any) -> None:
    from .active_expert_lora import ActiveExpertLoRA

    roles = {experts.projection_for_role(role) for role in ("gate", "up", "down")}
    if set(experts.expert_lora) - roles:
        raise RuntimeError("FlashInfer BGMV requires gate, up, or down expert adapters.")
    for key, adapter in experts.expert_lora.items():
        if type(adapter) is not ActiveExpertLoRA:
            raise RuntimeError("FlashInfer BGMV requires standard active expert LoRA factors.")
        if (adapter.has_condenser() or adapter._timestep_mask_uniform is not None
                or adapter._timestep_mask_per_sample is not None
                or adapter._tc_gate_hypernet is not None
                or adapter._activation_calibration_observer is not None
                or (adapter.training and (adapter._rank_dropout > 0 or adapter._lora_parameter_dropout > 0))):
            raise RuntimeError("FlashInfer BGMV does not support adapter masks, gates, condenser, observers, or dropout.")
        shape = experts.expert_weight_shape(key)
        if len(shape) != 3 or shape[0] != experts.num_experts:
            raise RuntimeError("FlashInfer BGMV expert weight shape is invalid.")
        _, out_features, in_features = shape
        if (adapter.rank not in _BGMV_RANKS
                or tuple(adapter.lora_a.shape) != (experts.num_experts, adapter.rank, in_features)
                or tuple(adapter.lora_b.shape) != (experts.num_experts, out_features, adapter.rank)):
            raise RuntimeError("FlashInfer BGMV requires matching expert factors with rank 8, 16, 32, or 64.")
        _bgmv_width(int(in_features))
        _bgmv_width(int(out_features))
        if adapter._expert_selection_active and tuple(adapter.active_expert_mask.shape) != (experts.num_experts,):
            raise RuntimeError("FlashInfer BGMV expert selection mask has an invalid shape.")


def _bgmv_delta(adapter: Any, x: torch.Tensor, expert_ids: torch.Tensor, bgmv: Any) -> torch.Tensor:
    """Compute an unweighted delta for each route slot, preserving its expert."""
    in_width = _bgmv_width(int(x.shape[1]))
    out_width = _bgmv_width(int(adapter.lora_b.shape[1]))
    a = adapter.lora_a.to(device=x.device, dtype=x.dtype)
    b = adapter.lora_b.to(device=x.device, dtype=x.dtype)
    if in_width != x.shape[1]:
        a = F.pad(a, (0, in_width - int(x.shape[1])))
        x = F.pad(x, (0, in_width - int(x.shape[1])))
    if out_width != b.shape[1]:
        b = F.pad(b, (0, 0, 0, out_width - int(b.shape[1])))
    count = int(x.shape[0])
    route_ids = torch.arange(count, device=x.device, dtype=torch.int64)
    lora_ids = torch.zeros(count, device=x.device, dtype=torch.int64)
    unit_weights = torch.ones(count, device=x.device, dtype=torch.float32)
    # Each synthetic token is exactly one route. Actual route weights are applied
    # only after the gated MLP and down projection have been computed.
    delta = bgmv(
        x.contiguous(), [a.unsqueeze(0).contiguous()], [b.unsqueeze(0).contiguous()],
        route_ids, expert_ids.contiguous(), lora_ids, unit_weights, int(a.shape[0]),
    )
    if delta.device != x.device or delta.dtype != x.dtype or tuple(delta.shape) != (count, out_width):
        raise RuntimeError("FlashInfer BGMV returned an unexpected output shape, device, or dtype.")
    delta = delta[:, :int(adapter.lora_b.shape[1])]
    scale = lora_scale(adapter._alpha(), adapter.rank, use_rslora=adapter.use_rslora)
    delta = delta * (scale * adapter._lora_scale * adapter._rank_schedule_scale)
    if adapter._expert_selection_active:
        mask = adapter.active_expert_mask.to(device=x.device).index_select(0, expert_ids)
        delta = delta * mask.to(dtype=delta.dtype).unsqueeze(1)
    return delta


def _execute_bgmv_lora(experts: Any, tokens: torch.Tensor, scores: torch.Tensor,
                       indices: torch.Tensor, bgmv: Any) -> torch.Tensor:
    """Dequantize base projections and evaluate expert LoRA per routed slot."""
    gate_key, up_key, down_key = (experts.projection_for_role(role) for role in ("gate", "up", "down"))
    output = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    hidden_width = int(tokens.shape[1])
    intermediate_width = int(experts.expert_weight_shape(gate_key)[1])
    # Bound route-expanded activations independently of token count and top-k.
    # This excludes the output, resident factors, and one dequantized expert.
    row_bytes = 4 * (2 * max(hidden_width, 736) + 4 * max(intermediate_width, 736))
    chunk_size = max(1, min(2048, (64 * 1024 * 1024) // row_bytes))
    top_k = int(indices.shape[1])

    def project(key: str, x: torch.Tensor, expert_rows: list[torch.Tensor],
                expert_ids: torch.Tensor) -> torch.Tensor:
        width = int(experts.expert_weight_shape(key)[1])
        result = x.new_empty((x.shape[0], width))
        for expert, rows in enumerate(expert_rows):
            if rows.numel() == 0:
                continue
            weight = experts._dequantize_expert(key, expert, dtype=x.dtype, device=x.device)
            result.index_copy_(0, rows, F.linear(x.index_select(0, rows), weight))
        adapter = experts.expert_lora[key] if key in experts.expert_lora else None
        if adapter is not None:
            result = result + _bgmv_delta(adapter, x, expert_ids, bgmv)
        return result

    for start in range(0, int(indices.numel()), chunk_size):
        route_ids = torch.arange(start, min(start + chunk_size, int(indices.numel())), device=tokens.device)
        token_ids = torch.div(route_ids, top_k, rounding_mode="floor")
        slots = torch.remainder(route_ids, top_k)
        selected = indices[token_ids, slots]
        valid = torch.nonzero(selected >= 0, as_tuple=False).reshape(-1)
        if valid.numel() == 0:
            continue
        expert_ids = selected.index_select(0, valid).to(dtype=torch.int64).contiguous()
        token_ids = token_ids.index_select(0, valid)
        slots = slots.index_select(0, valid)
        route_tokens = tokens.index_select(0, token_ids).contiguous()
        expert_rows = [torch.nonzero(expert_ids == expert, as_tuple=False).reshape(-1)
                       for expert in range(experts.num_experts)]

        gate = project(gate_key, route_tokens, expert_rows, expert_ids)
        up = project(up_key, route_tokens, expert_rows, expert_ids)
        hidden = experts._combine_expert_inputs(gate, up)
        del gate, up, route_tokens
        routed_output = project(down_key, hidden, expert_rows, expert_ids)
        weights = scores[token_ids, slots].float().unsqueeze(1)
        output.index_add_(0, token_ids, routed_output.float() * weights)
    return output.to(dtype=tokens.dtype)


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


def _tensor_versions(tensors: tuple[torch.Tensor, ...]):
    versions = []
    for tensor in tensors:
        try:
            version = tensor._version
        except RuntimeError:
            return None
        versions.append((id(tensor), tensor.data_ptr(), version, tensor.device,
                         tensor.dtype, tuple(tensor.shape), tuple(tensor.stride())))
    return tuple(versions)


def _source_version(projections: tuple[MXFP4Projection | NVFP4Projection, ...]):
    versions = _tensor_versions(tuple(t for p in projections for t in (p.codes, p.scales, p.global_scales)))
    if versions is None:
        return None
    return tuple((p.shape, p.padding) for p in projections), versions


class _PackCache:
    """One generation on one stream. Release derived storage when a source disappears."""

    def __init__(self, key, tensors):
        self.key = key
        self.entries = {}
        ref = weakref.ref(self)

        def release(_):
            cache = ref()
            if cache is not None:
                cache.entries.clear()

        self.sources = tuple(weakref.ref(t, release) for t in tensors)


def _pack_cache(owner, version, stream: int, tensors: tuple[torch.Tensor, ...]):
    cache = getattr(owner, "_flashinfer_pack_cache", None)
    if version is None:
        owner.__dict__.pop("_flashinfer_pack_cache", None)
        return {}
    key = (version, stream)
    if (cache is None or cache.key != key
            or not all(ref() is t for ref, t in zip(cache.sources, tensors, strict=True))):
        cache = owner._flashinfer_pack_cache = _PackCache(key, tensors)
    return cache.entries


@dataclass
class _B12xGraphEntry:
    stream: Any
    graph: Any
    tokens: torch.Tensor
    indices: torch.Tensor
    scores: torch.Tensor
    output: torch.Tensor
    pack: Any
    wrapper: Any
    sources: tuple[Any, ...]
    failed: bool = False

    def stage(self, tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor) -> None:
        count = int(tokens.shape[0])
        self.tokens.zero_()
        self.indices.fill_(-1)
        self.scores.zero_()
        self.tokens[:count].copy_(tokens)
        self.indices[:count].copy_(indices)
        self.scores[:count].copy_(scores)

    def run(self, tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor, current: Any):
        if self.failed:
            raise RuntimeError("FlashInfer graph completion could not be verified.")
        try:
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                for tensor in (tokens, scores, indices):
                    tensor.record_stream(self.stream)
                self.stage(tokens, scores, indices)
                self.graph.replay()
                result = self.output[:tokens.shape[0]].clone()
            current.wait_stream(self.stream)
            result.record_stream(current)
            return result
        except BaseException:
            self.failed = True
            raise

    def close(self) -> None:
        self.stream.synchronize()


class B12xGraphPlan:
    """One fixed-capacity graph owned by a shared inference backend."""

    def __init__(self, max_tokens: int) -> None:
        if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
            raise ValueError("FlashInfer graph capacity must be an integer in [1, 8192].")
        self.max_tokens = max_tokens
        self._owner = None
        self._entry = None
        self._key = None
        self._lock = Lock()

    def _discard(self) -> None:
        if self._entry is not None:
            self._entry.close()
            self._entry = None
            self._key = None

    def close(self) -> None:
        with self._lock:
            self._discard()
            if self._owner is not None:
                ref = self._owner.__dict__.get("_flashinfer_graph_plan_ref")
                if ref is not None and ref() is self:
                    self._owner.__dict__.pop("_flashinfer_graph_plan_ref", None)
            self._owner = None

    def invalidate_owner(self, owner: Any) -> None:
        with self._lock:
            if self._owner is owner:
                self._discard()
                self._owner = None
                owner.__dict__.pop("_flashinfer_graph_plan_ref", None)

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()

    def try_run(self, owner: Any, tokens: torch.Tensor, scores: torch.Tensor,
                indices: torch.Tensor, projections: tuple[Any, ...], *, mode: str,
                wrapper_type: Any, convert: Any):
        """Return None for a non-admitted owner; only one owner holds a slot."""
        with self._lock:
            if self._owner is not None and self._owner is not owner:
                return None
            version = _source_version(projections)
            count, hidden = map(int, tokens.shape)
            top_k = int(indices.shape[1])
            if count > self.max_tokens or version is None:
                self._discard()
                return None
            if self.max_tokens * (4 * hidden + 8 * top_k) > _MAX_GRAPH_STAGING_BYTES:
                raise RuntimeError("FlashInfer graph staging and output exceed 64 MiB.")
            if nvfp4_preparation_bytes(projections[0].shape, self.max_tokens, top_k) > _MAX_NVFP4_PREPARATION_BYTES:
                raise RuntimeError("FlashInfer graph preparation estimate exceeds 4 GiB.")
            current = torch.cuda.current_stream(tokens.device)
            key = (tokens.device, int(current.cuda_stream), tokens.dtype, hidden, top_k, mode, version)
            if self._entry is not None and self._key != key:
                self._discard()
            if self._entry is None:
                self._entry = self._capture(tokens, scores, indices, projections, mode,
                                            wrapper_type, convert, current)
                self._owner = owner
                owner.__dict__["_flashinfer_graph_plan_ref"] = weakref.ref(self)
                self._key = key
            return self._entry.run(tokens, scores, indices, current)

    def _capture(self, tokens: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor,
                 projections: tuple[Any, ...], mode: str, wrapper_type: Any, convert: Any,
                 current: Any) -> _B12xGraphEntry:
        stream = torch.cuda.Stream(device=tokens.device)
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for tensor in (tokens, scores, indices):
                    tensor.record_stream(stream)
                sources = tuple(t for projection in projections
                                for t in (projection.codes, projection.scales, projection.global_scales))
                for tensor in sources:
                    tensor.record_stream(stream)
                if mode == "mxfp4":
                    pack = prepare_mxfp4_pack(*projections, device=tokens.device, convert_scales=convert)
                else:
                    pack = prepare_nvfp4_pack(*projections, device=tokens.device, convert_scales=convert, mode=mode)
                if pack.hidden != int(tokens.shape[1]):
                    raise ValueError("FlashInfer input width does not match expert weights.")
                wrapper = wrapper_type(
                    num_experts=pack.experts, top_k=int(indices.shape[1]), hidden_size=pack.hidden,
                    intermediate_size=pack.intermediate, quant_mode=mode, source_format="modelopt",
                    use_cuda_graph=True, max_num_tokens=self.max_tokens, device=str(tokens.device),
                )
                static_tokens = tokens.new_zeros((self.max_tokens, pack.hidden))
                static_indices = torch.full((self.max_tokens, indices.shape[1]), -1,
                                            dtype=torch.int32, device=tokens.device)
                static_scores = torch.zeros((self.max_tokens, indices.shape[1]),
                                            dtype=torch.float32, device=tokens.device)
                static_tokens[:tokens.shape[0]].copy_(tokens)
                static_indices[:tokens.shape[0]].copy_(indices)
                static_scores[:tokens.shape[0]].copy_(scores)
                kwargs = {"w1_alpha": pack.w1_alpha, "w2_alpha": pack.w2_alpha}
                if mode == "nvfp4":
                    kwargs.update(input_global_scale=pack.activation_scale, fc2_input_scale=pack.activation_scale)

                def execute():
                    return wrapper.run(static_tokens, pack.w1, pack.w1_scales, pack.w2, pack.w2_scales,
                                       static_indices, static_scores, **kwargs)

                execute()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = execute()
            return _B12xGraphEntry(stream, graph, static_tokens, static_indices, static_scores,
                                   output, pack, wrapper, sources)
        except BaseException:
            stream.synchronize()
            raise


def _source_nvfp4_projection(experts: Any, role: str) -> NVFP4Projection:
    key = experts.projection_for_role(role)
    meta = experts._microscaling_meta.get(key)
    shape = experts._microscaling_shapes.get(key)
    if (meta is None or shape is None or len(shape) != 3 or meta.format != "nvfp4"
            or meta.block_size != 16 or tuple(meta.shape) != tuple(shape[1:])):
        raise RuntimeError("FlashInfer NVFP4 requires matching resident expert metadata.")
    try:
        projection = NVFP4Projection(
            getattr(experts, f"{key}_mx"), getattr(experts, f"{key}_mx_scale"),
            getattr(experts, f"{key}_mx_global"), tuple(shape), int(meta.padding),
        )
    except AttributeError as exc:
        raise RuntimeError("FlashInfer NVFP4 does not support streamed or missing expert buffers.") from exc
    if not all(isinstance(t, torch.Tensor) for t in (projection.codes, projection.scales, projection.global_scales)):
        raise RuntimeError("FlashInfer NVFP4 does not support streamed or missing expert buffers.")
    return projection


@dataclass
class _NVFP4Runtime:
    device: torch.device
    stream: int
    source_version: tuple[Any, ...] | None
    top_k: int
    capacity: int
    mode: str
    pack: FlashinferNVFP4Pack
    wrapper: Any


@dataclass
class _SM12xPDLRuntime:
    key: tuple[Any, ...]
    stream: int
    weights: Any
    layer: Any


def _build_sm12x_pdl_layer(api: Any, projections, *, device, top_k, capacity):
    gate, up, down = projections
    experts, intermediate, hidden = gate.shape
    if up.shape != gate.shape or down.shape != (experts, hidden, intermediate):
        raise ValueError("FlashInfer SM12x PDL requires uniform gate, up and down projection geometry.")
    if hidden % 128 or intermediate % 128:
        raise ValueError("FlashInfer SM12x PDL requires hidden and intermediate widths divisible by 128.")
    gate_codes, gate_scales = _nvfp4_projection_view(gate, device, mode="nvfp4")
    up_codes, up_scales = _nvfp4_projection_view(up, device, mode="nvfp4")
    down_codes, down_scales = _nvfp4_projection_view(down, device, mode="nvfp4")
    if not torch.equal(gate.global_scales, up.global_scales):
        raise ValueError("FlashInfer SM12x PDL requires equal gate/up global scales per expert.")
    activation = api.SwiGLU()
    backend = api.SM12xNvfp4Config()
    view = backend.prepare_weights(
        torch.cat((up_codes, gate_codes), dim=1),
        torch.cat((up_scales, gate_scales), dim=1).view(torch.float8_e4m3fn),
        gate.global_scales, down_codes, down_scales.view(torch.float8_e4m3fn), down.global_scales,
        num_local_experts=experts, hidden_size=hidden, intermediate_size=intermediate,
        activation=activation, source_format="modelopt", device=device,
    )
    weights = api.MoEWeightPack()
    weights.prepare_for("sm12x_nvfp4", view)
    config = api.MoEConfig(
        routing=api.RoutingConfig(num_experts=experts, top_k=top_k),
        quant=api.QuantConfig(weight=api.QuantFormat.NVFP4, activation=api.QuantFormat.NVFP4),
        experts=api.ExpertConfig(intermediate_size=intermediate), activation=activation,
        backend=api.BackendOptions(candidates=(backend,)),
        execution=api.ExecutionConfig(enable_pdl=True, tune_max_num_tokens=capacity),
    )
    return weights, api.MoELayer(config, device=device)


def _execute_sm12x_pdl(experts, tokens, scores, indices, projections):
    device = tokens.device
    if torch.cuda.get_device_capability(device) not in {(12, 0), (12, 1)}:
        raise RuntimeError("FlashInfer SM12x NVFP4 PDL requires SM120 or SM121.")
    try:
        import flashinfer
        from flashinfer import fused_moe as api
    except (ImportError, OSError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 SM12x NVFP4 PDL is required.") from exc
    fi_base = str(getattr(flashinfer, "__version__", "")).split("+", 1)[0]
    if ((fi_base != "0.7.6" and not fi_base.startswith("0.7.6.post"))
            or not callable(getattr(api, "SM12xNvfp4Config", None))):
        raise RuntimeError("FlashInfer 0.7.6 SM12x NVFP4 PDL is required.")
    version = _source_version(projections)
    stream = int(torch.cuda.current_stream(device).cuda_stream)
    capacity, top_k = tokens.shape[0], indices.shape[1]
    key = (device, version, top_k, capacity)
    runtime = getattr(experts, "_flashinfer_sm12x_pdl_runtime", None)
    if runtime is not None and runtime.key[0] == device and runtime.stream != stream:
        raise RuntimeError("FlashInfer SM12x PDL workspace is bound to a different CUDA stream.")
    if runtime is None or version is None or runtime.key != key:
        experts.__dict__.pop("_flashinfer_sm12x_pdl_runtime", None)
        weights, layer = _build_sm12x_pdl_layer(api, projections, device=device, top_k=top_k, capacity=capacity)
        runtime = _SM12xPDLRuntime(key, stream, weights, layer)
        experts._flashinfer_sm12x_pdl_runtime = runtime
    activations = api.MoEActivationPack(
        hidden_states_q=tokens.contiguous(), hidden_states_scale=None,
        topk_ids=indices.to(torch.int32).contiguous(), topk_weights=scores.float().contiguous(),
    )
    output = runtime.layer(activations, runtime.weights)
    if output.shape != tokens.shape or output.dtype != tokens.dtype or output.device != device:
        raise RuntimeError("FlashInfer SM12x PDL returned an incompatible output.")
    return output


def execute_nvfp4_experts(experts: Any, tokens: torch.Tensor, scores: torch.Tensor,
                          indices: torch.Tensor, *, mode: str,
                          graph_plan: B12xGraphPlan | None = None) -> torch.Tensor:
    """Execute a resident inference-only NVFP4 gated MLP using B12x."""
    if mode not in {"nvfp4", "w4a16", "sm12x_pdl"} or experts._quant_format != "nvfp4":
        raise RuntimeError("FlashInfer NVFP4 requires NVFP4 storage and a supported mode.")
    spec = experts.expert_mlp_spec
    if spec.activation != "silu" or not spec.uses_gated_product:
        raise RuntimeError("FlashInfer NVFP4 requires canonical SiLU gated experts.")
    if (experts.expert_lora or experts._routed_adapter_gate is not None
            or experts.has_logical_expert_aliases() or experts.has_ragged_intermediate_widths()
            or experts._physical_weight_provider is not None
            or experts._prototype_calibration_observer is not None
            or experts._whitening_calibration_observer is not None
            or experts._flexmoe_taylor_observer is not None
            or experts.flexmoe_channel_mask_active
            or experts.active_routed_output_observer() is not None
            or experts.active_routed_intermediate_observer() is not None
            or getattr(experts, "_temporal_expert_run", None) is not None):
        raise RuntimeError("FlashInfer NVFP4 does not support expert LoRA, remapping, masks, observers, or streaming.")
    if tokens.ndim != 2 or tokens.dtype != torch.bfloat16 or tokens.device.type != "cuda":
        raise ValueError("FlashInfer NVFP4 requires CUDA BF16 [tokens, hidden] activations.")
    if indices.ndim != 2 or scores.shape != indices.shape or indices.shape[0] != tokens.shape[0]:
        raise ValueError("FlashInfer NVFP4 routes require matching [tokens, top_k] tensors.")
    if indices.device != tokens.device or scores.device != tokens.device:
        raise ValueError("FlashInfer NVFP4 routes and activations must be on the same device.")
    if indices.dtype not in (torch.int32, torch.int64) or not scores.is_floating_point():
        raise ValueError("FlashInfer NVFP4 requires integer expert IDs and floating routing weights.")
    if indices.shape[1] == 0 or tokens.shape[0] == 0:
        raise ValueError("FlashInfer NVFP4 requires at least one token and one route slot.")
    if experts.num_experts > 2**31 - 1 or indices.numel() > 2**31 - 1:
        raise ValueError("FlashInfer NVFP4 expert and route counts must fit in int32.")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer route validation is not supported during CUDA graph capture.")
    if bool(((indices < -1) | (indices >= experts.num_experts)).any().item()):
        raise ValueError("FlashInfer expert IDs must be -1 or a valid expert index.")
    projections = tuple(_source_nvfp4_projection(experts, role) for role in ("gate", "up", "down"))
    gate = projections[0]
    if gate.shape[0] != experts.num_experts or gate.shape[2] != int(tokens.shape[1]):
        raise ValueError("FlashInfer NVFP4 expert geometry does not match the input MLP.")
    top_k = int(indices.shape[1])
    if nvfp4_preparation_bytes(gate.shape, int(tokens.shape[0]), top_k) > _MAX_NVFP4_PREPARATION_BYTES:
        raise RuntimeError("FlashInfer NVFP4 preparation estimate exceeds 4 GiB.")
    if mode == "sm12x_pdl":
        if graph_plan is not None:
            raise RuntimeError("FlashInfer SM12x PDL does not support Mirai CUDA Graph replay.")
        return _execute_sm12x_pdl(experts, tokens, scores, indices, projections)
    wrapper_type, convert = _flashinfer_api(tokens.device)
    if graph_plan is not None:
        result = graph_plan.try_run(experts, tokens, scores, indices, projections, mode=mode,
                                    wrapper_type=wrapper_type, convert=convert)
        if result is not None:
            return result
    version = _source_version(projections)
    stream = int(torch.cuda.current_stream(tokens.device).cuda_stream)
    runtime = getattr(experts, "_flashinfer_nvfp4_runtime", None)
    if runtime is not None and runtime.device == tokens.device and runtime.stream != stream:
        raise RuntimeError("FlashInfer NVFP4 workspace is bound to a different CUDA stream.")
    if (runtime is None or runtime.device != tokens.device or version is None
            or runtime.source_version != version or runtime.top_k != top_k or runtime.mode != mode
            or runtime.capacity < int(tokens.shape[0])):
        experts.__dict__.pop("_flashinfer_nvfp4_runtime", None)
        runtime = None
        pack = prepare_nvfp4_pack(*projections, device=tokens.device, convert_scales=convert, mode=mode)
        wrapper = wrapper_type(
            num_experts=pack.experts, top_k=top_k, hidden_size=pack.hidden,
            intermediate_size=pack.intermediate, quant_mode=mode, source_format="modelopt",
            use_cuda_graph=True, max_num_tokens=int(tokens.shape[0]), device=str(tokens.device),
        )
        runtime = _NVFP4Runtime(tokens.device, stream, version, top_k, int(tokens.shape[0]), mode, pack, wrapper)
        experts._flashinfer_nvfp4_runtime = runtime
    pack = runtime.pack
    kwargs = {"w1_alpha": pack.w1_alpha, "w2_alpha": pack.w2_alpha}
    if mode == "nvfp4":
        # Unit input scales leave the stored dequantization alphas unchanged.
        kwargs.update(input_global_scale=pack.activation_scale, fc2_input_scale=pack.activation_scale)
    output = runtime.wrapper.run(
        tokens.contiguous(), pack.w1, pack.w1_scales, pack.w2, pack.w2_scales,
        indices.to(torch.int32).contiguous(), scores.float().contiguous(), **kwargs,
    )
    return output.clone()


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
                           indices: torch.Tensor, *,
                           graph_plan: B12xGraphPlan | None = None) -> torch.Tensor:
    """Execute a resident inference-only MXFP4 expert MLP using B12x."""
    if experts._quant_format != "mxfp4":
        raise RuntimeError("FlashInfer currently supports only Mirai MXFP4 expert storage.")
    spec = experts.expert_mlp_spec
    if spec.activation != "silu" or not spec.uses_gated_product:
        raise RuntimeError("FlashInfer requires canonical SiLU gated experts; SwiGLU7 is unsupported.")
    if experts._routed_adapter_gate is not None:
        raise RuntimeError("FlashInfer does not support routed adapter gates.")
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
    projections = tuple(_source_projection(experts, role) for role in ("gate", "up", "down"))
    if experts.expert_lora:
        if graph_plan is not None:
            raise RuntimeError("FlashInfer graph replay does not support expert LoRA.")
        bgmv = _bgmv_api(tokens.device)
        for projection in projections:
            _projection_view(projection, tokens.device)
        gate, up, down = projections
        if (gate.shape != up.shape or gate.shape[0] != experts.num_experts
                or down.shape != (gate.shape[0], gate.shape[2], gate.shape[1])
                or gate.shape[2] != int(tokens.shape[1])):
            raise ValueError("FlashInfer BGMV expert projection shapes do not match the input MLP.")
        _validate_bgmv_adapters(experts)
        return _execute_bgmv_lora(experts, tokens, scores, indices, bgmv)
    wrapper_type, convert = _flashinfer_api(tokens.device)
    if graph_plan is not None:
        if (experts.num_experts > 2**31 - 1 or indices.numel() > 2**31 - 1
                or projections[0].shape[0] != experts.num_experts
                or projections[0].shape[2] != int(tokens.shape[1])):
            raise ValueError("FlashInfer graph expert geometry or int32 route count is invalid.")
        result = graph_plan.try_run(experts, tokens, scores, indices, projections, mode="mxfp4",
                                    wrapper_type=wrapper_type, convert=convert)
        if result is not None:
            return result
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
