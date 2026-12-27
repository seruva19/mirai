"""Editing denoiser and causal video KV cache."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.models.attention_backends import dispatch_attention

from .ops import (
    GroupedNVFP4MLP,
    NVFP4Linear,
    SignMagW4A8Linear,
    TP4EmulatedGroupedW4A8MLP,
    TP4EmulatedRouter,
    TP4EmulatedW4A8Linear,
    _FP32ScaleModule,
    _SegmentedLinear,
    _route_assignments,
    _route_assignments_device,
    _triton_enabled,
    normalize_nvfp4_scale_rule,
    pad_w4_shard_width,
)
from .rotary import apply_rotary_emb_3d, build_temporal_rope_phases, build_video_rope_phases

KV = tuple[torch.Tensor, torch.Tensor]
_ADALN_TIMESTEPS = (0.0, 0.75, 1.0)
_KV_CACHE_QUANT_MODES = frozenset({"disabled", "int8", "int4"})


@dataclass(frozen=True)
class QuantizedKVTensor:
    """Compact symmetric per-token-per-head quantized KV tensor."""

    data: torch.Tensor
    scale: torch.Tensor
    dtype: torch.dtype
    bits: int
    last_dim: int

    @property
    def nbytes(self) -> int:
        return (
            self.data.numel() * self.data.element_size()
            + self.scale.numel() * self.scale.element_size()
        )


_StoredKV = tuple[torch.Tensor, torch.Tensor] | tuple[QuantizedKVTensor, QuantizedKVTensor]


def quantize_kv_tensor(tensor: torch.Tensor, bits: int) -> QuantizedKVTensor:
    """Quantize a KV tensor along its head dimension using symmetric int8 or packed int4."""
    if bits not in {4, 8}:
        raise ValueError(f"KV cache quantization bits must be 4 or 8; got {bits}.")
    if tensor.ndim < 1 or tensor.shape[-1] == 0:
        raise ValueError("KV cache quantization requires a non-empty head dimension.")
    last_dim = int(tensor.shape[-1])
    if tensor.numel() == 0:
        if bits == 8:
            data = torch.empty(tensor.shape, dtype=torch.int8, device=tensor.device)
        else:
            packed_dim = (last_dim + 1) // 2
            data = torch.empty((*tensor.shape[:-1], packed_dim), dtype=torch.uint8, device=tensor.device)
        scale = torch.empty((*tensor.shape[:-1], 1), dtype=torch.float32, device=tensor.device)
        return QuantizedKVTensor(data=data, scale=scale, dtype=tensor.dtype, bits=bits, last_dim=last_dim)
    fp32 = tensor.detach().float()
    amax = fp32.abs().amax(dim=-1, keepdim=True)
    if bits == 8:
        scale = (amax / 127.0).clamp_min(1e-8).contiguous()
        q = torch.round(fp32 / scale).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        return QuantizedKVTensor(data=q, scale=scale, dtype=tensor.dtype, bits=8, last_dim=last_dim)
    scale = (amax / 7.0).clamp_min(1e-8).contiguous()
    q = torch.round(fp32 / scale).clamp(-7.0, 7.0).to(torch.int16) + 8
    if last_dim % 2:
        q = F.pad(q, (0, 1), value=8)
    packed = ((q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)).to(torch.uint8).contiguous()
    return QuantizedKVTensor(data=packed, scale=scale, dtype=tensor.dtype, bits=4, last_dim=last_dim)


def dequantize_kv_tensor(value: QuantizedKVTensor) -> torch.Tensor:
    """Restore a QuantizedKVTensor to its original floating-point dtype."""
    if value.data.numel() == 0:
        return torch.empty(
            (*value.data.shape[:-1], value.last_dim), dtype=value.dtype, device=value.data.device
        )
    if value.bits == 8:
        return (value.data.float() * value.scale).to(value.dtype)
    if value.bits == 4:
        lo = (value.data & 0x0F).to(torch.int8) - 8
        hi = ((value.data >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).flatten(-2)[..., : value.last_dim]
        return (unpacked.float() * value.scale).to(value.dtype)
    raise ValueError(f"Unsupported QuantizedKVTensor bit width: {value.bits}.")


@dataclass
class ViduS3BackboneConfig:
    hidden_size: int = 4096
    num_heads: int = 32
    head_dim: int = 128
    num_layers: int = 29
    dense_ffn_dim: int = 24576
    num_experts: int = 256
    top_k: int = 8
    expert_hidden_dim: int = 1920
    caption_dim: int = 3584
    latent_channels: int = 48
    patch_size: tuple[int, int, int] = (1, 1, 1)
    tp_size: int = 4
    gemm_backend: str = "w4a8"
    nvfp4_scale_rule: str = "standard"
    sink_frames: int = 1
    cache_frames: int = 7
    kv_cache_quantization: str = "disabled"
    euler_timesteps: tuple[float, ...] = (1.0, 0.75, 0.0)
    attention_backend: str = "auto"
    router_hidden: int | None = None
    condition_ffn_hidden_size: int | None = None
    caption_length: int | None = None

    def __post_init__(self):
        if self.condition_ffn_hidden_size is None:
            self.condition_ffn_hidden_size = (
                16320 if self.hidden_size == 4096 else self.dense_ffn_dim
            )
        if self.condition_ffn_hidden_size < 1:
            raise ValueError("Condition FFN width must be positive")
        if self.num_heads <= 0 or self.hidden_size % self.num_heads:
            raise ValueError("Hidden size must divide evenly into attention heads")
        if self.head_dim == 128 and self.hidden_size != self.num_heads * self.head_dim:
            self.head_dim = self.hidden_size // self.num_heads
        if self.num_heads * self.head_dim != self.hidden_size or self.head_dim % 2:
            raise ValueError("Expected an even head_dim and hidden_size = num_heads * head_dim")
        self.gemm_backend = str(self.gemm_backend).strip().lower()
        if self.gemm_backend not in {"bf16", "w4a8", "nvfp4"}:
            raise ValueError("Expected a bf16, w4a8, or nvfp4 GEMM backend")
        self.nvfp4_scale_rule = normalize_nvfp4_scale_rule(self.nvfp4_scale_rule)
        self.kv_cache_quantization = str(self.kv_cache_quantization or "disabled").strip().lower()
        if self.kv_cache_quantization not in _KV_CACHE_QUANT_MODES:
            raise ValueError("Expected kv_cache_quantization in {'disabled', 'int8', 'int4'}")
        if self.gemm_backend == "nvfp4" and any(
            dim % 16
            for dim in (
                self.hidden_size,
                self.dense_ffn_dim,
                self.condition_ffn_hidden_size,
                self.expert_hidden_dim,
            )
        ):
            raise ValueError("NVFP4 backend requires hidden and FFN dimensions divisible by 16")
        if self.tp_size < 1 or self.gemm_backend == "w4a8" and self.num_heads % self.tp_size:
            raise ValueError("Quantized attention requires evenly distributed heads across ranks")
        if self.router_hidden is None:
            self.router_hidden = self.hidden_size // self.tp_size
        if self.caption_length is None:
            self.caption_length = self.hidden_size
        if min(self.router_hidden, self.caption_length) < 1:
            raise ValueError("Router width and caption length must be positive")
        if self.num_layers < 1 or len(self.patch_size) != 3 or min(self.patch_size) < 1:
            raise ValueError("Expected positive layer count and a positive T/H/W patch size")
        if not 0 <= self.sink_frames <= self.cache_frames:
            raise ValueError("Expected 0 <= sink_frames <= cache_frames")


class ViduS3KVCache:
    """Static per-layer context plus committed video frames, in chronological order."""

    def __init__(
        self,
        num_layers: int,
        sink_frames: int = 1,
        cache_frames: int = 7,
        *,
        quantization: str = "disabled",
    ):
        if num_layers < 1 or not 0 <= sink_frames <= cache_frames:
            raise ValueError("Invalid cache layer count or frame limits")
        resolved_quant = str(quantization or "disabled").strip().lower()
        if resolved_quant not in _KV_CACHE_QUANT_MODES:
            raise ValueError("Expected KV cache quantization in {'disabled', 'int8', 'int4'}")
        self.sink_frames = sink_frames
        self.cache_frames = cache_frames
        self.quantization = resolved_quant
        self._quant_bits = 8 if resolved_quant == "int8" else (4 if resolved_quant == "int4" else 0)
        self.reference_kv: list[_StoredKV | None] = [None] * num_layers
        self.caption_kv: list[_StoredKV | None] = [None] * num_layers
        self.history: list[list[_StoredKV]] = [[] for _ in range(num_layers)]
        self._frame_ids: list[list[int]] = [[] for _ in range(num_layers)]
        self._last_frame_ids = [-1] * num_layers
        self._evictions = [0] * num_layers
        self._prefilled = False
        self._source_frame: int | None = None
        self._source_kv: list[_StoredKV] = []

    def _pack_kv(self, k: torch.Tensor, v: torch.Tensor, *, detach: bool = True) -> _StoredKV:
        if self._quant_bits:
            if not detach:
                raise ValueError(
                    "Quantized KV cache is inference-only and cannot preserve autograd graphs"
                )
            return (quantize_kv_tensor(k, self._quant_bits), quantize_kv_tensor(v, self._quant_bits))
        k_stored = k.detach().contiguous() if detach else k.contiguous()
        v_stored = (v.detach() if detach else v).clone(memory_format=torch.contiguous_format)
        return (k_stored, v_stored)

    @staticmethod
    def _unpack_kv(entry: _StoredKV) -> KV:
        k, v = entry
        if isinstance(k, QuantizedKVTensor):
            return (dequantize_kv_tensor(k), dequantize_kv_tensor(v))
        return (k, v)

    @staticmethod
    def _entry_nbytes(entry: _StoredKV) -> int:
        k, v = entry
        if isinstance(k, QuantizedKVTensor):
            return k.nbytes + v.nbytes
        return k.numel() * k.element_size() + v.numel() * v.element_size()

    def kv_memory_bytes(self) -> int:
        total = 0
        for slot in self.reference_kv:
            if slot is not None:
                total += self._entry_nbytes(slot)
        for slot in self.caption_kv:
            if slot is not None:
                total += self._entry_nbytes(slot)
        for layer_frames in self.history:
            for slot in layer_frames:
                total += self._entry_nbytes(slot)
        for slot in self._source_kv:
            total += self._entry_nbytes(slot)
        return total

    def set_static_kv(
        self,
        layer_idx: int,
        reference_kv: KV | None,
        caption_kv: KV | None,
    ) -> None:
        self.reference_kv[layer_idx] = (
            None if reference_kv is None else self._pack_kv(*reference_kv, detach=True)
        )
        self.caption_kv[layer_idx] = (
            None if caption_kv is None else self._pack_kv(*caption_kv, detach=True)
        )

    def get_static_kv(self, layer_idx: int) -> list[KV]:
        result: list[KV] = []
        for slot in (self.reference_kv[layer_idx], self.caption_kv[layer_idx]):
            if slot is not None:
                result.append(self._unpack_kv(slot))
        return result

    def set_source_kv(self, frame_index: int, source_kvs: Sequence[KV]) -> None:
        self._source_frame = frame_index
        if self._quant_bits:
            self._source_kv = [self._pack_kv(*kv, detach=True) for kv in source_kvs]
        else:
            self._source_kv = list(source_kvs)

    def clear_source_kv(self) -> None:
        self._source_frame = None
        self._source_kv = []

    def get_source_kv(self, layer_idx: int) -> KV | None:
        if layer_idx >= len(self._source_kv):
            return None
        return self._unpack_kv(self._source_kv[layer_idx])

    def get_history_kv(self, layer_idx: int, start: int = 0, stop: int | None = None) -> list[KV]:
        entries = self.history[layer_idx][start:stop]
        if not self._quant_bits:
            return list(entries)  # type: ignore[arg-type]
        return [self._unpack_kv(entry) for entry in entries]

    @property
    def eviction_count(self) -> int:
        return self._evictions[0]

    @property
    def committed_frame_ids(self) -> list[int]:
        return self._frame_ids[0].copy()

    @property
    def history_frame_indices(self) -> list[int]:
        return self.committed_frame_ids

    def commit_frame(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        frame_index=None,
        detach: bool = True,
    ):
        previous = self._last_frame_ids[layer_idx]
        index = previous + 1 if frame_index is None else frame_index
        if index <= previous:
            raise ValueError("Frame commits must be strictly chronological")
        stored = self._pack_kv(k, v, detach=detach)
        self._last_frame_ids[layer_idx] = index
        frames = self.history[layer_idx]
        indices = self._frame_ids[layer_idx]
        frames.append(stored)
        indices.append(index)
        if len(frames) > self.cache_frames:
            del frames[self.sink_frames]
            del indices[self.sink_frames]
            self._evictions[layer_idx] += 1


class CaptionEmbedding(_FP32ScaleModule):
    _fp32_buffers = ("y_embedding",)

    def __init__(self, caption_dim, hidden_size, *, caption_length=None, device=None, dtype=None):
        super().__init__()
        self.y_proj = nn.Linear(caption_dim, hidden_size, device=device, dtype=dtype)
        self.register_buffer(
            "y_embedding",
            torch.zeros(
                hidden_size if caption_length is None else caption_length,
                caption_dim,
                device=device,
                dtype=torch.float32,
            ),
        )

    @property
    def proj(self):
        return self.y_proj

    def forward(self, caption_embeds):
        if caption_embeds.ndim != 3:
            raise ValueError("Caption embeddings must have shape [B, S, C]")
        if caption_embeds.shape[1] == 0:
            caption_embeds = (
                self.y_embedding[:1].unsqueeze(0).expand(caption_embeds.shape[0], -1, -1)
            )
        return self.proj(caption_embeds.to(self.proj.weight.dtype))


class _TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size, *, device, dtype):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, device=device, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, device=device, dtype=dtype)
        self.register_buffer("adaln_table", None, persistent=False)

    def forward(self, timestep):
        index = torch.arange(128, device=timestep.device, dtype=torch.float32)
        frequencies = torch.exp(-math.log(10000.0) * index / 128)
        phase = (timestep.float() * 1000.0)[:, None] * frequencies
        sinusoid = torch.cat((phase.cos(), phase.sin()), dim=-1)
        return self.linear2(F.silu(self.linear1(sinusoid.to(self.linear1.weight.dtype))))

    @torch.no_grad()
    def precompute(self):
        grid = torch.tensor(_ADALN_TIMESTEPS, device=self.linear1.weight.device)
        self.adaln_table = torch.cat([self(point[None]) for point in grid])

    def table_index(self, timestep):
        if (
            self.adaln_table is not None
            and not self.training
            and not torch.is_grad_enabled()
            and isinstance(timestep, (int, float))
            and timestep in _ADALN_TIMESTEPS
        ):
            return _ADALN_TIMESTEPS.index(timestep)
        return None

    def train(self, mode=True):
        if mode:
            self.adaln_table = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.adaln_table = None
        super()._load_from_state_dict(*args, **kwargs)


class _AdaLN(nn.Module):
    def __init__(self, hidden, *, device, dtype):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden, device=device, dtype=dtype)
        self.register_buffer("table", None, persistent=False)

    def forward(self, condition, table_index=None, *, selector=None):
        if table_index is not None and self.table is not None:
            modulation = self.table[table_index].expand(condition.shape[0], -1)
        else:
            modulation = self.modulate_proj(F.silu(condition))
        if selector is not None:
            modulation = _select_condition(modulation, selector)
        attn_scale, attn_gate, mlp_scale, mlp_gate = modulation.chunk(4, dim=-1)
        return 1 + attn_scale, attn_gate.tanh(), 1 + mlp_scale, mlp_gate.tanh()

    @torch.no_grad()
    def precompute(self, conditions):
        self.table = torch.cat([self.modulate_proj(F.silu(point[None])) for point in conditions])


class _DenseMLP(nn.Module):
    def __init__(self, config, width, *, device, dtype, tp_size=None):
        super().__init__()
        hidden = config.hidden_size
        if config.gemm_backend == "w4a8" and tp_size is not None:
            logical_width = width
            padded_width = tp_size * pad_w4_shard_width(width, tp_size)
            self.linear_fc1 = TP4EmulatedW4A8Linear(
                hidden,
                padded_width,
                tp_size=tp_size,
                logical_out_features=logical_width,
                device=device,
            )
            self.linear_fc2 = TP4EmulatedW4A8Linear(
                padded_width,
                hidden,
                tp_mode="row",
                tp_size=tp_size,
                logical_in_features=logical_width,
                device=device,
            )
        else:

            def linear(in_features, out_features):
                if config.gemm_backend == "w4a8":
                    return SignMagW4A8Linear(in_features, out_features, device=device)
                if config.gemm_backend == "nvfp4":
                    return NVFP4Linear(
                        in_features,
                        out_features,
                        nvfp4_scale_rule=config.nvfp4_scale_rule,
                        device=device,
                    )
                return nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)

            self.linear_fc1 = linear(hidden, width)
            self.linear_fc2 = linear(width, hidden)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class _FloatExperts(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        shape = (config.num_experts, config.expert_hidden_dim, config.hidden_size)
        self.fc1 = nn.Parameter(torch.empty(shape, device=device, dtype=dtype))
        self.fc2 = nn.Parameter(
            torch.empty(
                (shape[0], shape[2], shape[1]),
                device=device,
                dtype=dtype,
            )
        )
        nn.init.uniform_(self.fc1, -(shape[2] ** -0.5), shape[2] ** -0.5)
        nn.init.uniform_(self.fc2, -(shape[1] ** -0.5), shape[1] ** -0.5)

    def forward(self, x, indices, weights, *, adapter=None):
        flat = x.reshape(-1, x.shape[-1])
        if indices.numel() and _triton_enabled(flat, None):
            rows, order, schedule = _route_assignments_device(indices, self.fc1.shape[0], x.device)
            routed = flat.index_select(0, rows)
            def project(value, weight):
                operand = weight if weight.requires_grad else weight.detach()
                return _SegmentedLinear.apply(value.to(weight.dtype), operand, *schedule[1:-1])

            fc1 = partial(project, weight=self.fc1)
            fc2 = partial(project, weight=self.fc2)
            result = (
                fc2(F.gelu(fc1(routed)))
                if adapter is None
                else adapter(routed, ((fc1, fc2),), device_schedule=schedule[:-1])
            )
            return TP4EmulatedGroupedW4A8MLP._combine(x, flat, rows, order, result.float(), weights)
        rows, order, ids, offsets = _route_assignments(indices)
        routed = flat.index_select(0, rows)
        host_ids, bounds = ids.tolist(), offsets.tolist()
        if not host_ids:
            return x
        if adapter is None:
            result = torch.cat([
                F.linear(F.gelu(F.linear(routed[start:end], self.fc1[expert])), self.fc2[expert])
                for expert, start, end in zip(host_ids, bounds, bounds[1:])
            ])
        else:
            def project(value, weight):
                return torch.cat([
                    F.linear(value[start:end], weight[expert].detach())
                    for expert, start, end in zip(host_ids, bounds, bounds[1:])
                ])

            result = adapter(
                routed, ((partial(project, weight=self.fc1), partial(project, weight=self.fc2)),),
                host_segments=(host_ids, bounds),
            )
        return TP4EmulatedGroupedW4A8MLP._combine(x, flat, rows, order, result.float(), weights)


def _rms_norm(x):
    fp32 = x.float()
    return (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)


def _select_condition(modulation, selector):
    if selector is None:
        return modulation.unsqueeze(1)
    if selector.ndim == 1:
        return modulation.index_select(1, selector)
    return modulation.gather(1, selector.unsqueeze(-1).expand(-1, -1, modulation.shape[-1]))


def _attention_norm(norm, x):
    if torch.is_grad_enabled() and x.requires_grad and not norm.weight.requires_grad:
        # Residency can rebind the parameter's storage before backward.
        return F.rms_norm(x, norm.normalized_shape, norm.weight.detach(), norm.eps)
    return norm(x)


class _VideoSelfAttention(nn.Module):
    def __init__(self, config, *, update_caption, device, dtype):
        super().__init__()
        hidden = config.hidden_size
        if config.gemm_backend == "w4a8":
            self.x_qkv = TP4EmulatedW4A8Linear(
                hidden, 3 * hidden, tp_size=config.tp_size, device=device
            )
            self.c_qkv = TP4EmulatedW4A8Linear(
                hidden, 3 * hidden, tp_size=config.tp_size, device=device
            )
            self.x_proj = SignMagW4A8Linear(hidden, hidden, device=device)
            if update_caption:
                self.c_proj = SignMagW4A8Linear(hidden, hidden, device=device)
        elif config.gemm_backend == "nvfp4":
            self.x_qkv = NVFP4Linear(
                hidden, 3 * hidden, nvfp4_scale_rule=config.nvfp4_scale_rule, device=device
            )
            self.c_qkv = NVFP4Linear(
                hidden, 3 * hidden, nvfp4_scale_rule=config.nvfp4_scale_rule, device=device
            )
            self.x_proj = NVFP4Linear(
                hidden, hidden, nvfp4_scale_rule=config.nvfp4_scale_rule, device=device
            )
            if update_caption:
                self.c_proj = NVFP4Linear(
                    hidden, hidden, nvfp4_scale_rule=config.nvfp4_scale_rule, device=device
                )
        else:
            self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False, device=device, dtype=dtype)
            self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, device=device, dtype=dtype)
            self.x_proj = nn.Linear(hidden, hidden, bias=False, device=device, dtype=dtype)
            if update_caption:
                self.c_proj = nn.Linear(hidden, hidden, bias=False, device=device, dtype=dtype)
        self.q_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)
        self.k_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)
        self.c_q_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)
        self.c_k_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)


class _MoEMLP(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        hidden = config.hidden_size
        self.router = TP4EmulatedRouter(
            hidden,
            config.router_hidden,
            config.num_experts,
            config.top_k,
            config.tp_size,
            device=device,
        ).to(dtype=dtype)
        if config.gemm_backend == "w4a8":
            self.experts = TP4EmulatedGroupedW4A8MLP(
                hidden, config.expert_hidden_dim, config.num_experts, config.tp_size, device=device
            )
        elif config.gemm_backend == "nvfp4":
            self.experts = GroupedNVFP4MLP(
                hidden,
                config.expert_hidden_dim,
                config.num_experts,
                nvfp4_scale_rule=config.nvfp4_scale_rule,
                device=device,
            )
        else:
            self.experts = _FloatExperts(config, device=device, dtype=dtype)

    def forward(self, x, *, routes=None):
        indices, weights, _ = self.router(x) if routes is None else self.router(x, routes=routes)
        return self.experts(x, indices, weights)


class _ViduBlock(nn.Module):
    def __init__(self, config, layer_idx, *, device, dtype):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        quantized = config.gemm_backend == "w4a8"
        update_caption = layer_idx + 1 < config.num_layers
        self.self_attention = _VideoSelfAttention(
            config, update_caption=update_caption, device=device, dtype=dtype
        )
        self.x_adamod = _AdaLN(hidden, device=device, dtype=dtype)
        self.c_adamod = _AdaLN(hidden, device=device, dtype=dtype)
        if update_caption:
            self.c_mlp = _DenseMLP(
                config,
                config.condition_ffn_hidden_size,
                device=device,
                dtype=dtype,
                tp_size=config.tp_size if quantized else None,
            )
        if layer_idx == 0:
            self.x_mlp = _DenseMLP(config, config.dense_ffn_dim, device=device, dtype=dtype)
        else:
            self.x_mlp = _MoEMLP(config, device=device, dtype=dtype)

    def _project(self, x, condition, *, caption=False, table_index=None):
        attn = self.self_attention
        adaln, projection = (self.c_adamod, attn.c_qkv) if caption else (self.x_adamod, attn.x_qkv)
        modulation = tuple(part.unsqueeze(1) for part in adaln(condition, table_index))
        qkv = projection(_rms_norm(x) * modulation[0])
        heads, width = self.config.num_heads, self.config.head_dim
        q, k, v = qkv.unflatten(-1, (heads, 3, width)).unbind(dim=-2)
        q_norm, k_norm = (
            (attn.c_q_layernorm, attn.c_k_layernorm)
            if caption
            else (attn.q_layernorm, attn.k_layernorm)
        )
        return _attention_norm(q_norm, q), _attention_norm(k_norm, k), v, modulation

    def _finish(self, x, attention, modulation, *, caption=False, token_merge=None):
        attn = self.self_attention
        proj, mlp = (attn.c_proj, self.c_mlp) if caption else (attn.x_proj, self.x_mlp)
        _, attn_gate, mlp_scale, mlp_gate = modulation
        x = x + _rms_norm(proj(attention.flatten(-2))) * attn_gate
        inputs = _rms_norm(x) * mlp_scale
        if token_merge is None:
            output = mlp(inputs)
        else:
            merged = token_merge.merge(inputs)
            output = mlp(merged, routes=token_merge.routes) if isinstance(mlp, _MoEMLP) else mlp(merged)
            output = token_merge.restore(output)
        return x + _rms_norm(output) * mlp_gate

    def _attention(self, q, context, *, self_attention=False):
        if len(context) == 1:
            keys, values = context[0]
        else:
            keys, values = (torch.cat(parts, dim=1) for parts in zip(*context))
        return dispatch_attention(
            q,
            keys,
            values,
            backend=self.config.attention_backend,
            training=self.training,
            self_attention=self_attention,
        )

    def _prefill(self, refs, caption, condition, rope, segment, *, update_context, table_index):
        cq, ck, cv, cm = self._project(caption, condition, caption=True, table_index=table_index)
        caption_kv = (ck, cv.clone(memory_format=torch.contiguous_format))
        if refs is None:
            reference_kv = (ck[:, :0], cv[:, :0].clone(memory_format=torch.contiguous_format))
        else:
            rq, rk, rv, rm = self._project(refs, condition, table_index=table_index)
            rq = apply_rotary_emb_3d(apply_rotary_emb_3d(rq, rope), segment, low_precision=True)
            rk = apply_rotary_emb_3d(apply_rotary_emb_3d(rk, rope), segment, low_precision=True)
            reference_kv = (rk, rv.clone(memory_format=torch.contiguous_format))
            if update_context:
                refs = self._finish(refs, self._attention(rq, [reference_kv, caption_kv]), rm)
        if update_context:
            caption = self._finish(
                caption, self._attention(cq, [caption_kv], self_attention=True), cm, caption=True
            )
        return refs, caption, reference_kv, caption_kv

    def forward(
        self,
        x,
        condition,
        rope,
        *,
        caption=None,
        update_context=False,
        table_index=None,
        history=(),
        static_context=(),
        source=None,
        source_segment=None,
        target_rope=None,
        source_kv=None,
        clean_condition=None,
        clean_table_index=None,
        cache_rotated=False,
        token_merge=None,
    ):
        if caption is not None:
            return self._prefill(
                x,
                caption,
                condition,
                rope,
                source_segment,
                update_context=update_context,
                table_index=table_index,
            )
        if source is not None:
            sq, sk, sv, sm = self._project(source, clean_condition, table_index=clean_table_index)
            sq = apply_rotary_emb_3d(
                apply_rotary_emb_3d(sq, rope), source_segment, low_precision=True
            )
            sk = apply_rotary_emb_3d(
                apply_rotary_emb_3d(sk, rope), source_segment, low_precision=True
            )
            source_kv = (sk, sv.clone(memory_format=torch.contiguous_format))
            source = self._finish(source, self._attention(sq, [source_kv], self_attention=True), sm)
        q, normalized_k, v, modulation = self._project(x, condition, table_index=table_index)
        if target_rope is not None:
            rope = target_rope
        q = apply_rotary_emb_3d(q, rope)
        k = apply_rotary_emb_3d(normalized_k, rope)
        context = [*history, (k, v)]
        if source_kv is not None:
            context.append(source_kv)
        context.extend(static_context)
        attention = self._attention(q, context, self_attention=len(context) == 1)
        return (
            self._finish(x, attention, modulation, token_merge=token_merge),
            (k if cache_rotated else normalized_k, v),
            source,
            source_kv,
        )


class _FinalLayer(nn.Module):
    def __init__(self, hidden, patch_width, *, device, dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden, device=device, dtype=dtype)
        )
        self.linear = nn.Linear(hidden, patch_width, device=device, dtype=dtype)
        self.register_buffer("table", None, persistent=False)

    def forward(self, x, condition, table_index=None, *, selector=None):
        if table_index is not None and self.table is not None:
            modulation = self.table[table_index].expand(condition.shape[0], -1)
        else:
            modulation = self.adaln_modulation(condition)
        if getattr(self, "_mirai_fused_dit", False):
            from mirai.core.models.fused_dit_triton import fused_rmsnorm_adaln_modulate

            return self.linear(fused_rmsnorm_adaln_modulate(
                x, None, _select_condition(modulation, selector), None
            ))
        scale = 1 + _select_condition(modulation, selector)
        return self.linear(_rms_norm(x) * scale)

    @torch.no_grad()
    def precompute(self, conditions):
        self.table = self.adaln_modulation(conditions)


class _PatchEmbedding(nn.Sequential):
    def __init__(self, config, *, device, dtype):
        options = {"device": device, "dtype": dtype}
        if tuple(config.patch_size) == (1, 1, 1):
            projection = nn.Linear(config.latent_channels, config.hidden_size, **options)
        else:
            projection = nn.Conv3d(
                config.latent_channels,
                config.hidden_size,
                config.patch_size,
                stride=config.patch_size,
                **options,
            )
        super().__init__(projection, nn.RMSNorm(config.hidden_size, eps=1e-6, **options))

    def forward(self, latent):
        latent = latent.to(self[0].weight.dtype)
        if isinstance(self[0], nn.Linear):
            tokens = latent.permute(0, 2, 3, 4, 1).flatten(1, 3)
            return self[1](self[0](tokens)), latent.shape[-3:]
        patches = self[0](latent)
        return self[1](patches.flatten(2).transpose(1, 2)), patches.shape[-3:]


class ViduS3MoEBackbone(nn.Module):
    """Video velocity model accepting [B, C, T, H, W] latent tensors."""

    def __init__(self, config: ViduS3BackboneConfig | None = None, *, device=None, dtype=None):
        super().__init__()
        self.config = config if config is not None else ViduS3BackboneConfig()
        self.gradient_checkpointing: bool = False
        cfg = self.config
        self.patch_embed = _PatchEmbedding(cfg, device=device, dtype=dtype)
        self.c_embed = CaptionEmbedding(
            cfg.caption_dim,
            cfg.hidden_size,
            caption_length=cfg.caption_length,
            device=device,
            dtype=dtype,
        )
        self.timestep_embed = _TimestepEmbedding(cfg.hidden_size, device=device, dtype=dtype)
        self.vidu_blocks = nn.ModuleList(
            _ViduBlock(cfg, i, device=device, dtype=dtype) for i in range(cfg.num_layers)
        )
        self.final_layer = _FinalLayer(
            cfg.hidden_size,
            cfg.latent_channels * math.prod(cfg.patch_size),
            device=device,
            dtype=dtype,
        )

    def _condition(self, timestep, batch, *, lookup=False):
        index = self.timestep_embed.table_index(timestep) if lookup else None
        if index is not None:
            return self.timestep_embed.adaln_table[index].expand(batch, -1)
        time = torch.as_tensor(
            timestep, device=self.patch_embed[0].weight.device, dtype=torch.float32
        )
        if time.ndim > 1 or time.numel() not in {1, batch}:
            raise ValueError("Expected one timestep per batch item or a scalar")
        return self.timestep_embed(time.reshape(-1).expand(batch))

    def _embed(self, latent):
        if latent.ndim != 5 or any(
            size < patch or size % patch
            for size, patch in zip(latent.shape[-3:], self.config.patch_size)
        ):
            raise ValueError("Expected BCTHW latent dimensions divisible by the patch size")
        return self.patch_embed(latent)

    def _unpatch(self, tokens, grid, condition, dtype, table_index=None):
        batch = tokens.shape[0]
        t, h, w = grid
        pt, ph, pw = self.config.patch_size
        values = self.final_layer(tokens, condition, table_index).reshape(
            batch,
            t,
            h,
            w,
            self.config.latent_channels,
            pt,
            ph,
            pw,
        )
        return (
            values.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(
                batch,
                self.config.latent_channels,
                t * pt,
                h * ph,
                w * pw,
            )
            .to(dtype)
        )

    def _video_tokens(self, target, source, start):
        target_tokens, grid = self._embed(target)
        rope = build_video_rope_phases((grid,), start, self.config.head_dim, target.device)
        if source is None:
            return target_tokens, grid, rope, None, None
        if source.shape != target.shape:
            raise ValueError("Source and target must have identical shapes")
        source_tokens, _ = self._embed(source)
        segment = build_temporal_rope_phases(
            1, 1, self.config.head_dim, source.device, dtype=source_tokens.dtype
        )
        return target_tokens, grid, rope, source_tokens, segment

    def forward(self, hidden_states, timestep, caption_embeds, source_latents=None, mask_plan=None, reference_latents=()):
        if reference_latents is None:
            reference_latents = ()
        if mask_plan is None:
            return self._forward_grid(hidden_states, timestep, caption_embeds, source_latents, reference_latents=reference_latents)
        # Rotary phases are shared across a batch, but each example keeps a different grid.
        return torch.cat([self._forward_grid(hidden_states[i:i+1], timestep[i:i+1],
            caption_embeds[i:i+1], None if source_latents is None else source_latents[i:i+1],
            keep, tuple(ref[i:i+1] for ref in reference_latents)) for i, keep in enumerate(mask_plan.keep_indices)])

    def _forward_grid(self, hidden_states, timestep, caption_embeds, source_latents, keep=None, reference_latents=()):
        x, grid, rope, source, segment = self._video_tokens(hidden_states, source_latents, 0)
        target_rope = None
        if keep is not None:
            x = x.index_select(1, keep)
            target_rope = rope._replace(cos=rope.cos[keep], sin=rope.sin[keep])
        side = getattr(self, "_mirai_ladder_side", None)
        state = None
        condition = self._condition(timestep, x.shape[0])
        static = self._prefill_static(reference_latents, caption_embeds, training=True) if reference_latents else None
        caption = None if static else self.c_embed(caption_embeds)
        clean = self._condition(0.0, x.shape[0])
        policy = getattr(self, "_mirai_token_merge", None)
        plan = policy.grid(grid, [0] * x.shape[0], x.device, keep) if policy and self.training else None
        checkpoint_blocks = self.gradient_checkpointing and torch.is_grad_enabled()
        for i, block in enumerate(self.vidu_blocks):
            update_context = i + 1 < self.config.num_layers
            context = static.get_static_kv(i) if static else None
            if checkpoint_blocks:
                from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

                step = partial(self._block_step, block, rope, target_rope, segment, update_context, token_merge=plan, context=context)
                args = (x, caption, condition, clean)
                if source is not None:
                    args += (source,)
                # Both block calls must complete their residency hooks on replay.
                with set_checkpoint_early_stop(False):
                    outputs = checkpoint(step, *args, use_reentrant=False)
            else:
                outputs = self._block_step(
                    block, rope, target_rope, segment, update_context, x, caption, condition, clean, source, token_merge=plan, context=context
                )
            x, caption = outputs[:2]
            source = outputs[2] if len(outputs) == 3 else None
            if side is not None:
                state = side.tap(i, x, state)
        if side is not None:
            if self._mirai_ladder_side_mode == "standalone":
                x = x.detach()
            x = x + side.finalize(state, target_dtype=x.dtype)
        if keep is not None:
            x = x.new_zeros((1, rope.cos.shape[0], x.shape[-1])).index_copy(1, keep, x)
        return self._unpatch(x, grid, condition, hidden_states.dtype)

    @staticmethod
    def _block_step(block, rope, target_rope, segment, update_context, x, caption, condition, clean, source=None, *, token_merge=None, context=None):
        if context is None:
            _, caption, _, caption_kv = block(
                None, clean, None, caption=caption, update_context=update_context
            )
            context = (caption_kv,)
        x, _, source, _ = block(
            x,
            condition,
            rope,
            static_context=context,
            target_rope=target_rope,
            token_merge=token_merge,
            source=source,
            source_segment=segment,
            clean_condition=clean,
        )
        return (x, caption) if source is None else (x, caption, source)

    @staticmethod
    def _chunk_block_step(
        block,
        rope,
        segment,
        cache_rotated,
        num_history,
        num_static,
        has_source,
        has_reuse_source,
        x,
        condition,
        *extra,
        token_merge=None,
    ):
        pos = 0
        clean_condition = None
        source = None
        reused_source_kv = None
        if has_source:
            clean_condition = extra[pos]
            source = extra[pos + 1]
            pos += 2
        if has_reuse_source:
            reused_source_kv = (extra[pos], extra[pos + 1])
            pos += 2
        history = [
            (extra[pos + 2 * idx], extra[pos + 2 * idx + 1]) for idx in range(num_history)
        ]
        pos += 2 * num_history
        static = [
            (extra[pos + 2 * idx], extra[pos + 2 * idx + 1]) for idx in range(num_static)
        ]
        x_out, current, source_out, source_kv = block(
            x,
            condition,
            rope,
            history=history,
            static_context=static,
            source=source,
            source_segment=segment,
            source_kv=reused_source_kv,
            clean_condition=clean_condition,
            cache_rotated=cache_rotated,
            token_merge=token_merge,
        )
        outputs = [x_out, current[0], current[1]]
        if has_source:
            outputs.extend((source_out, source_kv[0], source_kv[1]))
        return tuple(outputs)

    def _forward_chunk_differentiable(
        self,
        target_latent,
        source_latent,
        timestep,
        *,
        cache: ViduS3KVCache,
        frame_index: int,
        commit_kv: bool,
        checkpoint_blocks: bool,
        reuse_next_step: bool = True,
    ):
        if not cache._prefilled or len(cache.history) != self.config.num_layers:
            raise ValueError("Chunk execution requires a cache prefilled for this layer count")
        if cache.quantization != "disabled":
            raise ValueError(
                "Quantized KV cache is inference-only and cannot be used in differentiable chunk execution"
            )
        if self.config.patch_size[0] != 1 or target_latent.shape[-3] != 1:
            raise ValueError(
                "Causal editing requires one latent frame per temporal patch and chunk"
            )
        if frame_index <= max(cache._last_frame_ids):
            raise ValueError("Chunk index must follow the committed cache history")
        past_frames = len(cache.history[0])
        x, grid, rope, source, segment = self._video_tokens(
            target_latent, source_latent, past_frames
        )
        condition = self._condition(timestep, x.shape[0])
        clean = self._condition(0.0, x.shape[0]) if source is not None else None
        reuse_source = source is None and cache._source_frame == frame_index
        rolling_start = min(cache.sink_frames, past_frames)
        window = build_video_rope_phases(
            ((past_frames - rolling_start, *grid[1:]),),
            cache.sink_frames,
            self.config.head_dim,
            x.device,
        )
        cache_rotated = frame_index < cache.sink_frames
        side = getattr(self, "_mirai_ladder_side", None)
        state = None
        policy = getattr(self, "_mirai_token_merge", None)
        plan = policy.grid(grid, [0] * x.shape[0], x.device) if policy and self.training else None
        pending, source_kvs = [], []
        if checkpoint_blocks:
            from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
        for i, block in enumerate(self.vidu_blocks):
            history = list(cache.history[i][:rolling_start])
            rolling = cache.history[i][rolling_start:]
            if rolling:
                keys, values = (torch.cat(parts, dim=1) for parts in zip(*rolling))
                history.append((apply_rotary_emb_3d(keys, window), values))
            static = [kv for kv in (cache.reference_kv[i], cache.caption_kv[i]) if kv is not None]
            has_source = source is not None
            has_reuse_source = reuse_source and i < len(cache._source_kv)
            extra: list[torch.Tensor] = []
            if has_source:
                assert clean is not None and source is not None
                extra.extend((clean, source))
            if has_reuse_source:
                extra.extend(cache._source_kv[i])
            for hist_k, hist_v in history:
                extra.extend((hist_k, hist_v))
            for stat_k, stat_v in static:
                extra.extend((stat_k, stat_v))
            step = partial(
                self._chunk_block_step,
                block,
                rope,
                segment,
                cache_rotated,
                len(history),
                len(static),
                has_source,
                has_reuse_source,
                token_merge=plan,
            )
            if checkpoint_blocks:
                with set_checkpoint_early_stop(False):
                    outputs = checkpoint(step, x, condition, *extra, use_reentrant=False)
            else:
                outputs = step(x, condition, *extra)
            x = outputs[0]
            current = (outputs[1], outputs[2])
            if has_source:
                source = outputs[3]
                if reuse_next_step and not commit_kv:
                    source_kvs.append((outputs[4], outputs[5]))
            if commit_kv:
                pending.append(current)
            if side is not None:
                state = side.tap(i, x, state)
        if side is not None:
            if self._mirai_ladder_side_mode == "standalone":
                x = x.detach()
            x = x + side.finalize(state, target_dtype=x.dtype)
        output = self._unpatch(x, grid, condition, target_latent.dtype)
        for i, (k, v) in enumerate(pending):
            cache.commit_frame(i, k, v, frame_index=frame_index, detach=False)
        if commit_kv:
            cache._source_frame, cache._source_kv = None, []
        elif reuse_next_step and source_latent is not None:
            cache._source_frame, cache._source_kv = frame_index, source_kvs
        return output

    def forward_causal_single_chunk(
        self, target, timestep, caption, source, *, history, reference_latents=(),
    ):
        """Teacher-force the prefix at the editing commit time (DiffSynth-Studio #1909)."""
        if self.config.kv_cache_quantization != "disabled":
            raise ValueError("Quantized KV cache is inference-only")
        cache = self._prefill_static(reference_latents, caption, training=True)
        index = 0
        if history is not None:
            clean, sources, seed = history
            index = clean.shape[2]
            rng = torch.Generator(device=clean.device).manual_seed(seed)
            with torch.no_grad():
                for j in range(index):
                    frame = clean[:, :, j:j+1]
                    noise = torch.randn(frame.shape, generator=rng, dtype=frame.dtype, device=frame.device)
                    noisy = (0.25 * frame.float() + 0.75 * noise.float()).to(frame.dtype)
                    self.forward_chunk(
                        noisy, sources[:, :, j:j+1], 0.75, cache=cache, frame_index=j, commit_kv=True,
                    )
        return self._forward_chunk_differentiable(
            target, source, timestep, cache=cache, frame_index=index, commit_kv=False,
            checkpoint_blocks=self.gradient_checkpointing and torch.is_grad_enabled(),
            reuse_next_step=False,
        )

    def forward_causal_euler(
        self,
        noisy_latents: torch.Tensor,
        caption_embeds: torch.Tensor,
        source_latents: torch.Tensor | None = None,
        *,
        reference_latents=(),
        timesteps: Sequence[float] | None = None,
    ) -> torch.Tensor:
        """Differentiable causal Euler rollout matching inference KV-history semantics."""
        times = tuple(self.config.euler_timesteps if timesteps is None else timesteps)
        if (
            len(times) < 2
            or not (0 < times[0] <= 1 and times[-1] == 0)
            or any(a <= b for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Expected a strictly descending Euler schedule ending at zero")
        if noisy_latents.ndim != 5 or noisy_latents.shape[2] == 0:
            raise ValueError("Expected nonempty [B, C, T, H, W] noisy latents")
        if source_latents is not None and source_latents.shape != noisy_latents.shape:
            raise ValueError("Source and noisy latents must have identical shapes")
        if self.config.patch_size[0] != 1:
            raise ValueError("Causal editing requires patch_size[0] == 1")
        cfg = self.config
        if cfg.kv_cache_quantization != "disabled":
            raise ValueError(
                "Quantized KV cache is inference-only and cannot be used in differentiable causal Euler training"
            )
        cache = self._prefill_static(reference_latents, caption_embeds, training=True)
        checkpoint_blocks = self.gradient_checkpointing and torch.is_grad_enabled()
        frames = []
        num_frames = int(noisy_latents.shape[2])
        for index in range(num_frames):
            target = noisy_latents[:, :, index : index + 1]
            source_frame = (
                None if source_latents is None else source_latents[:, :, index : index + 1]
            )
            for now, later in zip(times, times[1:]):
                velocity = self._forward_chunk_differentiable(
                    target,
                    source_frame,
                    now,
                    cache=cache,
                    frame_index=index,
                    commit_kv=later == 0.0,
                    checkpoint_blocks=checkpoint_blocks,
                )
                target = (target.float() + (later - now) * velocity.float()).to(target.dtype)
                source_frame = None
            frames.append(target)
        return torch.cat(frames, dim=2)

    @torch.no_grad()
    def precompute_adaln(self):
        """Build fixed-grid AdaLN values from the loaded inference weights."""
        self.timestep_embed.precompute()
        conditions = self.timestep_embed.adaln_table
        for block in self.vidu_blocks:
            block.x_adamod.precompute(conditions)
            block.c_adamod.precompute(conditions)
        self.final_layer.precompute(conditions)

    @torch.no_grad()
    def prefill_editing(
        self,
        ref_latents: Sequence[torch.Tensor],
        caption_embeds: torch.Tensor,
        cache: ViduS3KVCache | None = None,
    ) -> ViduS3KVCache:
        return self._prefill_static(ref_latents, caption_embeds, cache, training=False)

    def _prefill_static(self, ref_latents, caption_embeds, cache=None, *, training):
        checkpoint_blocks = training and self.gradient_checkpointing and torch.is_grad_enabled()
        if checkpoint_blocks:
            from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        cfg = self.config
        if cache is None:
            cache = ViduS3KVCache(
                cfg.num_layers,
                cfg.sink_frames,
                cfg.cache_frames,
                quantization=cfg.kv_cache_quantization,
            )
        if (
            len(cache.history) != cfg.num_layers
            or cache._prefilled
            or max(cache._last_frame_ids) >= 0
        ):
            raise ValueError("Prefill requires a fresh cache with one slot per layer")
        caption = self.c_embed(caption_embeds)
        condition = self._condition(0.0, caption.shape[0], lookup=not training)
        tokens, grids = [], []
        if ref_latents is None:
            ref_latents = ()
        for ref in ref_latents:
            embedded, grid = self._embed(ref)
            tokens.append(embedded)
            grids.append(grid)
        refs = torch.cat(tokens, dim=1) if tokens else None
        rope = build_video_rope_phases(grids, 0, cfg.head_dim, caption.device, pinned=True)
        segment = build_temporal_rope_phases(
            2, 1, cfg.head_dim, caption.device, dtype=caption.dtype
        )
        for i, block in enumerate(self.vidu_blocks):
            step = partial(
                block, source_segment=segment, update_context=i + 1 < cfg.num_layers,
                table_index=None if training else self.timestep_embed.table_index(0.0),
            )
            if checkpoint_blocks:
                with set_checkpoint_early_stop(False):
                    outputs = checkpoint(step, refs, condition, rope, caption=caption, use_reentrant=False)
            else:
                outputs = step(refs, condition, rope, caption=caption)
            refs, caption, reference_kv, caption_kv = outputs
            if training:
                cache.reference_kv[i] = reference_kv if ref_latents else None
                cache.caption_kv[i] = caption_kv
            else:
                cache.set_static_kv(i, reference_kv, caption_kv)
        cache._prefilled = True
        return cache

    @torch.no_grad()
    def forward_chunk(
        self, target_latent, source_latent, timestep, *, cache, frame_index, commit_kv=False
    ):
        if not cache._prefilled or len(cache.history) != self.config.num_layers:
            raise ValueError("Chunk execution requires a cache prefilled for this layer count")
        if self.config.patch_size[0] != 1 or target_latent.shape[-3] != 1:
            raise ValueError(
                "Causal editing requires one latent frame per temporal patch and chunk"
            )
        if frame_index <= max(cache._last_frame_ids):
            raise ValueError("Chunk index must follow the committed cache history")
        past_frames = len(cache.history[0])
        x, grid, rope, source, segment = self._video_tokens(
            target_latent, source_latent, past_frames
        )
        condition = self._condition(timestep, x.shape[0], lookup=True)
        table_index = self.timestep_embed.table_index(timestep)
        clean = self._condition(0.0, x.shape[0], lookup=True) if source is not None else None
        clean_index = self.timestep_embed.table_index(0.0)
        reuse_source = source is None and cache._source_frame == frame_index
        rolling_start = min(cache.sink_frames, past_frames)
        window = build_video_rope_phases(
            ((past_frames - rolling_start, *grid[1:]),),
            cache.sink_frames,
            self.config.head_dim,
            x.device,
        )
        pending, source_kvs = [], []
        for i, block in enumerate(self.vidu_blocks):
            history = cache.get_history_kv(i, 0, rolling_start)
            rolling = cache.get_history_kv(i, rolling_start)
            if rolling:
                keys, values = (torch.cat(parts, dim=1) for parts in zip(*rolling))
                history.append((apply_rotary_emb_3d(keys, window), values))
            static = cache.get_static_kv(i)
            x, current, source, source_kv = block(
                x,
                condition,
                rope,
                history=history,
                static_context=static,
                table_index=table_index,
                source=source,
                source_segment=segment,
                source_kv=cache.get_source_kv(i) if reuse_source else None,
                clean_condition=clean,
                clean_table_index=clean_index,
                cache_rotated=frame_index < cache.sink_frames,
            )
            if source_latent is not None:
                source_kvs.append(source_kv)
            if commit_kv:
                pending.append(current)
        output = self._unpatch(x, grid, condition, target_latent.dtype, table_index)
        for i, (k, v) in enumerate(pending):
            cache.commit_frame(i, k, v, frame_index=frame_index, detach=True)
        if commit_kv:
            cache.clear_source_kv()
        elif source_latent is not None:
            cache.set_source_kv(frame_index, source_kvs)
        return output

    @torch.no_grad()
    def generate_editing_chunks(
        self,
        source_latents,
        ref_latents,
        caption_embeds,
        *,
        generator=None,
        timesteps=None,
        cache: ViduS3KVCache | None = None,
    ):
        times = tuple(self.config.euler_timesteps if timesteps is None else timesteps)
        if (
            len(times) < 2
            or not (0 < times[0] <= 1 and times[-1] == 0)
            or any(a <= b for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Expected a strictly descending Euler schedule ending at zero")
        if source_latents.ndim != 5 or source_latents.shape[2] == 0:
            raise ValueError("Expected nonempty [B, C, T, H, W] source latents")
        cache = self.prefill_editing(ref_latents, caption_embeds, cache=cache)
        frames = []
        for index, source in enumerate(source_latents.split(1, dim=2)):
            target = torch.randn(
                source.shape, generator=generator, device=source.device, dtype=source.dtype
            )
            for now, later in zip(times, times[1:]):
                velocity = self.forward_chunk(
                    target,
                    source,
                    now,
                    cache=cache,
                    frame_index=index,
                    commit_kv=later == 0.0,
                )
                target = (target.float() + (later - now) * velocity.float()).to(target.dtype)
                source = None
            frames.append(target)
        return torch.cat(frames, dim=2)


@torch.no_grad()
def quantize_vidu_s3_backbone_nvfp4(
    backbone: ViduS3MoEBackbone,
    *,
    nvfp4_scale_rule: str = "standard",
) -> ViduS3MoEBackbone:
    """Convert a floating-point ViduS3MoEBackbone into an equivalent NVFP4 backbone."""
    if backbone.config.gemm_backend != "bf16":
        raise ValueError("quantize_vidu_s3_backbone_nvfp4 requires a gemm_backend='bf16' source backbone")
    resolved_scale_rule = normalize_nvfp4_scale_rule(nvfp4_scale_rule)
    src_cfg = backbone.config
    nvfp4_cfg = ViduS3BackboneConfig(
        hidden_size=src_cfg.hidden_size,
        num_heads=src_cfg.num_heads,
        head_dim=src_cfg.head_dim,
        num_layers=src_cfg.num_layers,
        dense_ffn_dim=src_cfg.dense_ffn_dim,
        num_experts=src_cfg.num_experts,
        top_k=src_cfg.top_k,
        expert_hidden_dim=src_cfg.expert_hidden_dim,
        caption_dim=src_cfg.caption_dim,
        latent_channels=src_cfg.latent_channels,
        patch_size=src_cfg.patch_size,
        tp_size=src_cfg.tp_size,
        gemm_backend="nvfp4",
        nvfp4_scale_rule=resolved_scale_rule,
        sink_frames=src_cfg.sink_frames,
        cache_frames=src_cfg.cache_frames,
        kv_cache_quantization=src_cfg.kv_cache_quantization,
        euler_timesteps=src_cfg.euler_timesteps,
        attention_backend=src_cfg.attention_backend,
        router_hidden=src_cfg.router_hidden,
        condition_ffn_hidden_size=src_cfg.condition_ffn_hidden_size,
        caption_length=src_cfg.caption_length,
    )
    ref_param = backbone.patch_embed[0].weight
    target = ViduS3MoEBackbone(nvfp4_cfg, device=ref_param.device, dtype=ref_param.dtype)
    target.patch_embed.load_state_dict(backbone.patch_embed.state_dict())
    target.c_embed.load_state_dict(backbone.c_embed.state_dict())
    target.timestep_embed.load_state_dict(backbone.timestep_embed.state_dict())
    target.final_layer.load_state_dict(backbone.final_layer.state_dict())
    for dst_block, src_block in zip(target.vidu_blocks, backbone.vidu_blocks):
        dst_block.x_adamod.load_state_dict(src_block.x_adamod.state_dict())
        dst_block.c_adamod.load_state_dict(src_block.c_adamod.state_dict())
        for norm_name in ("q_layernorm", "k_layernorm", "c_q_layernorm", "c_k_layernorm"):
            getattr(dst_block.self_attention, norm_name).load_state_dict(
                getattr(src_block.self_attention, norm_name).state_dict()
            )
        for proj_name in ("x_qkv", "c_qkv", "x_proj", "c_proj"):
            if hasattr(src_block.self_attention, proj_name):
                src_linear = getattr(src_block.self_attention, proj_name)
                setattr(
                    dst_block.self_attention,
                    proj_name,
                    NVFP4Linear.from_float(
                        src_linear.weight, src_linear.bias, nvfp4_scale_rule=nvfp4_scale_rule
                    ),
                )
        if hasattr(src_block, "c_mlp"):
            dst_block.c_mlp.linear_fc1 = NVFP4Linear.from_float(
                src_block.c_mlp.linear_fc1.weight,
                src_block.c_mlp.linear_fc1.bias,
                nvfp4_scale_rule=nvfp4_scale_rule,
            )
            dst_block.c_mlp.linear_fc2 = NVFP4Linear.from_float(
                src_block.c_mlp.linear_fc2.weight,
                src_block.c_mlp.linear_fc2.bias,
                nvfp4_scale_rule=nvfp4_scale_rule,
            )
        if isinstance(src_block.x_mlp, _DenseMLP):
            dst_block.x_mlp.linear_fc1 = NVFP4Linear.from_float(
                src_block.x_mlp.linear_fc1.weight,
                src_block.x_mlp.linear_fc1.bias,
                nvfp4_scale_rule=nvfp4_scale_rule,
            )
            dst_block.x_mlp.linear_fc2 = NVFP4Linear.from_float(
                src_block.x_mlp.linear_fc2.weight,
                src_block.x_mlp.linear_fc2.bias,
                nvfp4_scale_rule=nvfp4_scale_rule,
            )
        else:
            dst_block.x_mlp.router.load_state_dict(src_block.x_mlp.router.state_dict())
            dst_block.x_mlp.experts = GroupedNVFP4MLP.from_float(
                src_block.x_mlp.experts.fc1,
                src_block.x_mlp.experts.fc2,
                nvfp4_scale_rule=nvfp4_scale_rule,
            )
    target.requires_grad_(False)
    target.train(backbone.training)
    return target
