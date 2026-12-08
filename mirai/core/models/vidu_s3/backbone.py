"""Editing denoiser and causal video KV cache."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.models.attention_backends import dispatch_attention

from .ops import (
    SignMagW4A8Linear,
    TP4EmulatedGroupedW4A8MLP,
    TP4EmulatedRouter,
    TP4EmulatedW4A8Linear,
    _route_assignments,
)
from .rotary import _grid_rope, apply_rotary_emb_3d

KV = tuple[torch.Tensor, torch.Tensor]
_SOURCE_TIME_OFFSET = 1024
_ADALN_TIMESTEPS = (0.0, 0.75, 1.0)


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
    patch_size: tuple[int, int, int] = (1, 2, 2)
    tp_size: int = 4
    gemm_backend: str = "w4a8"
    sink_frames: int = 1
    cache_frames: int = 7
    euler_timesteps: tuple[float, ...] = (1.0, 0.75, 0.0)
    attention_backend: str = "auto"
    router_hidden: int | None = None
    condition_ffn_hidden_size: int | None = None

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
        if self.gemm_backend not in {"bf16", "w4a8"}:
            raise ValueError("Expected a bf16 or w4a8 GEMM backend")
        if self.tp_size < 1 or self.gemm_backend == "w4a8" and self.num_heads % self.tp_size:
            raise ValueError("Quantized attention requires evenly distributed heads across ranks")
        if self.num_layers < 1 or len(self.patch_size) != 3 or min(self.patch_size) < 1:
            raise ValueError("Expected positive layer count and a positive T/H/W patch size")
        if not 0 <= self.sink_frames <= self.cache_frames:
            raise ValueError("Expected 0 <= sink_frames <= cache_frames")


class ViduS3KVCache:
    """Static per-layer context plus committed video frames, in chronological order."""

    def __init__(self, num_layers: int, sink_frames: int = 1, cache_frames: int = 7):
        if num_layers < 1 or not 0 <= sink_frames <= cache_frames:
            raise ValueError("Invalid cache layer count or frame limits")
        self.sink_frames = sink_frames
        self.cache_frames = cache_frames
        self.reference_kv: list[KV | None] = [None] * num_layers
        self.caption_kv: list[KV | None] = [None] * num_layers
        self.history: list[list[KV]] = [[] for _ in range(num_layers)]
        self._frame_ids: list[list[int]] = [[] for _ in range(num_layers)]
        self._last_frame_ids = [-1] * num_layers
        self._evictions = [0] * num_layers
        self._prefilled = False

    @property
    def eviction_count(self) -> int:
        return self._evictions[0]

    @property
    def committed_frame_ids(self) -> list[int]:
        return self._frame_ids[0].copy()

    def commit_frame(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, *, frame_index=None):
        previous = self._last_frame_ids[layer_idx]
        index = previous + 1 if frame_index is None else frame_index
        if index <= previous:
            raise ValueError("Frame commits must be strictly chronological")
        self._last_frame_ids[layer_idx] = index
        frames = self.history[layer_idx]
        indices = self._frame_ids[layer_idx]
        frames.append((k.detach().contiguous(), v.detach().contiguous()))
        indices.append(index)
        if len(frames) > self.cache_frames:
            del frames[self.sink_frames]
            del indices[self.sink_frames]
            self._evictions[layer_idx] += 1


class CaptionEmbedding(nn.Module):
    def __init__(self, caption_dim, hidden_size, *, device=None, dtype=None):
        super().__init__()
        self.y_proj = nn.Linear(caption_dim, hidden_size, device=device, dtype=dtype)
        self.register_buffer(
            "y_embedding",
            torch.zeros(
                hidden_size,
                caption_dim,
                device=device,
                dtype=dtype,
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
        self.linear1 = nn.Linear(hidden_size, hidden_size, device=device, dtype=dtype)
        self.linear2 = nn.Linear(hidden_size, hidden_size, device=device, dtype=dtype)
        self.hidden_size = hidden_size
        self.register_buffer("adaln_table", None, persistent=False)

    def forward(self, timestep):
        half = self.hidden_size // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half,
                device=timestep.device,
                dtype=torch.float32,
            )
            / max(half, 1)
        )
        phase = timestep.float()[:, None] * 1000 * frequencies
        sinusoid = torch.cat((phase.cos(), phase.sin()), dim=-1)
        sinusoid = F.pad(sinusoid, (0, self.hidden_size % 2))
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
    def __init__(self, in_features, out_features, *, device, dtype):
        super().__init__()
        self.modulate_proj = nn.Linear(in_features, out_features, device=device, dtype=dtype)
        self.register_buffer("table", None, persistent=False)

    def forward(self, condition, table_index=None):
        if table_index is not None and self.table is not None:
            return self.table[table_index].expand(condition.shape[0], -1)
        return self.modulate_proj(F.silu(condition))

    @torch.no_grad()
    def precompute(self, conditions):
        self.table = torch.cat([self(point[None]) for point in conditions])


class _DenseMLP(nn.Module):
    def __init__(self, config, width, *, device, dtype, tp_size=1):
        super().__init__()
        hidden = config.hidden_size
        if config.gemm_backend == "w4a8" and tp_size > 1:
            self.linear_fc1 = TP4EmulatedW4A8Linear(hidden, width, tp_size=tp_size, device=device)
            self.linear_fc2 = TP4EmulatedW4A8Linear(
                width, hidden, tp_mode="row", tp_size=tp_size, device=device
            )
        else:

            def linear(in_features, out_features):
                if config.gemm_backend == "w4a8":
                    return SignMagW4A8Linear(in_features, out_features, device=device)
                return nn.Linear(in_features, out_features, device=device, dtype=dtype)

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

    def forward(self, x, indices, weights):
        flat = x.reshape(-1, x.shape[-1])
        rows, order, ids, offsets = _route_assignments(indices)
        routed = flat.index_select(0, rows)
        bounds = offsets.tolist()
        outputs = [
            F.linear(F.gelu(F.linear(routed[start:end], self.fc1[expert])), self.fc2[expert])
            for expert, start, end in zip(ids.tolist(), bounds, bounds[1:])
        ]
        if not outputs:
            return x
        weighted = torch.cat(outputs).float() * weights.flatten()[order, None].float()
        return (
            torch.zeros_like(flat, dtype=torch.float32)
            .index_add(0, rows, weighted)
            .reshape_as(x)
            .to(x.dtype)
        )


def _modulate(x, shift, scale):
    return F.layer_norm(x, (x.shape[-1],)) * (1 + scale) + shift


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
        else:
            self.x_qkv = nn.Linear(hidden, 3 * hidden, device=device, dtype=dtype)
            self.c_qkv = nn.Linear(hidden, 3 * hidden, device=device, dtype=dtype)
            self.x_proj = nn.Linear(hidden, hidden, device=device, dtype=dtype)
            if update_caption:
                self.c_proj = nn.Linear(hidden, hidden, device=device, dtype=dtype)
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
            config.router_hidden or max(1, hidden // config.tp_size),
            config.num_experts,
            config.top_k,
            config.tp_size,
            device=device,
        ).to(dtype=dtype)
        if config.gemm_backend == "w4a8":
            self.experts = TP4EmulatedGroupedW4A8MLP(
                hidden, config.expert_hidden_dim, config.num_experts, config.tp_size, device=device
            )
        else:
            self.experts = _FloatExperts(config, device=device, dtype=dtype)

    def forward(self, x):
        indices, weights, _ = self.router(x)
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
        self.x_adamod = _AdaLN(hidden, 6 * hidden, device=device, dtype=dtype)
        self.c_adamod = _AdaLN(hidden, 6 * hidden, device=device, dtype=dtype)
        if update_caption:
            self.c_mlp = _DenseMLP(
                config,
                config.condition_ffn_hidden_size,
                device=device,
                dtype=dtype,
                tp_size=config.tp_size if quantized else 1,
            )
        if layer_idx == 0:
            self.x_mlp = _DenseMLP(config, config.dense_ffn_dim, device=device, dtype=dtype)
        else:
            self.x_mlp = _MoEMLP(config, device=device, dtype=dtype)

    def _project(self, x, condition, *, caption, rope=None, table_index=None):
        attn = self.self_attention
        adaln, projection = (self.c_adamod, attn.c_qkv) if caption else (self.x_adamod, attn.x_qkv)
        modulation = adaln(condition, table_index).unsqueeze(1).chunk(6, dim=-1)
        qkv = projection(_modulate(x, *modulation[:2]))
        heads, width = self.config.num_heads, self.config.head_dim
        if self.config.gemm_backend == "w4a8":
            ranks = self.config.tp_size
            shards = qkv.unflatten(-1, (ranks, 3, heads // ranks, width))
            q, k, v = (part.flatten(-3, -2) for part in shards.unbind(dim=-3))
        else:
            q, k, v = qkv.unflatten(-1, (3, heads, width)).unbind(dim=-3)
        q_norm, k_norm = (
            (attn.c_q_layernorm, attn.c_k_layernorm)
            if caption
            else (attn.q_layernorm, attn.k_layernorm)
        )
        q, k = q_norm(q), k_norm(k)
        if rope is not None:
            q, k = apply_rotary_emb_3d(q, rope), apply_rotary_emb_3d(k, rope)
        return q, k, v, modulation

    def _finish(self, x, attention, modulation, *, caption):
        attn = self.self_attention
        proj, mlp = (attn.c_proj, self.c_mlp) if caption else (attn.x_proj, self.x_mlp)
        x = x + modulation[2] * proj(attention.flatten(-2))
        return x + modulation[5] * mlp(_modulate(x, *modulation[3:5]))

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

    def _prefill(self, refs, caption, condition, rope, *, update_context, table_index=None):
        cq, ck, cv, cm = self._project(caption, condition, caption=True, table_index=table_index)
        reference_kv = None
        context = [(ck, cv)]
        if refs is not None:
            rq, rk, rv, rm = self._project(
                refs, condition, caption=False, rope=rope, table_index=table_index
            )
            reference_kv = (rk, rv)
            context.insert(0, reference_kv)
        if update_context:
            if refs is not None:
                refs = self._finish(refs, self._attention(rq, context), rm, caption=False)
            caption = self._finish(caption, self._attention(cq, context), cm, caption=True)
        return refs, caption, reference_kv, (ck, cv)

    def forward(
        self,
        x,
        condition,
        rope,
        context=None,
        *,
        caption=None,
        update_context=False,
        table_index=None,
    ):
        if caption is not None:
            return self._prefill(
                x,
                caption,
                condition,
                rope,
                update_context=update_context,
                table_index=table_index,
            )
        q, k, v, modulation = self._project(
            x, condition, caption=False, rope=rope, table_index=table_index
        )
        current = (k, v)
        attention = self._attention(q, [*context, current], self_attention=not context)
        return self._finish(x, attention, modulation, caption=False), current


class _FinalLayer(nn.Module):
    def __init__(self, hidden, patch_width, *, device, dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, 2 * hidden, device=device, dtype=dtype)
        )
        self.linear = nn.Linear(hidden, patch_width, device=device, dtype=dtype)
        self.register_buffer("table", None, persistent=False)

    def forward(self, x, condition, table_index=None):
        if table_index is not None and self.table is not None:
            modulation = self.table[table_index].expand(condition.shape[0], -1)
        else:
            modulation = self.adaln_modulation(condition)
        shift, scale = modulation.unsqueeze(1).chunk(2, dim=-1)
        return self.linear(_modulate(x, shift, scale))

    @torch.no_grad()
    def precompute(self, conditions):
        self.table = self.adaln_modulation(conditions)


class _PatchEmbedding(nn.Sequential):
    def __init__(self, config, *, device, dtype):
        super().__init__(
            nn.Conv3d(
                config.latent_channels,
                config.hidden_size,
                config.patch_size,
                stride=config.patch_size,
                device=device,
                dtype=dtype,
            ),
            nn.RMSNorm(config.hidden_size, eps=1e-6, device=device, dtype=dtype),
        )

    def forward(self, latent):
        patches = self[0](latent.to(self[0].weight.dtype))
        return self[1](patches.flatten(2).transpose(1, 2)), patches.shape[-3:]


class ViduS3MoEBackbone(nn.Module):
    """Video velocity model accepting [B, C, T, H, W] latent tensors."""

    def __init__(self, config: ViduS3BackboneConfig | None = None, *, device=None, dtype=None):
        super().__init__()
        self.config = config if config is not None else ViduS3BackboneConfig()
        cfg = self.config
        self.patch_embed = _PatchEmbedding(cfg, device=device, dtype=dtype)
        self.c_embed = CaptionEmbedding(
            cfg.caption_dim, cfg.hidden_size, device=device, dtype=dtype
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

    def _video_tokens(self, target, source, frame_index):
        target_tokens, grid = self._embed(target)
        rope = _grid_rope(grid, self.config.head_dim, target.device, time_offset=frame_index)
        if source is None:
            return target_tokens, grid, rope, 0
        if source.shape != target.shape:
            raise ValueError("Source and target must have identical shapes")
        source_tokens, _ = self._embed(source)
        source_rope = _grid_rope(
            grid,
            self.config.head_dim,
            source.device,
            time_offset=frame_index + _SOURCE_TIME_OFFSET,
        )
        joint_rope = tuple(torch.cat((src, dst)) for src, dst in zip(source_rope, rope))
        return (
            torch.cat((source_tokens, target_tokens), dim=1),
            grid,
            joint_rope,
            source_tokens.shape[1],
        )

    def forward(self, hidden_states, timestep, caption_embeds, *, source_latents=None):
        x, grid, rope, target_start = self._video_tokens(hidden_states, source_latents, 0)
        condition = self._condition(timestep, x.shape[0])
        caption = self.c_embed(caption_embeds)
        clean = self._condition(0.0, x.shape[0])
        for i, block in enumerate(self.vidu_blocks):
            _, caption, _, caption_kv = block(
                None,
                clean,
                None,
                caption=caption,
                update_context=i + 1 < self.config.num_layers,
            )
            x, _ = block(x, condition, rope, [caption_kv])
        return self._unpatch(x[:, target_start:], grid, condition, hidden_states.dtype)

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
        *,
        cache: ViduS3KVCache | None = None,
    ) -> ViduS3KVCache:
        cfg = self.config
        if cache is None:
            cache = ViduS3KVCache(cfg.num_layers, cfg.sink_frames, cfg.cache_frames)
        if (
            len(cache.history) != cfg.num_layers
            or cache._prefilled
            or max(cache._last_frame_ids) >= 0
        ):
            raise ValueError("Prefill requires a fresh cache with one slot per layer")
        caption = self.c_embed(caption_embeds)
        condition = self._condition(0.0, caption.shape[0], lookup=True)
        tokens, cos, sin = [], [], []
        next_ref_time = 0
        for ref in ref_latents:
            embedded, grid = self._embed(ref)
            next_ref_time -= grid[0]
            c, s = _grid_rope(grid, cfg.head_dim, ref.device, time_offset=next_ref_time)
            tokens.append(embedded)
            cos.append(c)
            sin.append(s)
        refs = torch.cat(tokens, dim=1) if tokens else None
        rope = (torch.cat(cos), torch.cat(sin)) if tokens else None
        references, captions = [], []
        for i, block in enumerate(self.vidu_blocks):
            refs, caption, reference_kv, caption_kv = block(
                refs,
                condition,
                rope,
                caption=caption,
                update_context=i + 1 < cfg.num_layers,
                table_index=self.timestep_embed.table_index(0.0),
            )
            references.append(
                None if reference_kv is None else tuple(x.contiguous() for x in reference_kv)
            )
            captions.append(tuple(x.contiguous() for x in caption_kv))
        cache.reference_kv[:] = references
        cache.caption_kv[:] = captions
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
        if commit_kv and not bool(torch.as_tensor(timestep).eq(0).all()):
            raise ValueError("Only clean t=0 frames can be committed")
        x, grid, rope, target_start = self._video_tokens(target_latent, source_latent, frame_index)
        condition = self._condition(timestep, x.shape[0], lookup=True)
        table_index = self.timestep_embed.table_index(timestep)
        pending = []
        for i, block in enumerate(self.vidu_blocks):
            context = [kv for kv in (cache.reference_kv[i], cache.caption_kv[i]) if kv is not None]
            x, current = block(
                x, condition, rope, context + cache.history[i], table_index=table_index
            )
            if commit_kv:
                pending.append(current)
        output = self._unpatch(
            x[:, target_start:], grid, condition, target_latent.dtype, table_index
        )
        for i, (k, v) in enumerate(pending):
            cache.commit_frame(i, k, v, frame_index=frame_index)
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
                velocity = self.forward_chunk(target, source, now, cache=cache, frame_index=index)
                target = (target.float() + (later - now) * velocity.float()).to(target.dtype)
            self.forward_chunk(target, source, 0.0, cache=cache, frame_index=index, commit_kv=True)
            frames.append(target)
        return torch.cat(frames, dim=2)
