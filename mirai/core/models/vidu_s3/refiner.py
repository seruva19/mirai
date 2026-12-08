"""Spatial latent upscaling and windowed editing refinement."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.models.attention_backends import dispatch_attention

from .backbone import _AdaLN, _FinalLayer, _PatchEmbedding, _TimestepEmbedding, _rms_norm
from .ops import GroupInt8Linear
from .rotary import apply_rotary_emb_3d, build_video_rope_phases


@dataclass
class ViduS3RefinerConfig:
    hidden_size: int = 4096
    num_heads: int = 32
    head_dim: int = 128
    num_layers: int = 24
    ffn_dim: int = 10880
    latent_channels: int = 48
    gemm_backend: str = "int8"
    int8_group_size: int = 64
    mlp_fc1_int8_group_size: int = 128
    attention_backend: str = "auto"
    patch_size: tuple[int, int, int] = (1, 1, 1)
    upscaler_channels: int = 256
    upscaler_blocks: int = 4

    def __post_init__(self):
        if self.num_heads <= 0 or self.hidden_size % self.num_heads:
            raise ValueError("Hidden size must divide evenly into attention heads")
        if self.head_dim == 128 and self.hidden_size != self.num_heads * self.head_dim:
            self.head_dim = self.hidden_size // self.num_heads
        if self.num_heads * self.head_dim != self.hidden_size or self.head_dim % 2:
            raise ValueError("Expected an even head_dim and hidden_size = num_heads * head_dim")
        if self.gemm_backend not in {"int8", "bf16"}:
            raise ValueError("Expected an int8 or bf16 GEMM backend")
        if (
            min(
                self.num_layers,
                self.ffn_dim,
                self.int8_group_size,
                self.mlp_fc1_int8_group_size,
                self.latent_channels,
            )
            < 1
        ):
            raise ValueError("Refiner dimensions, layer count and group size must be positive")

        if len(self.patch_size) != 3 or min(self.patch_size) < 1:
            raise ValueError("Expected a positive T/H/W patch size")
        if min(self.upscaler_channels, self.upscaler_blocks) < 1:
            raise ValueError("Upscaler channels and block count must be positive")


class _UpscalerResidualBlock(nn.Module):
    def __init__(self, channels, groups, *, device):
        super().__init__()
        options = {"device": device, "dtype": torch.float32}
        self.norm1 = nn.GroupNorm(groups, channels, **options)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, **options)
        self.norm2 = nn.GroupNorm(groups, channels, **options)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, **options)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(h)))


def _flatten_frames(x):
    return x.transpose(1, 2).flatten(0, 1)


def _unflatten_frames(x, batch, frames):
    return x.unflatten(0, (batch, frames)).transpose(1, 2)


class _SpatialUpsampler(nn.Module):
    def __init__(self, channels, *, device):
        super().__init__()
        self.conv = nn.Conv2d(
            channels, 4 * channels, 3, padding=1, device=device, dtype=torch.float32
        )

    def forward(self, x):
        upscaled = F.pixel_shuffle(self.conv(_flatten_frames(x)), 2)
        return _unflatten_frames(upscaled, x.shape[0], x.shape[2])


class LatentUpscaler(nn.Module):
    """Upscale the spatial latent grid with FP32 residual convolutions."""

    def __init__(self, latent_channels=48, *, channels=256, blocks=4, device=None):
        super().__init__()
        options = {"device": device, "dtype": torch.float32}
        groups = math.gcd(channels, 32)
        self.initial_conv = nn.Conv3d(latent_channels, channels, 3, padding=1, **options)
        self.initial_norm = nn.GroupNorm(groups, channels, **options)
        # The published 256-channel, four-block upscaler has four blocks per stage.
        published = channels == 256 and blocks == 4
        before = blocks if published else blocks // 2
        after = blocks if published else blocks - before
        self.res_blocks = nn.ModuleList(
            _UpscalerResidualBlock(channels, groups, device=device) for _ in range(before)
        )
        self.upsampler = _SpatialUpsampler(channels, device=device)
        self.post_upsample_res_blocks = nn.ModuleList(
            _UpscalerResidualBlock(channels, groups, device=device) for _ in range(after)
        )
        self.final_conv = nn.Conv3d(channels, latent_channels, 3, padding=1, **options)

    def _apply(self, fn, recurse=True):
        # Apply device moves while retaining FP32 even when the transformer is cast.
        def apply_fp32(tensor):
            converted = fn(tensor)
            if converted.dtype == torch.float32:
                return converted
            if tensor.is_meta:
                return converted.float()
            return tensor.to(device=converted.device, dtype=torch.float32)

        return super()._apply(apply_fp32, recurse=recurse)

    def forward(self, latent):
        with torch.autocast(device_type=latent.device.type, enabled=False):
            x = F.silu(self.initial_norm(self.initial_conv(latent.float())))
            for block in self.res_blocks:
                x = block(x)
            x = self.upsampler(x)
            for block in self.post_upsample_res_blocks:
                x = block(x)
            skip = F.interpolate(
                _flatten_frames(latent.float()),
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            output = self.final_conv(x) + _unflatten_frames(skip, latent.shape[0], latent.shape[2])
        return output.to(latent.dtype)


def _refiner_linear(config, in_features, out_features, *, device, dtype, group_size=None):
    if config.gemm_backend == "int8":
        return GroupInt8Linear(
            in_features,
            out_features,
            group_size=config.int8_group_size if group_size is None else group_size,
            device=device,
        )
    return nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)


class _RefinerAttention(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.x_qkv = _refiner_linear(config, hidden, 3 * hidden, device=device, dtype=dtype)
        self.x_proj = _refiner_linear(config, hidden, hidden, device=device, dtype=dtype)
        self.q_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)
        self.k_layernorm = nn.RMSNorm(config.head_dim, eps=1e-6, device=device, dtype=dtype)

    def forward(self, x, rope):
        cfg = self.config
        q, k, v = self.x_qkv(x).unflatten(-1, (cfg.num_heads, 3, cfg.head_dim)).unbind(dim=-2)
        q = apply_rotary_emb_3d(self.q_layernorm(q), rope)
        k = apply_rotary_emb_3d(self.k_layernorm(k), rope)
        attended = dispatch_attention(
            q, k, v, backend=cfg.attention_backend, training=self.training, self_attention=True
        )
        return self.x_proj(attended.flatten(-2))


class _RefinerMLP(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        hidden, width = config.hidden_size, config.ffn_dim
        self.linear_fc1 = _refiner_linear(
            config,
            hidden,
            2 * width,
            device=device,
            dtype=dtype,
            group_size=config.mlp_fc1_int8_group_size,
        )
        self.linear_fc2 = _refiner_linear(config, width, hidden, device=device, dtype=dtype)

    def forward(self, x):
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(x.dtype))


class RefinerBlock(nn.Module):
    def __init__(self, config, *, device=None, dtype=None):
        super().__init__()
        hidden = config.hidden_size
        self.x_adamod = _AdaLN(hidden, device=device, dtype=dtype)
        self.self_attention = _RefinerAttention(config, device=device, dtype=dtype)
        self.x_mlp = _RefinerMLP(config, device=device, dtype=dtype)

    def forward(self, x, condition, rope, *, selector=None):
        modulation = self.x_adamod(condition, selector=selector)
        if selector is None:
            modulation = tuple(part.unsqueeze(1) for part in modulation)
        attn_scale, attn_gate, mlp_scale, mlp_gate = modulation
        x = x + _rms_norm(self.self_attention(_rms_norm(x) * attn_scale, rope)) * attn_gate
        return x + _rms_norm(self.x_mlp(_rms_norm(x) * mlp_scale)) * mlp_gate


def deterministic_refiner_noise(shape, *, seed: int, index: int, device, dtype):
    digest = hashlib.sha256(f"astra-windowed-refiner-v1:{seed}:{index}".encode()).digest()
    noise_seed = int.from_bytes(digest[:8], byteorder="little") % (2**63)
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


class ViduS3EditingRefiner(nn.Module):
    """Refine the current HR frame with LR context and the preceding clean HR frame."""

    def __init__(self, config: ViduS3RefinerConfig | None = None, *, device=None, dtype=None):
        super().__init__()
        self.config = config if config is not None else ViduS3RefinerConfig()
        cfg = self.config
        self.upscaler = LatentUpscaler(
            cfg.latent_channels,
            channels=cfg.upscaler_channels,
            blocks=cfg.upscaler_blocks,
            device=device,
        )
        self.patch_embed = _PatchEmbedding(cfg, device=device, dtype=dtype)
        self.timestep_embed = _TimestepEmbedding(cfg.hidden_size, device=device, dtype=dtype)
        self.vidu_blocks = nn.ModuleList(
            RefinerBlock(cfg, device=device, dtype=dtype) for _ in range(cfg.num_layers)
        )
        self.final_layer = _FinalLayer(
            cfg.hidden_size,
            cfg.latent_channels * math.prod(cfg.patch_size),
            device=device,
            dtype=dtype,
        )

    @property
    def blocks(self):
        return self.vidu_blocks

    def _embed(self, latent):
        patch = self.config.patch_size
        pads = tuple(
            pad
            for size, step in zip(reversed(latent.shape[-3:]), reversed(patch))
            for pad in (0, -size % step)
        )
        if any(pads):
            latent = F.pad(latent, pads)
        return self.patch_embed(latent)

    def forward(self, noisy_latent, lr_window, timestep, *, reference_latent=None):
        """Predict velocity for the noisy HR suffix of an editing window."""
        prefix_frames = 0 if reference_latent is None else reference_latent.shape[2]
        state = (
            noisy_latent
            if reference_latent is None
            else torch.cat((reference_latent, noisy_latent), dim=2)
        )
        velocity = self._window_velocity(state, timestep, prefix_frames)
        return velocity[:, :, prefix_frames:]

    def _window_velocity(self, state, timestep, prefix_frames):
        cfg = self.config
        x, grid = self._embed(state)
        t, h, w = grid
        pt, ph, pw = cfg.patch_size
        rope = build_video_rope_phases((grid,), 0, cfg.head_dim, x.device, mode="exp")
        time = torch.as_tensor(timestep, device=x.device, dtype=torch.float32)
        batch = x.shape[0]
        if time.ndim > 1 or time.numel() not in {1, batch}:
            raise ValueError("Expected one timestep per batch item or a scalar")
        time = time.reshape(-1).expand(batch)
        condition = self.timestep_embed(
            torch.stack((torch.zeros_like(time), time), dim=1).flatten()
        ).unflatten(0, (batch, 2))
        selector = (torch.arange(t, device=x.device) * pt >= prefix_frames).long()
        selector = selector.repeat_interleave(h * w)
        for block in self.vidu_blocks:
            x = block(x, condition, rope, selector=selector)
        values = self.final_layer(x, condition, selector=selector).reshape(
            batch, t, h, w, cfg.latent_channels, pt, ph, pw
        )
        output = values.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            batch, cfg.latent_channels, t * pt, h * ph, w * pw
        )
        frames, height, width = state.shape[-3:]
        return output[:, :, :frames, :height, :width].to(state.dtype)

    @torch.no_grad()
    def refine_latents(self, low_res_latents: torch.Tensor, *, seed: int, t_refine: float = 0.5):
        if low_res_latents.ndim != 5 or low_res_latents.shape[2] == 0:
            raise ValueError("Expected nonempty [B, C, T, H, W] low resolution latents")
        if not 0 <= t_refine <= 1:
            raise ValueError("Refinement timestep must be in [0, 1]")
        outputs = []
        previous_hr = None
        for index in range(low_res_latents.shape[2]):
            lr_window = low_res_latents[:, :, max(0, index - 1) : index + 1]
            state = self.upscaler(lr_window)
            current = state[:, :, -1:]
            noise = deterministic_refiner_noise(
                current.shape,
                seed=seed,
                index=index,
                device=current.device,
                dtype=torch.float32,
            )
            noisy = ((1 - t_refine) * current.float() + t_refine * noise).to(current.dtype)
            velocity = self(noisy, lr_window, t_refine, reference_latent=previous_hr)
            previous_hr = (noisy.float() - t_refine * velocity.float()).to(current.dtype)
            outputs.append(previous_hr)
        return torch.cat(outputs, dim=2)
