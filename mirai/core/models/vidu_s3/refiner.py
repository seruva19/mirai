"""Spatial latent upscaling and windowed editing refinement."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mirai.core.models.attention_backends import dispatch_attention

from .backbone import _AdaLN, _FinalLayer, _PatchEmbedding, _TimestepEmbedding, _modulate
from .ops import GroupInt8Linear
from .rotary import _grid_rope, apply_rotary_emb_3d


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
    attention_backend: str = "auto"
    patch_size: tuple[int, int, int] = (1, 2, 2)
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
        if min(self.num_layers, self.ffn_dim, self.int8_group_size, self.latent_channels) < 1:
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
        residual = self.conv1(F.silu(self.norm1(x)))
        return x + self.conv2(F.silu(self.norm2(residual)))


class _SpatialUpsampler(nn.Module):
    def __init__(self, channels, *, device):
        super().__init__()
        self.conv = nn.Conv3d(
            channels,
            4 * channels,
            (1, 3, 3),
            padding=(0, 1, 1),
            device=device,
            dtype=torch.float32,
        )

    def forward(self, x):
        return F.pixel_shuffle(self.conv(x).transpose(1, 2), 2).transpose(1, 2)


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
            output = self.final_conv(x)
        return output.to(latent.dtype)


def _refiner_linear(config, in_features, out_features, *, device, dtype):
    if config.gemm_backend == "int8":
        return GroupInt8Linear(
            in_features, out_features, group_size=config.int8_group_size, device=device
        )
    return nn.Linear(in_features, out_features, device=device, dtype=dtype)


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
        q, k, v = self.x_qkv(x).unflatten(-1, (3, cfg.num_heads, cfg.head_dim)).unbind(dim=-3)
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
        self.linear_fc1 = _refiner_linear(config, hidden, width, device=device, dtype=dtype)
        self.linear_fc2 = _refiner_linear(config, width, hidden, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(x)))


class RefinerBlock(nn.Module):
    def __init__(self, config, *, device=None, dtype=None):
        super().__init__()
        hidden = config.hidden_size
        self.x_adamod = _AdaLN(hidden, 6 * hidden, device=device, dtype=dtype)
        self.self_attention = _RefinerAttention(config, device=device, dtype=dtype)
        self.x_mlp = _RefinerMLP(config, device=device, dtype=dtype)

    def forward(self, x, condition, rope):
        shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (
            self.x_adamod(condition).unsqueeze(1).chunk(6, dim=-1)
        )
        x = x + gate * self.self_attention(_modulate(x, shift, scale), rope)
        return x + mlp_gate * self.x_mlp(_modulate(x, mlp_shift, mlp_scale))


def deterministic_refiner_noise(shape, *, seed: int, index: int, device, dtype):
    digest = hashlib.sha256(f"astra-windowed-refiner-v1:{seed}:{index}".encode()).digest()
    noise_seed = int.from_bytes(digest[:8], byteorder="big")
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
        cfg = self.config
        device = noisy_latent.device
        low, low_grid = self._embed(lr_window)
        high, high_grid = self._embed(noisy_latent)
        tokens = [low]
        ropes = [_grid_rope(low_grid, cfg.head_dim, device, time_offset=1 - low_grid[0])]
        if reference_latent is not None:
            reference, reference_grid = self._embed(reference_latent)
            tokens.append(reference)
            ropes.append(_grid_rope(reference_grid, cfg.head_dim, device, time_offset=-1))
        tokens.append(high)
        ropes.append(_grid_rope(high_grid, cfg.head_dim, device))
        rope = tuple(torch.cat(axes) for axes in zip(*ropes))
        time = torch.as_tensor(timestep, device=device, dtype=torch.float32)
        if time.ndim > 1 or time.numel() not in {1, high.shape[0]}:
            raise ValueError("Expected one timestep per batch item or a scalar")
        condition = self.timestep_embed(time.reshape(-1).expand(high.shape[0]))
        x = torch.cat(tokens, dim=1)
        for block in self.vidu_blocks:
            x = block(x, condition, rope)
        t, h, w = high_grid
        pt, ph, pw = cfg.patch_size
        values = self.final_layer(x[:, -high.shape[1] :], condition).reshape(
            high.shape[0], t, h, w, cfg.latent_channels, pt, ph, pw
        )
        output = values.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            high.shape[0], cfg.latent_channels, t * pt, h * ph, w * pw
        )
        frames, height, width = noisy_latent.shape[-3:]
        return output[:, :, :frames, :height, :width].to(noisy_latent.dtype)

    @torch.no_grad()
    def refine_latents(self, low_res_latents: torch.Tensor, *, seed: int, t_refine: float = 0.5):
        if low_res_latents.ndim != 5 or low_res_latents.shape[2] == 0:
            raise ValueError("Expected nonempty [B, C, T, H, W] low resolution latents")
        if not 0 <= t_refine <= 1:
            raise ValueError("Refinement timestep must be in [0, 1]")
        outputs = []
        previous_hr = None
        for index, current_lr in enumerate(low_res_latents.split(1, dim=2)):
            lr_window = low_res_latents[:, :, max(0, index - 1) : index + 1]
            upscaled = self.upscaler(current_lr)
            noise = deterministic_refiner_noise(
                upscaled.shape,
                seed=seed,
                index=index,
                device=upscaled.device,
                dtype=torch.float32,
            )
            noisy = ((1 - t_refine) * upscaled.float() + t_refine * noise).to(upscaled.dtype)
            velocity = self(noisy, lr_window, t_refine, reference_latent=previous_hr)
            previous_hr = (noisy.float() - t_refine * velocity.float()).to(upscaled.dtype)
            outputs.append(previous_hr)
        return torch.cat(outputs, dim=2)
