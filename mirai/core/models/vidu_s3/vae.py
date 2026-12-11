"""Isolated Apache-2.0 video codecs for Vidu-S3 (Wan2.2 encoder & LightVAE decoder).

Codec architecture, causal caching, and 48-channel latent normalization follow
the Apache-2.0 Wan2.2-TI2V-5B VAE (https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
and pruned LightVAE 48-channel decoder (https://huggingface.co/GensPI/Vidu-S3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

# Wan2.2 48-channel latent normalization constants (Apache-2.0, Wan-AI/Wan2.2-TI2V-5B).
WAN22_LATENT_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
WAN22_LATENT_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)

VIDU_S3_FPS = 24.0
VIDU_S3_MIN_VIDEO_FRAMES = 9
VIDU_S3_TEMPORAL_STRIDE = 4
VIDU_S3_SPATIAL_STRIDE = 16
_CACHE_T = 2


def pad_video_frames_4k_plus_1(
    video: torch.Tensor,
    *,
    min_frames: int = VIDU_S3_MIN_VIDEO_FRAMES,
) -> tuple[torch.Tensor, int]:
    """Pad [B, 3, T, H, W] video along T by repeating the final frame to 4k+1 (>= min_frames)."""
    if video.ndim != 5:
        raise ValueError(f"Expected 5D video tensor [B, C, T, H, W], got shape {tuple(video.shape)}.")
    expected_frames = int(video.shape[2])
    if expected_frames <= 0:
        raise ValueError("Input video must have at least one frame.")
    target = max(expected_frames, int(min_frames))
    rem = (target - 1) % VIDU_S3_TEMPORAL_STRIDE
    if rem != 0:
        target += VIDU_S3_TEMPORAL_STRIDE - rem
    if target == expected_frames:
        return video, expected_frames
    pad_count = target - expected_frames
    tail = video[:, :, -1:, :, :].expand(-1, -1, pad_count, -1, -1)
    return torch.cat((video, tail), dim=2), expected_frames


def trim_video_frames(video: torch.Tensor, expected_frames: int) -> torch.Tensor:
    """Trim padded video frames back to expected_frames on [B, C, T, H, W] or [T, C, H, W]."""
    if expected_frames <= 0:
        raise ValueError("expected_frames must be positive.")
    if video.ndim == 5:
        return video[:, :, :expected_frames].contiguous()
    if video.ndim == 4:
        return video[:expected_frames].contiguous()
    raise ValueError(f"Expected 4D or 5D decoded video tensor, got shape {tuple(video.shape)}.")


def _patchify_2x2(x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    return (
        x.view(b, c, t, h // 2, 2, w // 2, 2)
        .permute(0, 1, 6, 4, 2, 3, 5)
        .contiguous()
        .view(b, c * 4, t, h // 2, w // 2)
    )


def _unpatchify_2x2(x: torch.Tensor) -> torch.Tensor:
    b, c4, t, h, w = x.shape
    c = c4 // 4
    return (
        x.view(b, c, 2, 2, t, h, w)
        .permute(0, 1, 4, 5, 3, 6, 2)
        .contiguous()
        .view(b, c, t, h * 2, w * 2)
    )


class _CausalConv3d(nn.Conv3d):
    """Causal 3D convolution with optional temporal feature cache (Apache-2.0 Wan2.2)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._causal_pad = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        pad = list(self._causal_pad)
        if cache_x is not None and pad[4] > 0:
            cache_x = cache_x.to(device=x.device, dtype=x.dtype)
            x = torch.cat((cache_x, x), dim=2)
            pad[4] -= cache_x.shape[2]
        x = F.pad(x, pad)
        return super().forward(x)


class _WanRMSNorm(nn.Module):
    def __init__(self, dim: int, *, images: bool = True) -> None:
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


class _UpsampleNearest(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(x.dtype)


class _WanResample(nn.Module):
    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        self.mode = mode
        if mode == "upsample2d":
            self.resample: nn.Module = nn.Sequential(
                _UpsampleNearest(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                _UpsampleNearest(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = _CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = _CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] != "Rep":
                    cache_x = torch.cat(
                        (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                    )
                elif cache_x.shape[2] < 2 and feat_cache[idx] == "Rep":
                    cache_x = torch.cat((torch.zeros_like(cache_x), cache_x), dim=2)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), dim=3).reshape(b, c, t * 2, h, w)
        t_cur = x.shape[2]
        x2d = x.transpose(1, 2).reshape(b * t_cur, c, h, w)
        x2d = self.resample(x2d)
        x = x2d.reshape(b, t_cur, c, x2d.shape[-2], x2d.shape[-1]).transpose(1, 2).contiguous()
        if self.mode == "downsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat((feat_cache[idx][:, :, -1:, :, :].to(x.device), x), dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class _WanResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            _WanRMSNorm(in_dim, images=False),
            nn.SiLU(),
            _CausalConv3d(in_dim, out_dim, 3, padding=1),
            _WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(0.0),
            _CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut: nn.Module = _CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class _WanAttentionBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = _WanRMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.shape
        x2d = self.norm(x.transpose(1, 2).reshape(b * t, c, h, w))
        q, k, v = (
            self.to_qkv(x2d)
            .reshape(b * t, 1, c * 3, h * w)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        out = self.proj(attn).reshape(b, t, c, h, w).transpose(1, 2).contiguous()
        return out + identity


class _AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = (
            x.view(
                b,
                c,
                t // self.factor_t,
                self.factor_t,
                h // self.factor_s,
                self.factor_s,
                w // self.factor_s,
                self.factor_s,
            )
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .contiguous()
            .view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        )
        return x.mean(dim=2)


class _DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        b, _, t, h, w = x.shape
        x = (
            x.repeat_interleave(self.repeats, dim=1)
            .view(b, self.out_channels, self.factor_t, self.factor_s, self.factor_s, t, h, w)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .contiguous()
            .view(b, self.out_channels, t * self.factor_t, h * self.factor_s, w * self.factor_s)
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class _DownResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        *,
        temporal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = _AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(_WanResidualBlock(cur, out_dim))
            cur = out_dim
        if down_flag:
            layers.append(_WanResample(out_dim, "downsample3d" if temporal_downsample else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class _UpResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        mult: int,
        *,
        temporal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = (
            _DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temporal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
            if up_flag
            else None
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(_WanResidualBlock(cur, out_dim))
            cur = out_dim
        if up_flag:
            layers.append(_WanResample(out_dim, "upsample3d" if temporal_upsample else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            return x_main + self.avg_shortcut(x, first_chunk=first_chunk)
        return x_main


class _WanEncoder3d(nn.Module):
    def __init__(
        self,
        *,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_downsample: tuple[bool, ...] = (False, True, True),
    ) -> None:
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv1 = _CausalConv3d(12, dims[0], 3, padding=1)
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down = temporal_downsample[i] if i < len(temporal_downsample) else False
            downsamples.append(
                _DownResidualBlock(
                    in_dim,
                    out_dim,
                    num_res_blocks,
                    temporal_downsample=t_down,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)
        last_dim = dims[-1]
        self.middle = nn.Sequential(
            _WanResidualBlock(last_dim, last_dim),
            _WanAttentionBlock(last_dim),
            _WanResidualBlock(last_dim, last_dim),
        )
        self.head = nn.Sequential(
            _WanRMSNorm(last_dim, images=False),
            nn.SiLU(),
            _CausalConv3d(last_dim, z_dim, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -_CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            if isinstance(layer, _WanResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        for layer in self.head:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class _WanDecoder3d(nn.Module):
    def __init__(
        self,
        *,
        dim: int = 64,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_upsample: tuple[bool, ...] = (True, True, False),
    ) -> None:
        super().__init__()
        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        self.conv1 = _CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(
            _WanResidualBlock(dims[0], dims[0]),
            _WanAttentionBlock(dims[0]),
            _WanResidualBlock(dims[0], dims[0]),
        )
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up = temporal_upsample[i] if i < len(temporal_upsample) else False
            upsamples.append(
                _UpResidualBlock(
                    in_dim,
                    out_dim,
                    num_res_blocks + 1,
                    temporal_upsample=t_up,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)
        last_dim = dims[-1]
        self.head = nn.Sequential(
            _WanRMSNorm(last_dim, images=False),
            nn.SiLU(),
            _CausalConv3d(last_dim, 12, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -_CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.middle:
            if isinstance(layer, _WanResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk=first_chunk)
        for layer in self.head:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -_CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        (feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x), dim=2
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def _count_causal_conv3d(module: nn.Module) -> int:
    return sum(1 for sub in module.modules() if isinstance(sub, _CausalConv3d))


def _load_state_dict_file(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found at {path}.")
    if path.suffix.lower() == ".safetensors":
        raw = load_file(str(path), device="cpu")
    else:
        raw = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"VAE checkpoint at {path} did not contain a valid state dict.")
    return raw


class Wan22VideoEncoder(nn.Module):
    """Standalone Apache-2.0 Wan2.2-TI2V-5B 48-channel video encoder (plus lightweight toy mode)."""

    def __init__(
        self,
        *,
        latent_channels: int = 48,
        temporal_stride: int = VIDU_S3_TEMPORAL_STRIDE,
        spatial_stride: int = VIDU_S3_SPATIAL_STRIDE,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.temporal_stride = int(temporal_stride)
        self.spatial_stride = int(spatial_stride)
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self._raw_state_loaded = False
        self._uses_full_wan22 = False

        mean = WAN22_LATENT_MEAN[: self.latent_channels]
        std = WAN22_LATENT_STD[: self.latent_channels]
        if len(mean) < self.latent_channels:
            mean = mean + (0.0,) * (self.latent_channels - len(mean))
            std = std + (1.0,) * (self.latent_channels - len(std))
        self.register_buffer("latent_mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1, 1))

        self.encoder: _WanEncoder3d | None = None
        self.conv1: _CausalConv3d | None = None
        self.stem: _CausalConv3d | None = None
        self.proj: nn.Conv3d | None = None

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)
        else:
            self.stem = _CausalConv3d(3, self.latent_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
            self.proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)

    def _load_checkpoint(self, path: Path) -> None:
        state = _load_state_dict_file(path)
        # Case 1: Real Apache-2.0 Wan2.2_VAE.pth checkpoint (encoder.* + conv1.*).
        if "encoder.conv1.weight" in state and "conv1.weight" in state:
            enc_dim = int(state["encoder.conv1.weight"].shape[0])
            z_dim = int(state["conv1.weight"].shape[0]) // 2
            if z_dim != self.latent_channels:
                raise ValueError(
                    f"Wan2.2 VAE checkpoint at {path} has z_dim={z_dim}, expected {self.latent_channels}."
                )
            self.encoder = _WanEncoder3d(
                dim=enc_dim,
                z_dim=z_dim * 2,
                dim_mult=(1, 2, 4, 4),
                num_res_blocks=2,
                temporal_downsample=(False, True, True),
            )
            self.conv1 = _CausalConv3d(z_dim * 2, z_dim * 2, 1)
            enc_sd = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.")}
            conv1_sd = {k[len("conv1.") :]: v for k, v in state.items() if k.startswith("conv1.")}
            self.encoder.load_state_dict(enc_sd, strict=True)
            self.conv1.load_state_dict(conv1_sd, strict=True)
            self._uses_full_wan22 = True
            self._raw_state_loaded = True
            return

        # Case 2: Lightweight synthetic test checkpoint (stem.* + proj.*).
        self.stem = _CausalConv3d(3, self.latent_channels, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)
        expected = set(self.state_dict().keys())
        missing = sorted(expected - set(state.keys()))
        if missing:
            raise ValueError(
                f"Wan2.2 VAE checkpoint at {path} is incompatible with Wan22VideoEncoder "
                f"(missing {len(missing)} required key(s), e.g. {missing[0]!r})."
            )
        self.load_state_dict({k: state[k] for k in expected}, strict=True)
        self._raw_state_loaded = True

    def latent_shape_for(self, frame_count: int, height: int, width: int) -> tuple[int, int, int, int]:
        if frame_count <= 0 or height <= 0 or width <= 0:
            raise ValueError("Video dimensions must be positive.")
        if height % self.spatial_stride != 0 or width % self.spatial_stride != 0:
            raise ValueError(
                f"Height ({height}) and width ({width}) must be divisible by {self.spatial_stride}."
            )
        t_lat = 1 + max(0, (frame_count - 1) // self.temporal_stride)
        return (self.latent_channels, t_lat, height // self.spatial_stride, width // self.spatial_stride)

    @torch.no_grad()
    def encode_video(
        self,
        video: torch.Tensor,
        *,
        pad_to_min_frames: bool = True,
    ) -> tuple[torch.Tensor, int]:
        """Encode [B, 3, T, H, W] in [-1, 1] into normalized [B, C_lat, T_lat, H_lat, W_lat]."""
        if pad_to_min_frames:
            video, expected_frames = pad_video_frames_4k_plus_1(video)
        else:
            expected_frames = int(video.shape[2])
        _, t_lat, h_lat, w_lat = self.latent_shape_for(
            int(video.shape[2]), int(video.shape[3]), int(video.shape[4])
        )
        mean = self.latent_mean.to(device=video.device, dtype=torch.float32)
        std = self.latent_std.to(device=video.device, dtype=torch.float32)

        if self._uses_full_wan22 and self.encoder is not None and self.conv1 is not None:
            param = self.encoder.conv1.weight
            x = _patchify_2x2(video.to(device=param.device, dtype=param.dtype))
            feat_cache: list[Any] = [None] * _count_causal_conv3d(self.encoder)
            t_frames = int(x.shape[2])
            iters = 1 + (t_frames - 1) // 4
            out_chunks: list[torch.Tensor] = []
            for i in range(iters):
                feat_idx = [0]
                chunk = x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
                out_chunks.append(self.encoder(chunk, feat_cache=feat_cache, feat_idx=feat_idx))
            out = torch.cat(out_chunks, dim=2)
            mu, _ = self.conv1(out).chunk(2, dim=1)
            mu = mu.float()
            mean = self.latent_mean.to(device=mu.device, dtype=torch.float32)
            std = self.latent_std.to(device=mu.device, dtype=torch.float32)
            return (mu - mean) / std, expected_frames

        assert self.stem is not None and self.proj is not None
        device = self.stem.weight.device
        dtype = self.stem.weight.dtype
        x = video.to(device=device, dtype=dtype)
        h = F.silu(self.stem(x))
        h = F.interpolate(h, size=(t_lat, h_lat, w_lat), mode="trilinear", align_corners=False)
        z = self.proj(h).float()
        mean = self.latent_mean.to(device=z.device, dtype=torch.float32)
        std = self.latent_std.to(device=z.device, dtype=torch.float32)
        return (z - mean) / std, expected_frames

    @torch.no_grad()
    def encode_reference_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode a single reference image [B, 3, H, W] or [B, 3, 1, H, W] to [B, C_lat, 1, H_lat, W_lat]."""
        if image.ndim == 4:
            image = image.unsqueeze(2)
        latent, _ = self.encode_video(image, pad_to_min_frames=False)
        return latent


class LightVAEDecoder(nn.Module):
    """Standalone Apache-2.0 pruned Wan2.2 / LightVAE 48-channel video decoder (plus toy mode)."""

    def __init__(
        self,
        *,
        latent_channels: int = 48,
        temporal_stride: int = VIDU_S3_TEMPORAL_STRIDE,
        spatial_stride: int = VIDU_S3_SPATIAL_STRIDE,
        checkpoint_path: str | Path | None = None,
        use_ema: bool = True,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.temporal_stride = int(temporal_stride)
        self.spatial_stride = int(spatial_stride)
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self.use_ema = bool(use_ema)
        self._raw_state_loaded = False
        self._uses_full_lightvae = False

        mean = WAN22_LATENT_MEAN[: self.latent_channels]
        std = WAN22_LATENT_STD[: self.latent_channels]
        if len(mean) < self.latent_channels:
            mean = mean + (0.0,) * (self.latent_channels - len(mean))
            std = std + (1.0,) * (self.latent_channels - len(std))
        self.register_buffer("latent_mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1, 1))

        self.conv2: _CausalConv3d | None = None
        self.decoder: _WanDecoder3d | None = None
        self.in_proj: nn.Conv3d | None = None
        self.out_conv: _CausalConv3d | None = None

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)
        else:
            self.in_proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)
            self.out_conv = _CausalConv3d(self.latent_channels, 3, kernel_size=(3, 3, 3), padding=(1, 1, 1))

    def _load_checkpoint(self, path: Path) -> None:
        state = _load_state_dict_file(path)
        # Case 1: Real LightVAE or Wan2.2 decoder checkpoint (ae.student.*, model_ema.*, or decoder.*).
        head_probe_keys = (
            "ae.student.decoder.head.2.weight",
            "model_ema.aestudentdecoderhead2weight",
            "decoder.head.2.weight",
        )
        head_tensor = next((state[k] for k in head_probe_keys if k in state), None)
        if head_tensor is not None:
            dec_dim = int(head_tensor.shape[1])
            self.conv2 = _CausalConv3d(self.latent_channels, self.latent_channels, 1)
            self.decoder = _WanDecoder3d(
                dim=dec_dim,
                z_dim=self.latent_channels,
                dim_mult=(1, 2, 4, 4),
                num_res_blocks=2,
                temporal_upsample=(True, True, False),
            )
            for module, prefix in ((self.decoder, "decoder"), (self.conv2, "conv2")):
                target_sd = module.state_dict()
                loaded_sd: dict[str, torch.Tensor] = {}
                missing: list[str] = []
                for key, ref in target_sd.items():
                    raw_key = f"ae.student.{prefix}.{key}"
                    ema_key = f"model_ema.{raw_key.replace('.', '')}"
                    plain_key = f"{prefix}.{key}"
                    candidates = (
                        (ema_key, raw_key, plain_key)
                        if self.use_ema
                        else (raw_key, plain_key, ema_key)
                    )
                    src = next((state[c] for c in candidates if c in state), None)
                    if src is None:
                        missing.append(plain_key)
                    elif tuple(src.shape) != tuple(ref.shape):
                        raise ValueError(
                            f"LightVAE key {plain_key!r} shape mismatch: checkpoint has {tuple(src.shape)}, "
                            f"expected {tuple(ref.shape)}."
                        )
                    else:
                        loaded_sd[key] = src
                if missing:
                    raise ValueError(
                        f"LightVAE decoder checkpoint at {path} is missing {len(missing)} key(s), "
                        f"e.g. {missing[0]!r}."
                    )
                module.load_state_dict(loaded_sd, strict=True)
            self._uses_full_lightvae = True
            self._raw_state_loaded = True
            return

        # Case 2: Lightweight synthetic test checkpoint (in_proj.* + out_conv.*).
        self.in_proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)
        self.out_conv = _CausalConv3d(self.latent_channels, 3, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        expected = set(self.state_dict().keys())
        missing = sorted(expected - set(state.keys()))
        if missing:
            raise ValueError(
                f"LightVAE decoder checkpoint at {path} is incompatible with LightVAEDecoder "
                f"(missing {len(missing)} required key(s), e.g. {missing[0]!r})."
            )
        self.load_state_dict({k: state[k] for k in expected}, strict=True)
        self._raw_state_loaded = True

    @torch.no_grad()
    def decode(
        self,
        latents: torch.Tensor,
        *,
        expected_frames: int | None = None,
        target_height: int | None = None,
        target_width: int | None = None,
    ) -> torch.Tensor:
        """Decode normalized [B, C_lat, T_lat, H_lat, W_lat] into [-1, 1] video [B, 3, T, H, W]."""
        if latents.ndim != 5:
            raise ValueError(f"Expected 5D latent tensor [B, C, T, H, W], got {tuple(latents.shape)}.")
        t_lat = int(latents.shape[2])
        h_lat = int(latents.shape[3])
        w_lat = int(latents.shape[4])
        t_full = 1 + max(0, t_lat - 1) * self.temporal_stride
        h_full = int(target_height) if target_height is not None else h_lat * self.spatial_stride
        w_full = int(target_width) if target_width is not None else w_lat * self.spatial_stride

        if self._uses_full_lightvae and self.conv2 is not None and self.decoder is not None:
            param = self.conv2.weight
            mean = self.latent_mean.to(device=param.device, dtype=torch.float32)
            std = self.latent_std.to(device=param.device, dtype=torch.float32)
            if expected_frames is not None and expected_frames <= 0:
                raise ValueError("expected_frames must be positive.")
            limit = min(t_full, expected_frames or t_full)
            # Conv3d may change reduction order if its temporal extent changes.
            # Keep the projected latent sequence on the host during decoding.
            z = latents.to(device=param.device, dtype=torch.float32)
            projected = self.conv2((z * std + mean).to(param.dtype)).cpu()
            del z
            feat_cache: list[Any] = [None] * _count_causal_conv3d(self.decoder)
            video = None
            written = 0
            for i in range(t_lat):
                x = projected[:, :, i:i + 1].to(param.device)
                chunk = self.decoder(x, feat_cache=feat_cache, feat_idx=[0], first_chunk=i == 0)
                chunk = _unpatchify_2x2(chunk[:, :, :limit - written]).float().clamp_(-1, 1)
                b, c, t, h, w = chunk.shape
                if ((target_height is not None and h != h_full)
                        or (target_width is not None and w != w_full)):
                    chunk = F.interpolate(
                        chunk.transpose(1, 2).reshape(b * t, c, h, w),
                        size=(h_full, w_full), mode="bilinear", align_corners=False,
                    ).reshape(b, t, c, h_full, w_full).transpose(1, 2)
                if video is None:
                    video = torch.empty(
                        (b, c, limit, *chunk.shape[-2:]), dtype=chunk.dtype,
                        device="cpu", pin_memory=chunk.is_cuda,
                    )
                video[:, :, written:written + t].copy_(chunk, non_blocking=chunk.is_cuda)
                written += t
                del chunk, x
                if written == limit:
                    break
            if video is None or written != limit:
                raise ValueError("LightVAE output does not match the temporal stride.")
            if param.is_cuda:
                torch.cuda.current_stream(param.device).synchronize()
            return video

        assert self.in_proj is not None and self.out_conv is not None
        device = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        mean = self.latent_mean.to(device=device, dtype=torch.float32)
        std = self.latent_std.to(device=device, dtype=torch.float32)
        z = (latents.to(device=device, dtype=torch.float32) * std + mean).to(dtype)
        h = F.silu(self.in_proj(z))
        h = F.interpolate(h, size=(t_full, h_full, w_full), mode="trilinear", align_corners=False)
        video = torch.tanh(self.out_conv(h)).float()
        if expected_frames is not None:
            video = trim_video_frames(video, expected_frames)
        return video
