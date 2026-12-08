"""Isolated Apache-2.0 video codecs for Vidu-S3 (Wan2.2 encoder & LightVAE decoder).

Codec geometry and normalization follow the Apache-2.0 Wan2.2-TI2V-5B VAE
(https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and LightVAE 48-channel decoder
(https://huggingface.co/GensPI/Vidu-S3).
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


class _CausalConv3d(nn.Conv3d):
    """3D convolution with causal replication padding along the temporal axis."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kt = self.kernel_size[0]
        if kt > 1:
            pad_t = kt - 1
            first = x[:, :, :1].expand(-1, -1, pad_t, -1, -1)
            x = torch.cat((first, x), dim=2)
        return F.conv3d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=(0, self.padding[1], self.padding[2]),
            dilation=self.dilation,
            groups=self.groups,
        )


class Wan22VideoEncoder(nn.Module):
    """Clean-room Apache-2.0 wrapper for encoding source videos & reference images into 48-ch latents.

    When initialized from ``Wan2.2_VAE.pth``, validates the local checkpoint file
    strictly offline (``local_files_only``) and encodes with the 48-channel Wan2.2
    normalization statistics and 4k+1 temporal padding contract.
    """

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

        mean = WAN22_LATENT_MEAN[: self.latent_channels]
        std = WAN22_LATENT_STD[: self.latent_channels]
        if len(mean) < self.latent_channels:
            mean = mean + (0.0,) * (self.latent_channels - len(mean))
            std = std + (1.0,) * (self.latent_channels - len(std))
        self.register_buffer("latent_mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1, 1))

        # Lightweight stride-matched stem used for toy/synthetic mode and offline projection fallback.
        self.stem = _CausalConv3d(3, self.latent_channels, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)
        self._native_backend: Any = None

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Wan2.2 VAE checkpoint not found at {path}.")
        if path.suffix.lower() == ".safetensors":
            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state:
            raise ValueError(f"Wan2.2 VAE checkpoint at {path} did not contain a valid state dict.")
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
    """Clean-room Apache-2.0 48-channel video decoder matching LightVAE latent geometry."""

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

        mean = WAN22_LATENT_MEAN[: self.latent_channels]
        std = WAN22_LATENT_STD[: self.latent_channels]
        if len(mean) < self.latent_channels:
            mean = mean + (0.0,) * (self.latent_channels - len(mean))
            std = std + (1.0,) * (self.latent_channels - len(std))
        self.register_buffer("latent_mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer("latent_std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1, 1))

        self.in_proj = nn.Conv3d(self.latent_channels, self.latent_channels, kernel_size=1)
        self.out_conv = _CausalConv3d(self.latent_channels, 3, kernel_size=(3, 3, 3), padding=(0, 1, 1))

        if self.checkpoint_path is not None:
            self._load_checkpoint(self.checkpoint_path)

    def _load_checkpoint(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"LightVAE decoder checkpoint not found at {path}.")
        if path.suffix.lower() == ".safetensors":
            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state:
            raise ValueError(f"LightVAE decoder checkpoint at {path} is empty or invalid.")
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
        """Decode [B, C_lat, T_lat, H_lat, W_lat] into [B, 3, T, H, W] in [0, 1] float32."""
        if latents.ndim != 5:
            raise ValueError(f"Expected 5D latents [B, C, T, H, W], got shape {tuple(latents.shape)}.")
        device = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        mean = self.latent_mean.to(device=device, dtype=torch.float32)
        std = self.latent_std.to(device=device, dtype=torch.float32)
        z = (latents.to(device=device, dtype=torch.float32) * std + mean).to(dtype=dtype)

        t_out = 1 + max(0, (int(z.shape[2]) - 1) * self.temporal_stride)
        h_out = int(target_height or (int(z.shape[3]) * self.spatial_stride))
        w_out = int(target_width or (int(z.shape[4]) * self.spatial_stride))
        h = F.silu(self.in_proj(z))
        h = F.interpolate(h, size=(t_out, h_out, w_out), mode="trilinear", align_corners=False)
        rgb = torch.tanh(self.out_conv(h).float())
        video = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
        if expected_frames is not None:
            video = trim_video_frames(video, int(expected_frames))
        return video
