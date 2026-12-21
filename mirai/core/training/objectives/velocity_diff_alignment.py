"""Coordinate, timestep, flow-shift, and VAE alignment helpers for Velocity-Diff."""

from __future__ import annotations

import math
from typing import Literal

import torch

from mirai.core.training.objectives.velocity_diff_artifact import VAESignature

_VALID_T_CONVENTIONS = frozenset({"noise_at_1", "noise_at_0"})


def _channel_axis_param(
    values: tuple[float, ...],
    reference: torch.Tensor,
    *,
    channel_dim: int | None = None,
) -> torch.Tensor:
    shape = [1] * reference.ndim
    if channel_dim is not None:
        axis = int(channel_dim) % reference.ndim
        if reference.shape[axis] != len(values):
            raise ValueError(
                f"Expected {len(values)} channels along axis {axis}, got shape {tuple(reference.shape)}."
            )
    elif reference.ndim >= 4 and reference.shape[1] == len(values):
        axis = 1
    elif reference.ndim == 3 and reference.shape[1] == len(values) and reference.shape[2] == len(values):
        raise ValueError(
            f"Ambiguous channel axis for tensor shape {tuple(reference.shape)} with {len(values)} channels; "
            "pass explicit channel_dim."
        )
    elif reference.ndim > 1 and reference.shape[1] == len(values):
        axis = 1
    elif reference.shape[-1] == len(values):
        axis = reference.ndim - 1
    elif reference.shape[0] == len(values):
        axis = 0
    else:
        raise ValueError(
            f"Cannot broadcast {len(values)}-channel VAE stats onto tensor shape {tuple(reference.shape)}."
        )
    shape[axis] = len(values)
    return torch.tensor(values, device=reference.device, dtype=torch.float32).reshape(shape)


def check_vae_compatibility(
    src: VAESignature,
    dst: VAESignature,
    *,
    atol: float = 1e-6,
) -> Literal["exact", "affine_rescale"]:
    if src.vae_weights_sha256 != dst.vae_weights_sha256:
        raise ValueError(
            "Velocity-Diff VAE weights SHA-256 mismatch: "
            f"src={src.vae_weights_sha256!r} != dst={dst.vae_weights_sha256!r}."
        )
    if (
        src.latent_channels != dst.latent_channels
        or src.spatial_stride != dst.spatial_stride
        or src.temporal_stride != dst.temporal_stride
    ):
        raise ValueError(
            "Velocity-Diff VAE latent geometry mismatch: "
            f"src=({src.latent_channels}, {src.spatial_stride}, {src.temporal_stride}) != "
            f"dst=({dst.latent_channels}, {dst.spatial_stride}, {dst.temporal_stride})."
        )
    if src.normalization_convention != dst.normalization_convention:
        raise ValueError(
            "Velocity-Diff VAE normalization_convention mismatch: "
            f"src={src.normalization_convention!r} != dst={dst.normalization_convention!r}."
        )
    mean_match = all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=atol)
        for a, b in zip(src.channel_mean, dst.channel_mean, strict=True)
    )
    std_match = all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=atol)
        for a, b in zip(src.channel_std, dst.channel_std, strict=True)
    )
    return "exact" if (mean_match and std_match) else "affine_rescale"


def map_timestep_convention(
    t: torch.Tensor | float,
    src_convention: str,
    dst_convention: str,
) -> torch.Tensor | float:
    if src_convention not in _VALID_T_CONVENTIONS:
        raise ValueError(f"Unknown src_convention: {src_convention!r}.")
    if dst_convention not in _VALID_T_CONVENTIONS:
        raise ValueError(f"Unknown dst_convention: {dst_convention!r}.")
    if src_convention == dst_convention:
        return t
    return 1.0 - t


def map_flow_shift_via_snr(
    t_src: torch.Tensor | float,
    src_shift: float,
    dst_shift: float,
) -> torch.Tensor | float:
    s_s = float(src_shift)
    s_d = float(dst_shift)
    if not math.isfinite(s_s) or s_s <= 0.0 or not math.isfinite(s_d) or s_d <= 0.0:
        raise ValueError(
            f"Flow shifts must be finite and > 0, got src={src_shift!r}, dst={dst_shift!r}."
        )
    q = (s_s * t_src) / (1.0 + (s_s - 1.0) * t_src)
    t_d = q / (s_d - (s_d - 1.0) * q)
    if isinstance(t_d, torch.Tensor):
        return t_d.clamp(0.0, 1.0)
    return min(1.0, max(0.0, float(t_d)))


def align_carrier_latent(
    z_0_src: torch.Tensor,
    *,
    src_sig: VAESignature,
    dst_sig: VAESignature,
    channel_dim: int | None = None,
) -> torch.Tensor:
    mode = check_vae_compatibility(src_sig, dst_sig)
    if mode == "exact":
        return z_0_src
    mu_src = _channel_axis_param(src_sig.channel_mean, z_0_src, channel_dim=channel_dim)
    sigma_src = _channel_axis_param(src_sig.channel_std, z_0_src, channel_dim=channel_dim)
    mu_dst = _channel_axis_param(dst_sig.channel_mean, z_0_src, channel_dim=channel_dim)
    sigma_dst = _channel_axis_param(dst_sig.channel_std, z_0_src, channel_dim=channel_dim)
    raw = z_0_src.float() * sigma_src + mu_src
    return ((raw - mu_dst) / sigma_dst).to(dtype=z_0_src.dtype)


def align_velocity_delta(
    dv_src: torch.Tensor,
    *,
    src_sig: VAESignature,
    dst_sig: VAESignature,
    src_t_conv: str,
    dst_t_conv: str,
    src_v_sign: int,
    dst_v_sign: int,
    channel_dim: int | None = None,
    t_src: torch.Tensor | float | None = None,
    src_shift: float | None = None,
    dst_shift: float | None = None,
) -> torch.Tensor:
    if src_t_conv not in _VALID_T_CONVENTIONS or dst_t_conv not in _VALID_T_CONVENTIONS:
        raise ValueError(
            f"Invalid t_convention pair: src={src_t_conv!r}, dst={dst_t_conv!r}."
        )
    if int(src_v_sign) not in {-1, 1} or int(dst_v_sign) not in {-1, 1}:
        raise ValueError(
            f"v_sign values must be 1 or -1, got src={src_v_sign!r}, dst={dst_v_sign!r}."
        )
    mode = check_vae_compatibility(src_sig, dst_sig)
    sign_factor = float(
        int(src_v_sign) * int(dst_v_sign) * (-1 if src_t_conv != dst_t_conv else 1)
    )
    out = dv_src.float() * sign_factor
    if src_shift is not None and dst_shift is not None and not math.isclose(float(src_shift), float(dst_shift)):
        if t_src is None:
            raise ValueError(
                "align_velocity_delta requires t_src when src_shift != dst_shift to apply dt_src/dt_dst Jacobian."
            )
        s_s = float(src_shift)
        s_d = float(dst_shift)
        t_src_canon = map_timestep_convention(t_src, src_t_conv, "noise_at_1")
        t_dst_canon = map_flow_shift_via_snr(t_src_canon, s_s, s_d)
        # Chain rule in canonical noise_at_1 coordinates:
        # q(t) = s*t / (1 + (s-1)*t), dq/dt = s / (1 + (s-1)*t)^2
        # |dt_src/dt_dst| = (dq/dt_dst) / (dq/dt_src) (sign flip already in sign_factor)
        dq_dt_src = s_s / ((1.0 + (s_s - 1.0) * t_src_canon) ** 2)
        dq_dt_dst = s_d / ((1.0 + (s_d - 1.0) * t_dst_canon) ** 2)
        jac = dq_dt_dst / dq_dt_src
        if isinstance(jac, torch.Tensor):
            while jac.ndim < out.ndim:
                jac = jac.unsqueeze(-1)
            jac = jac.to(device=out.device, dtype=torch.float32)
        out = out * jac
    if mode == "affine_rescale":
        sigma_src = _channel_axis_param(src_sig.channel_std, dv_src, channel_dim=channel_dim)
        sigma_dst = _channel_axis_param(dst_sig.channel_std, dv_src, channel_dim=channel_dim)
        out = out * (sigma_src / sigma_dst)
    return out.to(dtype=dv_src.dtype)


def compute_alpha_schedule(
    t_canonical: torch.Tensor | float,
    alpha: float,
    mode: str,
) -> torch.Tensor | float:
    a = float(alpha)
    if not math.isfinite(a):
        raise ValueError(f"alpha must be finite, got {alpha!r}.")
    key = str(mode).strip().lower()
    if key == "constant":
        if isinstance(t_canonical, torch.Tensor):
            return torch.full(
                t_canonical.shape, a, device=t_canonical.device, dtype=torch.float32
            )
        return a
    if isinstance(t_canonical, torch.Tensor):
        t_f = t_canonical.float()
    else:
        t_f = float(t_canonical)
    if key == "linear_t":
        return a * t_f
    if key == "cosine_high_t":
        if isinstance(t_f, torch.Tensor):
            return a * 0.5 * (1.0 - torch.cos(math.pi * t_f))
        return a * 0.5 * (1.0 - math.cos(math.pi * t_f))
    if key == "bandpass":
        return 4.0 * a * t_f * (1.0 - t_f)
    raise ValueError(
        f"Unknown alpha_schedule mode {mode!r}; expected one of "
        "'constant', 'linear_t', 'cosine_high_t', 'bandpass'."
    )


def clip_delta_norm(dv: torch.Tensor, clip_norm: float) -> torch.Tensor:
    limit = float(clip_norm)
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError(f"clip_norm must be finite and >= 0, got {clip_norm!r}.")
    if limit == 0.0:
        return dv
    if dv.ndim <= 1:
        norm = dv.float().norm().clamp_min(1e-12)
        scale = (limit / norm).clamp_max(1.0)
        return (dv.float() * scale).to(dtype=dv.dtype)
    dims = tuple(range(1, dv.ndim))
    norms = dv.float().pow(2).sum(dim=dims, keepdim=True).sqrt().clamp_min(1e-12)
    scale = (limit / norms).clamp_max(1.0)
    return (dv.float() * scale).to(dtype=dv.dtype)


def apply_modality_mask(
    dv: torch.Tensor,
    mode: str,
    video_slice: slice | tuple[slice, ...] | None = None,
) -> torch.Tensor:
    key = str(mode).strip().lower()
    if key == "all":
        return dv
    if key == "video_only":
        if video_slice is None:
            raise ValueError(
                "velocity_diff_modality_mask='video_only' requires a provider video_modality_slice."
            )
        masked = torch.zeros_like(dv)
        masked[video_slice] = dv[video_slice]
        return masked
    raise ValueError(
        f"Unknown modality_mask mode {mode!r}; expected 'all' or 'video_only'."
    )
