"""Explicit Open-VC baseline binding and bounded numerical reference.

The contract follows MachGen's BSD-3-Clause Open-VC baseline at
https://github.com/MachGen/open-vc-attention/tree/2e03d3eae851c08f1d4877f4304c27529f7d73a8.
It supports caller-supplied K/V permutations and the provider's online
grouping. Its decoded-probability normalization differs from Mirai's vc_fp8.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys
from typing import Callable

import torch

from mirai.core.models.lowbit_dit_attention import expcast_fp8

OPEN_VC_COMMIT = "2e03d3eae851c08f1d4877f4304c27529f7d73a8"
_SOURCE_URL = "https://github.com/machgen/open-vc-attention"
_TILE = 128


def _distribution() -> importlib.metadata.Distribution:
    dist = importlib.metadata.distribution("open-vc-attn")
    if dist.version != "0.3.0":
        raise RuntimeError("Open-VC requires the pinned 0.3.0 source distribution")
    raw = dist.read_text("direct_url.json")
    try:
        origin = json.loads(raw) if raw is not None else {}
        url = origin.get("url", "").lower().removesuffix("/").removesuffix(".git")
        vcs_info = origin.get("vcs_info", {})
        commit = vcs_info.get("commit_id")
    except (TypeError, ValueError, AttributeError) as exc:
        raise RuntimeError("Open-VC installation provenance is invalid") from exc
    if url != _SOURCE_URL or vcs_info.get("vcs") != "git" or commit != OPEN_VC_COMMIT:
        raise RuntimeError("Open-VC must be installed from the pinned Git commit")
    return dist


def open_vc_status(device: torch.device) -> tuple[bool, str]:
    """Check the optional pinned package and its SM100/SM103 prerequisites."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, "CUDA device required"
    if sys.platform != "linux":
        return False, "Open-VC requires Linux"
    try:
        capability = tuple(torch.cuda.get_device_capability(device))
    except (AssertionError, RuntimeError, ValueError) as exc:
        return False, f"CUDA device unavailable: {exc}"
    if capability not in {(10, 0), (10, 3)}:
        return False, "Open-VC requires SM100 or SM103"
    match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    if match is None or tuple(map(int, match.groups())) < (2, 9):
        return False, "Open-VC requires PyTorch 2.9 or newer"
    cuda_version = torch.version.cuda
    if cuda_version is None or int(cuda_version.split(".", 1)[0]) < 13:
        return False, "Open-VC requires a CUDA 13 PyTorch build"
    try:
        _distribution()
    except (importlib.metadata.PackageNotFoundError, OSError, RuntimeError) as exc:
        return False, str(exc)
    return True, "pinned Open-VC baseline"


def _load_baseline() -> Callable:
    dist = _distribution()
    try:
        module = importlib.import_module("open_vc_attn.baselines")
    except Exception as exc:
        raise RuntimeError("Open-VC baseline dependencies could not be loaded") from exc
    expected = Path(dist.locate_file("open_vc_attn/baselines.py")).resolve()
    actual = getattr(module, "__file__", None)
    if actual is None or Path(actual).resolve() != expected:
        raise RuntimeError("loaded Open-VC baseline does not belong to the pinned distribution")
    function = getattr(module, "vc_attention", None)
    if not callable(function):
        raise RuntimeError("pinned Open-VC baseline is missing vc_attention")
    return function


def _validate(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    permutation: torch.Tensor | None, self_attention: bool, attn_mask: torch.Tensor | None,
    sink: torch.Tensor | None, softcap: float, causal: bool,
    window: tuple[int, int] | None, training: bool,
) -> None:
    if attn_mask is not None or sink is not None or causal or window is not None or softcap != 0:
        raise ValueError("Open-VC does not support masks, sinks, softcap, causal or windows")
    if training or any(t.requires_grad for t in (query, key, value)):
        raise ValueError("Open-VC is inference-only")
    if self_attention is not True:
        raise ValueError("Open-VC requires an explicit self-attention layout")
    if (query.ndim != 4 or query.shape != key.shape or query.shape != value.shape
            or query.shape[0] != 1 or min(query.shape) < 1 or query.shape[-1] != 128):
        raise ValueError("Open-VC requires matching nonempty [1,S,H,128] MHA tensors")
    if any(t.device != query.device or t.dtype != torch.bfloat16 for t in (query, key, value)):
        raise ValueError("Open-VC requires BF16 Q/K/V on one device")
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("Open-VC validation does not support CUDA graph capture")
    if any(not bool(torch.isfinite(t).all()) or bool((t.abs() > 448).any())
           for t in (query, key, value)):
        raise ValueError("Open-VC requires finite Q/K/V in [-448, 448]")
    if permutation is None:
        return
    length, heads = query.shape[1:3]
    if (not isinstance(permutation, torch.Tensor) or permutation.shape != (1, heads, length)
            or permutation.device != query.device or permutation.dtype != torch.int64):
        raise ValueError("permutation must be int64 [1,H,S] on the input device")
    expected = torch.arange(length, device=query.device).expand(1, heads, length)
    if not torch.equal(permutation.sort(dim=-1).values, expected):
        raise ValueError("each head permutation must contain every token exactly once")


def open_vc_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    permutation: torch.Tensor | None, self_attention: bool, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0, causal: bool = False,
    window: tuple[int, int] | None = None, training: bool = False,
) -> torch.Tensor:
    """Run the pinned baseline; `None` selects its online value grouping."""
    _validate(query, key, value, permutation=permutation, self_attention=self_attention,
              attn_mask=attn_mask, sink=sink, softcap=softcap, causal=causal,
              window=window, training=training)
    available, reason = open_vc_status(query.device)
    if not available:
        raise RuntimeError(f"Open-VC unavailable: {reason}")
    baseline = _load_baseline()
    output = baseline(query, key, value, clusters=min(64, query.shape[1]), iterations=4,
                      permutation=permutation)
    if (not isinstance(output, torch.Tensor) or output.shape != query.shape
            or output.dtype != query.dtype or output.device != query.device
            or not bool(torch.isfinite(output).all())):
        raise RuntimeError("Open-VC returned an invalid output")
    return output


def open_vc_reference(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    permutation: torch.Tensor, self_attention: bool, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0, causal: bool = False,
    window: tuple[int, int] | None = None, training: bool = False,
    max_score_elements: int = 4_194_304,
) -> torch.Tensor:
    """Model the baseline's right-to-left 128-key scan in FP32.

    Q/K use unscaled E4M3, V residuals use per-head/channel scales, and the
    BF16-rounded means are restored with the decoded probability mass. Hardware
    FMA and reduction rounding can differ near ExpCast code boundaries.
    """
    if permutation is None:
        raise ValueError("Open-VC reference requires an explicit permutation")
    _validate(query, key, value, permutation=permutation, self_attention=self_attention,
              attn_mask=attn_mask, sink=sink, softcap=softcap, causal=causal,
              window=window, training=training)
    length, heads = query.shape[1:3]
    if max_score_elements < 1 or heads * length * min(length, _TILE) > max_score_elements:
        raise ValueError("Open-VC reference score budget exceeded")
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = query.transpose(1, 2).to(torch.float8_e4m3fn).float()
        indices = permutation.unsqueeze(-1).expand(1, heads, length, 128)
        k = key.transpose(1, 2).gather(2, indices).to(torch.float8_e4m3fn).float()
        v = value.transpose(1, 2).gather(2, indices).float()
        chunks = [v[:, :, i:i + _TILE] for i in range(0, length, _TILE)]
        means = torch.stack([chunk.mean(dim=2) for chunk in chunks], dim=2)
        residual = torch.cat([chunk - means[:, :, i:i + 1] for i, chunk in enumerate(chunks)], dim=2)
        amax = residual.abs().amax(dim=2, keepdim=True)
        scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
        codes = (residual / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        means = (means / scale).to(torch.bfloat16).float()
        maximum = torch.full((1, heads, length, 1), -torch.inf, device=q.device)
        denominator = torch.zeros_like(maximum)
        numerator = torch.zeros((1, heads, length, 128), device=q.device)
        for block in range(len(chunks) - 1, -1, -1):
            start = block * _TILE
            end = min(start + _TILE, length)
            scores = torch.matmul(q, k[:, :, start:end].transpose(-1, -2)) / math.sqrt(128)
            new_maximum = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
            rescale = torch.exp(maximum - new_maximum)
            weights = expcast_fp8(scores - new_maximum)
            mass = weights.sum(dim=-1, keepdim=True)
            numerator = (numerator * rescale + torch.matmul(weights, codes[:, :, start:end])
                         + mass * means[:, :, block:block + 1])
            denominator = denominator * rescale + mass
            maximum = new_maximum
        return ((numerator / denominator) * scale).transpose(1, 2).to(query.dtype)
