"""Bounded reference, explicit kernel contract, and native MXFP4 DiT attention.

V-Smooth and ExpCast follow https://arxiv.org/abs/2609.15810; UOS and PNQ
follow https://arxiv.org/abs/2607.24377. The eager implementation materializes
attention scores and is a numerical reference, not a fused low-bit kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import importlib.util
import math
import re
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from mirai.core.models.nvfp4_sparse_attention import VSQARequest


class LowBitMode(str, Enum):
    VC_FP8 = "vc_fp8"
    MX_FP4 = "mx_fp4"
    MX_FP4_SEQUENCE_V = "mx_fp4_sequence_v"
    NVFP4_VSQA = "nvfp4_vsqa"
    QK4V8_MPFA = "qk4v8_mpfa"


class VSQAKernelNumerics(str, Enum):
    """The VSQA reference a kernel implements, including its block partition."""

    ZEN_NVFP4_EFQ = "zen_nvfp4_efq"


@dataclass(frozen=True)
class LowBitAttentionPolicy:
    """Numerical policy and reference workspace limits.

    Native MXFP4 bounds each score and padded PNQ temporary by
    ``max_score_elements``. For sparse VSQA, the same limit bounds
    score-dependent workspace in FP32-element equivalents. Linear Q/K/V and
    their quantization buffers are separate.
    """

    mode: LowBitMode
    value_block_size: int = 128
    cluster_iterations: int = 3
    max_score_elements: int = 4_194_304
    vsqa: VSQARequest | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, LowBitMode):
            raise TypeError("mode must be a LowBitMode")
        if self.value_block_size < 1 or self.cluster_iterations < 1 or self.max_score_elements < 1:
            raise ValueError("low-bit reference bounds must be positive")
        if self.vsqa is not None:
            from mirai.core.models.nvfp4_sparse_attention import VSQARequest
            if not isinstance(self.vsqa, VSQARequest) or self.mode != LowBitMode.NVFP4_VSQA:
                raise ValueError("VSQA request requires nvfp4_vsqa mode")


@dataclass(frozen=True)
class LowBitKernelCapabilities:
    modes: frozenset[LowBitMode]
    devices: frozenset[tuple[int, int]]
    masks: bool = False
    gqa: bool = False
    sinks: bool = False
    softcap: bool = False
    causal: bool = False
    window: bool = False
    vsqa: bool = False
    vsqa_numerics: VSQAKernelNumerics | None = None
    vsqa_global_tokens: bool = False


class LowBitAttentionKernel(Protocol):
    """Registered kernels must report their installed, device-specific support."""

    def availability(self, device: torch.device) -> tuple[LowBitKernelCapabilities | None, str]: ...

    def execute(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
        policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None,
        sink: torch.Tensor | None, softcap: float, causal: bool,
        window: tuple[int, int] | None,
    ) -> torch.Tensor: ...


_KERNEL: LowBitAttentionKernel | None = None


def register_lowbit_attention_kernel(kernel: LowBitAttentionKernel | None) -> None:
    """Explicitly install or clear a kernel; no optional package is imported."""
    global _KERNEL
    _KERNEL = kernel


def _lowbit_kernel_capabilities(
    mode: LowBitMode, device: torch.device,
) -> tuple[LowBitAttentionKernel | None, LowBitKernelCapabilities | None, str]:
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None, "CUDA device required"
    kernel = _KERNEL
    if kernel is None:
        return None, None, "no low-bit attention kernel provider registered"
    capabilities, reason = kernel.availability(device)
    if capabilities is None:
        return None, None, reason
    if not isinstance(capabilities, LowBitKernelCapabilities):
        return None, None, "provider returned invalid low-bit kernel capabilities"
    capability = tuple(torch.cuda.get_device_capability(device))
    if mode not in capabilities.modes or capability not in capabilities.devices:
        return None, None, "provider does not support this mode and CUDA capability"
    if mode == LowBitMode.NVFP4_VSQA:
        if capabilities.vsqa is not True:
            return None, None, "provider does not advertise VSQA support"
        if capabilities.vsqa_numerics is not VSQAKernelNumerics.ZEN_NVFP4_EFQ:
            return None, None, (
                "VSQA provider must declare VSQAKernelNumerics.ZEN_NVFP4_EFQ; "
                "sparse SageAttention3 uses different quantization and normalization"
            )
    return kernel, capabilities, reason


def lowbit_kernel_status(mode: LowBitMode, device: torch.device) -> tuple[bool, str]:
    _, capabilities, reason = _lowbit_kernel_capabilities(mode, device)
    return capabilities is not None, reason


def execute_lowbit_kernel(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
) -> torch.Tensor:
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("low-bit attention does not support CUDA graph capture")
    _validate_inputs(query, key, value)
    if policy.mode == LowBitMode.NVFP4_VSQA:
        from mirai.core.models.nvfp4_sparse_attention import validate_vsqa_request
        validate_vsqa_request(query, key, value, policy.vsqa, attn_mask=attn_mask,
                              sink=sink, softcap=softcap, causal=causal, window=window)
    if not math.isfinite(softcap):
        raise ValueError("attention softcap must be finite")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, sink) if t is not None):
        raise ValueError("low-bit attention kernels are inference-only")
    if torch.is_grad_enabled() and policy.vsqa is not None and policy.vsqa.gate.requires_grad:
        raise ValueError("low-bit attention kernels are inference-only")
    kernel, caps, reason = _lowbit_kernel_capabilities(policy.mode, query.device)
    if kernel is None or caps is None:
        raise RuntimeError(f"low-bit attention kernel unavailable: {reason}")
    requested = ((attn_mask is not None, caps.masks, "mask"),
                 (query.shape[2] != key.shape[2], caps.gqa, "GQA"),
                 (sink is not None and sink.numel() > 0, caps.sinks, "sinks"),
                 (softcap > 0, caps.softcap, "softcap"),
                 (causal, caps.causal, "causal mask"),
                 (window is not None, caps.window, "window mask"),
                 (policy.mode == LowBitMode.NVFP4_VSQA, caps.vsqa, "VSQA"),
                 (policy.vsqa is not None and policy.vsqa.global_tokens > 0,
                  caps.vsqa_global_tokens is True, "VSQA global tokens"))
    for active, supported, feature in requested:
        if active and not supported:
            raise ValueError(f"low-bit attention kernel does not support {feature}")
    output = kernel.execute(query, key, value, policy=policy, attn_mask=attn_mask,
                            sink=sink, softcap=softcap, causal=causal, window=window)
    if (not isinstance(output, torch.Tensor)
            or output.shape != (*query.shape[:-1], value.shape[-1])
            or output.device != query.device or output.dtype != query.dtype):
        raise RuntimeError("low-bit kernel returned an invalid output layout, device, or dtype")
    return output


def _quant_e4m3(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    magnitude = (value.abs() / safe).clamp(max=448.0)
    exponent = torch.floor(torch.log2(magnitude.clamp_min(2.0 ** -30))).clamp(min=-6)
    step = torch.exp2(exponent - 3)
    rounded = (torch.round(magnitude / step) * step).clamp(max=448.0)
    return torch.copysign(rounded * safe, value)


@dataclass(frozen=True)
class MXFP4UOSPayload:
    """Packed nibble pairs and E8M0 scale bytes for 32-element UOS blocks.

    ``codes`` is flattened as ``rows * (columns // 32)`` records of 16 bytes;
    the first value in a pair occupies the low nibble. ``columns`` is the
    zero-padded hardware contraction width, while ``logical_columns`` is the
    unpadded width visible to the reference implementation.
    """

    codes: torch.Tensor
    scales: torch.Tensor
    rows: int
    columns: int
    logical_columns: int

    def __post_init__(self) -> None:
        if self.rows < 1 or self.columns < 32 or self.columns % 32:
            raise ValueError("MXFP4 payloads require rows and a positive 32-element multiple")
        if self.logical_columns < 1 or self.logical_columns > self.columns:
            raise ValueError("MXFP4 logical width must fit the padded payload")
        groups = self.columns // 32
        if tuple(self.codes.shape) != (self.rows * groups, 16) or self.codes.dtype != torch.uint8:
            raise ValueError("MXFP4 codes must be uint8 with row-major packed blocks")
        if tuple(self.scales.shape) != (self.rows * groups,) or self.scales.dtype != torch.uint8:
            raise ValueError("MXFP4 scales must be one E8M0 byte per block")
        if self.codes.device != self.scales.device:
            raise ValueError("MXFP4 codes and scales must share a device")


def _mxfp4_uos_scales(
    blocks: torch.Tensor, *, allow_underflow: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E8M0 scale codes and raw scales for 32-element blocks."""
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    if not bool(torch.isfinite(maximum).all()):
        raise ValueError("MXFP4 UOS scale is outside the E8M0 range")
    scaled = maximum / 7.25
    if allow_underflow:
        has_scaled = scaled > 0
        safe_scaled = torch.where(has_scaled, scaled, torch.ones_like(scaled))
        exponent = torch.ceil(torch.log2(safe_scaled))
        invalid = has_scaled & ((exponent > 127) | ~torch.isfinite(exponent))
        if bool(invalid.any()):
            raise ValueError("MXFP4 UOS scale is outside the E8M0 range")
        active = has_scaled & (exponent >= -127)
    else:
        safe_maximum = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        exponent = torch.ceil(torch.log2(safe_maximum / 7.25))
        if bool(((maximum > 0) & ((exponent < -127) | (exponent > 127) | ~torch.isfinite(exponent))).any()):
            raise ValueError("MXFP4 UOS scale is outside the E8M0 range")
        active = maximum > 0
    scale_exponent = torch.where(active, exponent, torch.zeros_like(exponent))
    scale = torch.where(active, torch.exp2(scale_exponent), torch.ones_like(maximum))
    scale_codes = (scale_exponent.squeeze(-1) + 127).to(torch.uint8)
    return scale_codes, scale


def _mxfp4_uos_encode(
    blocks: torch.Tensor, *, allow_underflow: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode E2M1 nibbles and return their decoded values for one block tensor."""
    scale_codes, scale = _mxfp4_uos_scales(blocks, allow_underflow=allow_underflow)
    levels = blocks.new_tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    magnitude = (blocks.abs() / scale).clamp(max=6.0)
    boundaries = (levels[:-1] + levels[1:]) / 2
    index = torch.bucketize(magnitude.contiguous(), boundaries, right=False)
    lower = index.clamp(max=6)
    tie = (index < 7) & (magnitude == boundaries[lower]) & ((lower % 2) == 1)
    index = index + tie.to(index.dtype)
    decoded = torch.copysign(levels[index] * scale, blocks)
    codes = index.to(torch.uint8) | (torch.signbit(blocks).to(torch.uint8) << 3)
    return codes, scale_codes, decoded


def mxfp4_uos_quantize(
    value: torch.Tensor, *, block_size: int = 32, allow_underflow: bool = False,
) -> torch.Tensor:
    """Dequantized E2M1 values with E8M0 UOS scales on the last axis."""
    if block_size != 32:
        raise ValueError("MXFP4 requires 32-element blocks")
    length = value.shape[-1]
    if length == 0:
        return value.float()
    padded = F.pad(value.float(), (0, (-length) % block_size))
    blocks = padded.reshape(*padded.shape[:-1], -1, block_size)
    _, _, decoded = _mxfp4_uos_encode(blocks, allow_underflow=allow_underflow)
    return decoded.reshape(*padded.shape)[..., :length]


def mxfp4_uos_quantize_sequence(value: torch.Tensor, *, block_size: int = 32) -> torch.Tensor:
    """Dequantized MXFP4 UOS values with blocks along the sequence axis."""
    rotated = mxfp4_uos_quantize(value.transpose(-1, -2), block_size=block_size)
    return rotated.transpose(-1, -2)


def _mxfp4_uos_pack_and_decoded(
    value: torch.Tensor, *, block_size: int = 32, allow_underflow: bool = False,
) -> tuple[MXFP4UOSPayload, torch.Tensor]:
    """Pack UOS blocks and retain the decoded block tensor from the shared encoder."""
    if block_size != 32:
        raise ValueError("MXFP4 requires 32-element blocks")
    if not isinstance(value, torch.Tensor) or value.ndim < 1:
        raise TypeError("MXFP4 packing requires a tensor with a quantization axis")
    length = int(value.shape[-1])
    if length == 0:
        raise ValueError("MXFP4 packing requires a nonempty quantization axis")
    rows = 1
    for extent in value.shape[:-1]:
        rows *= int(extent)
    if rows < 1:
        raise ValueError("MXFP4 packing requires at least one row")
    width = length + ((-length) % block_size)
    padded = F.pad(value.float(), (0, width - length))
    blocks = padded.reshape(*padded.shape[:-1], -1, block_size)
    codes, scale_codes, decoded = _mxfp4_uos_encode(blocks, allow_underflow=allow_underflow)
    matrix = codes.reshape(rows, -1, block_size)
    packed = matrix[..., 0::2] | (matrix[..., 1::2] << 4)
    payload = MXFP4UOSPayload(
        codes=packed.reshape(rows * (width // block_size), block_size // 2).contiguous(),
        scales=scale_codes.reshape(rows * (width // block_size)).contiguous(),
        rows=rows,
        columns=width,
        logical_columns=length,
    )
    return payload, decoded


def mxfp4_uos_pack(value: torch.Tensor, *, block_size: int = 32) -> MXFP4UOSPayload:
    """Pack last-axis MXFP4 UOS blocks in the layout consumed by ``tl.dot_scaled``."""
    payload, _ = _mxfp4_uos_pack_and_decoded(value, block_size=block_size)
    return payload


def mxfp4_uos_unpack(payload: MXFP4UOSPayload) -> torch.Tensor:
    """Decode a packed payload to FP32 with padded columns retained."""
    if not isinstance(payload, MXFP4UOSPayload):
        raise TypeError("payload must be an MXFP4UOSPayload")
    groups = payload.columns // 32
    pairs = payload.codes.reshape(payload.rows, groups, 16)
    unpacked = torch.empty((payload.rows, groups, 32), dtype=torch.uint8, device=payload.codes.device)
    unpacked[..., 0::2] = pairs & 0x0F
    unpacked[..., 1::2] = pairs >> 4
    levels = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
                          dtype=torch.float32, device=payload.codes.device)
    scale = torch.exp2(payload.scales.float() - 127.0).reshape(payload.rows, groups, 1)
    magnitude = levels[(unpacked & 0x07).long()] * scale
    decoded = torch.where((unpacked & 0x08) != 0, -magnitude, magnitude)
    return decoded.reshape(payload.rows, payload.columns)


def _payload_row_slice(payload: MXFP4UOSPayload, start: int, stop: int) -> MXFP4UOSPayload:
    groups = payload.columns // 32
    if start < 0 or stop > payload.rows or stop <= start:
        raise ValueError("invalid MXFP4 payload row slice")
    return MXFP4UOSPayload(
        codes=payload.codes[start * groups:stop * groups],
        scales=payload.scales[start * groups:stop * groups],
        rows=stop - start,
        columns=payload.columns,
        logical_columns=payload.logical_columns,
    )


def expcast_fp8(shifted_scores: torch.Tensor) -> torch.Tensor:
    """Decode Eq. 7's E4M3 byte and undo the common 2**8 scale."""
    u = shifted_scores.float() * math.log2(math.e)
    code = torch.round(8 * u + 119.65).clamp(0, 120).to(torch.int64)
    exponent = torch.div(code, 8, rounding_mode="floor")
    mantissa = code.remainder(8).float()
    normal = torch.exp2(exponent.float() - 7) * (1 + mantissa / 8)
    subnormal = mantissa * (2.0 ** -9)
    return torch.where(exponent == 0, subnormal, normal) / 256.0


def pnq_unnormalized(shifted_scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize exponentials once for both PNQ accumulation paths."""
    weights = mxfp4_uos_quantize(torch.exp(shifted_scores.float()), allow_underflow=True)
    return weights, weights.sum(dim=-1, keepdim=True)


def _hadamard(value: torch.Tensor) -> torch.Tensor:
    length = value.shape[-1]
    target = 1 << (length - 1).bit_length()
    result = F.pad(value, (0, target - length))
    width = 1
    while width < target:
        pairs = result.reshape(*result.shape[:-1], -1, 2, width)
        left, right = pairs.unbind(dim=-2)
        result = torch.stack((left + right, left - right), dim=-2).reshape(result.shape)
        width *= 2
    return result / math.sqrt(target)


def _permutation(value: torch.Tensor, block_size: int, iterations: int) -> torch.Tensor:
    """Cluster independently for each batch and KV head, then sort labels."""
    count = value.shape[-2]
    clusters = (count + block_size - 1) // block_size
    positions = torch.linspace(0, count - 1, clusters, device=value.device).long()
    centers = value.index_select(-2, positions)
    for _ in range(iterations):
        distances = (value.square().sum(-1, keepdim=True)
                     + centers.square().sum(-1).unsqueeze(-2)
                     - 2 * torch.matmul(value, centers.transpose(-1, -2)))
        labels = distances.argmin(-1)
        sums = torch.zeros_like(centers).scatter_add(
            -2, labels.unsqueeze(-1).expand_as(value), value
        )
        counts = torch.zeros_like(centers[..., :1]).scatter_add(
            -2, labels.unsqueeze(-1), torch.ones_like(labels.unsqueeze(-1), dtype=value.dtype)
        )
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return torch.argsort(labels, dim=-1, stable=True)


def _validate_inputs(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
    if any(t.ndim != 4 for t in (query, key, value)):
        raise ValueError("low-bit attention requires BSHD tensors")
    if query.device != key.device or key.device != value.device:
        raise ValueError("Q/K/V must be on the same device")
    if not all(t.is_floating_point() for t in (query, key, value)):
        raise ValueError("Q/K/V must be floating-point tensors")
    if (query.shape[0] == 0 or query.shape[1] == 0 or query.shape[2] == 0
            or query.shape[0] != key.shape[0] or key.shape[:3] != value.shape[:3]
            or query.shape[-1] != key.shape[-1] or query.shape[-1] == 0
            or key.shape[1] == 0 or key.shape[2] == 0
            or query.shape[2] % key.shape[2]):
        raise ValueError("incompatible Q/K/V shapes or GQA head counts")
    if any(not bool(torch.isfinite(t).all()) for t in (query, key, value)):
        raise ValueError("Q/K/V must be finite")


def _logits(
    q: torch.Tensor, k: torch.Tensor, *, original_dim: int,
    attn_mask: torch.Tensor | None, permutation: torch.Tensor | None,
    causal: bool, window: tuple[int, int] | None, softcap: float,
    score_bias: torch.Tensor | None = None,
    precomputed_scores: torch.Tensor | None = None,
    query_offset: int = 0, mask_validated: bool = False,
) -> torch.Tensor:
    batch, heads, nq, _ = q.shape
    nk = k.shape[-2]
    if precomputed_scores is None:
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(original_dim)
    else:
        if (precomputed_scores.shape != (batch, heads, nq, nk)
                or precomputed_scores.device != q.device):
            raise ValueError("precomputed attention scores have an invalid shape or device")
        scores = precomputed_scores.float()
    if score_bias is not None:
        scores = scores + score_bias
    if softcap > 0:
        scores = softcap * torch.tanh(scores / softcap)
    logical_mask = None
    if attn_mask is not None:
        if attn_mask.device != q.device:
            raise ValueError("attention mask must be on the Q/K/V device")
        logical_mask = torch.broadcast_to(attn_mask, (batch, heads, nq, nk))
        if logical_mask.dtype != torch.bool:
            logical_mask = logical_mask.float()
            if not mask_validated and bool((torch.isnan(logical_mask) | torch.isposinf(logical_mask)).any()):
                raise ValueError("attention mask cannot contain NaN or positive infinity")
    if causal or window is not None:
        qi = torch.arange(query_offset, query_offset + nq, device=q.device).view(1, 1, nq, 1)
        ki = torch.arange(nk, device=q.device).view(1, 1, 1, nk)
        visible = torch.ones((1, 1, nq, nk), dtype=torch.bool, device=q.device)
        if causal:
            visible = visible & (ki <= qi)
        if window is not None:
            left, right = window
            if left < 0 or right < 0:
                raise ValueError("attention window extents must be non-negative")
            visible = visible & (ki >= qi - left) & (ki <= qi + right)
        if logical_mask is None:
            logical_mask = visible.expand(batch, heads, nq, nk)
        elif logical_mask.dtype == torch.bool:
            logical_mask = logical_mask & visible
        else:
            logical_mask = logical_mask.masked_fill(~visible, -torch.inf)
    if logical_mask is not None:
        if permutation is not None:
            logical_mask = logical_mask.gather(-1, permutation.unsqueeze(-2).expand(-1, -1, nq, -1))
        if logical_mask.dtype == torch.bool:
            scores = scores.masked_fill(~logical_mask, -torch.inf)
        else:
            scores = scores + logical_mask
    return scores


def _weights(
    scores: torch.Tensor, sink: torch.Tensor | None, *, sink_validated: bool = False,
) -> tuple[torch.Tensor, int]:
    heads = scores.shape[1]
    if sink is not None and sink.numel():
        if sink.ndim != 2 or sink.shape[1] != heads or sink.device != scores.device:
            raise ValueError("sink must have shape [sink_tokens, query_heads] on the input device")
        if not sink_validated and bool((torch.isnan(sink) | torch.isposinf(sink)).any()):
            raise ValueError("sink logits cannot contain NaN or positive infinity")
        extra = sink.float().transpose(0, 1).view(1, heads, 1, -1).expand(
            scores.shape[0], -1, scores.shape[2], -1
        )
        scores = torch.cat((scores, extra), dim=-1)
    maximum = scores.amax(dim=-1, keepdim=True)
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    return scores - maximum, scores.shape[-1]


def _lowbit_attention_reference_impl(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
    permutation: torch.Tensor | None = None, quantized: bool = True,
) -> torch.Tensor:
    """Evaluate BSHD attention with exact dense or quantized low-bit math.

    ``permutation`` is [batch, KV heads, key tokens] and indexes logical keys.
    All masks and sink logits are specified before the joint K/V permutation.
    """
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("low-bit attention reference does not support CUDA graph capture")
    _validate_inputs(query, key, value)
    if not math.isfinite(softcap):
        raise ValueError("attention softcap must be finite")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, sink) if t is not None):
        raise ValueError("low-bit attention references are inference-only")
    if sink is not None and (sink.ndim != 2 or sink.shape[1] != query.shape[2]):
        raise ValueError("sink must have shape [sink_tokens, query_heads]")
    if permutation is not None and policy.mode != LowBitMode.VC_FP8:
        raise ValueError("an explicit value permutation requires vc_fp8 mode")
    batch, nq, hq, dim = query.shape
    nk, hk = key.shape[1:3]
    sink_count = 0 if sink is None else sink.shape[0]
    if batch * hq * nq * (nk + sink_count) > policy.max_score_elements:
        raise ValueError("low-bit attention reference score budget exceeded")
    q = query.float().transpose(1, 2)
    k, v = key.float().transpose(1, 2), value.float().transpose(1, 2)
    if policy.mode == LowBitMode.VC_FP8:
        if permutation is None:
            clusters = (nk + policy.value_block_size - 1) // policy.value_block_size
            if batch * hk * nk * clusters > policy.max_score_elements:
                raise ValueError("low-bit attention clustering workspace budget exceeded")
            permutation = _permutation(v, policy.value_block_size, policy.cluster_iterations)
        elif (permutation.shape != (batch, hk, nk) or permutation.device != query.device
              or permutation.dtype != torch.int64
              or not torch.equal(permutation.sort(dim=-1).values,
                                 torch.arange(nk, device=query.device).expand(batch, hk, nk))):
            raise ValueError("permutation must contain each logical key once per batch and KV head")
        k = k.gather(-2, permutation.unsqueeze(-1).expand_as(k))
        v = v.gather(-2, permutation.unsqueeze(-1).expand_as(v))
    factor = hq // hk
    k, v = k.repeat_interleave(factor, 1), v.repeat_interleave(factor, 1)
    perm_heads = None if permutation is None else permutation.repeat_interleave(factor, 1)
    if quantized and policy.mode == LowBitMode.VC_FP8:
        q = _quant_e4m3(q, q.abs().amax(-1, keepdim=True) / 448.0)
        k = _quant_e4m3(k, k.abs().amax(-1, keepdim=True) / 448.0)
    elif quantized and policy.mode in {LowBitMode.MX_FP4, LowBitMode.MX_FP4_SEQUENCE_V}:
        q = mxfp4_uos_quantize(_hadamard(q))
        k = mxfp4_uos_quantize(_hadamard(k))
        v = (mxfp4_uos_quantize_sequence(v) if policy.mode == LowBitMode.MX_FP4_SEQUENCE_V
             else mxfp4_uos_quantize(v))
    scores = _logits(q, k, original_dim=dim, attn_mask=attn_mask, permutation=perm_heads,
                     causal=causal, window=window, softcap=softcap)
    shifted, _ = _weights(scores, sink)
    unquantized = torch.exp(shifted)
    if quantized and policy.mode in {LowBitMode.MX_FP4, LowBitMode.MX_FP4_SEQUENCE_V}:
        weights, denominator = pnq_unnormalized(shifted)
    else:
        weights = expcast_fp8(shifted) if quantized else unquantized
        denominator = unquantized.sum(-1, keepdim=True)
    denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    weights_k = weights[..., :nk]
    if quantized and policy.mode == LowBitMode.VC_FP8:
        numerator = torch.zeros((*q.shape[:-1], v.shape[-1]), device=q.device, dtype=torch.float32)
        for start in range(0, nk, policy.value_block_size):
            stop = min(nk, start + policy.value_block_size)
            block = v[..., start:stop, :]
            mean = block.mean(dim=-2, keepdim=True)
            residual = block - mean
            residual = _quant_e4m3(residual, residual.abs().amax(dim=-2, keepdim=True) / 448.0)
            numerator = numerator + torch.matmul(weights_k[..., start:stop], residual)
            numerator = numerator + unquantized[..., start:stop].sum(-1, keepdim=True) * mean.squeeze(-2).unsqueeze(-2)
    else:
        numerator = torch.matmul(weights_k, v)
    return (numerator / denominator).transpose(1, 2).to(query.dtype)


def native_mxfp4_attention_status(device: torch.device) -> tuple[bool, str]:
    """Report support for the in-tree SM12x ``tl.dot_scaled`` MXFP4 GEMM route."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, "native MXFP4 attention requires a CUDA device"
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability[0] != 12:
        return False, "native MXFP4 attention currently requires SM12x Blackwell"
    if importlib.util.find_spec("triton") is None:
        return False, "native MXFP4 attention requires Triton"
    try:
        import triton.language as tl
    except Exception as exc:  # pragma: no cover - depends on the installed CUDA runtime
        return False, f"Triton import failed: {exc}"
    if not hasattr(tl, "dot_scaled"):
        return False, "installed Triton does not expose tl.dot_scaled"
    import triton
    match = re.match(r"(\d+)\.(\d+)", str(getattr(triton, "__version__", "")))
    if match is None:
        return False, "native MXFP4 attention cannot identify the Triton version"
    major, minor = (int(match.group(1)), int(match.group(2)))
    if (major, minor) < (3, 6):
        return False, (
            "native MXFP4 attention requires Triton 3.6 or newer; earlier SM120 "
            "dot_scaled lowering decomposes MXFP4 into BF16 MMA"
        )
    return True, "SM12x Triton native FP4 dot_scaled MXFP4 GEMMs with eager softmax/denominator"


def _load_native_mxfp4_matmul():
    from mirai.core.models.compressed_weights.quantization.native_mxfp4_triton import native_mxfp4_matmul
    return native_mxfp4_matmul


def _load_native_mxfp4_pnq_packer():
    from mirai.core.models.mxfp4_pnq_triton import pack_mxfp4_pnq
    return pack_mxfp4_pnq


def _load_native_mxfp4_sequence_attention():
    """Lazily load the fused sequence-axis MXFP4 Triton module."""
    from mirai.core.models import mxfp4_sequence_attention_triton
    return mxfp4_sequence_attention_triton


def _execute_native_mxfp4_matmul(a: MXFP4UOSPayload, b: MXFP4UOSPayload) -> torch.Tensor:
    if a.columns != b.columns or a.logical_columns != b.logical_columns:
        raise ValueError("native MXFP4 operands require the same logical contraction width")
    if a.codes.device.type != "cuda" or b.codes.device.type != "cuda":
        raise RuntimeError("native MXFP4 attention requires CUDA payloads")
    if a.codes.device != b.codes.device:
        raise RuntimeError("native MXFP4 operands must share a CUDA device")
    try:
        matmul = _load_native_mxfp4_matmul()
    except Exception as exc:
        raise RuntimeError(f"native MXFP4 matmul implementation unavailable: {exc}") from exc
    try:
        output = matmul(a.codes, b.codes, a.scales, b.scales,
                        rows=a.rows, features=b.rows, columns=a.columns)
    except Exception as exc:
        raise RuntimeError(f"native MXFP4 matmul execution failed: {exc}") from exc
    if (not isinstance(output, torch.Tensor) or output.shape != (a.rows, b.rows)
            or output.dtype != torch.float32 or output.device != a.codes.device):
        raise RuntimeError("native MXFP4 matmul returned an invalid output layout, dtype, or device")
    return output


def _mxfp4_pnq_pack_and_decoded(
    probabilities: torch.Tensor, *, allow_underflow: bool = False,
) -> tuple[MXFP4UOSPayload, torch.Tensor]:
    """Use the staged Triton PNQ packer with PyTorch-derived UOS scales."""
    if not isinstance(probabilities, torch.Tensor) or probabilities.ndim < 1:
        raise TypeError("MXFP4 PNQ packing requires a tensor with a quantization axis")
    logical_columns = int(probabilities.shape[-1])
    if logical_columns < 1:
        raise ValueError("MXFP4 PNQ packing requires a nonempty quantization axis")
    rows = math.prod(int(extent) for extent in probabilities.shape[:-1])
    if rows < 1:
        raise ValueError("MXFP4 PNQ packing requires at least one row")
    columns = logical_columns + ((-logical_columns) % 32)
    groups = columns // 32
    flat = probabilities.float().reshape(rows, logical_columns).contiguous()
    if bool((~torch.isfinite(flat) | (flat < 0)).any()):
        raise ValueError("MXFP4 PNQ probabilities must be finite and non-negative")
    padded = F.pad(flat, (0, columns - logical_columns))
    blocks = padded.reshape(rows, groups, 32)
    scale_codes, raw_scales = _mxfp4_uos_scales(blocks, allow_underflow=allow_underflow)
    scales = raw_scales.squeeze(-1).contiguous()
    try:
        packer = _load_native_mxfp4_pnq_packer()
    except Exception as exc:
        raise RuntimeError(f"native MXFP4 PNQ packer unavailable: {exc}") from exc
    try:
        packed_codes, decoded = packer(flat, scales)
    except Exception as exc:
        raise RuntimeError(f"native MXFP4 PNQ packer execution failed: {exc}") from exc
    if (not isinstance(packed_codes, torch.Tensor)
            or tuple(packed_codes.shape) != (rows * groups, 16)
            or packed_codes.dtype != torch.uint8 or packed_codes.device != flat.device
            or not packed_codes.is_contiguous()):
        raise RuntimeError("native MXFP4 PNQ packer returned invalid packed codes")
    if (not isinstance(decoded, torch.Tensor)
            or tuple(decoded.shape) != (rows, columns)
            or decoded.dtype != torch.float32 or decoded.device != flat.device
            or not decoded.is_contiguous()):
        raise RuntimeError("native MXFP4 PNQ packer returned invalid decoded values")
    payload = MXFP4UOSPayload(
        codes=packed_codes,
        scales=scale_codes.reshape(-1).contiguous(),
        rows=rows,
        columns=columns,
        logical_columns=logical_columns,
    )
    return payload, decoded.reshape(*probabilities.shape[:-1], columns)


def _pnq_payload_and_denominator(
    shifted: torch.Tensor, *, native_pv: bool, staged_pnq: bool = False,
) -> tuple[MXFP4UOSPayload | None, torch.Tensor, torch.Tensor]:
    probabilities = torch.exp(shifted.float())
    if native_pv:
        if staged_pnq:
            payload, decoded = _mxfp4_pnq_pack_and_decoded(
                probabilities, allow_underflow=True,
            )
        else:
            payload, decoded_blocks = _mxfp4_uos_pack_and_decoded(
                probabilities, allow_underflow=True,
            )
            decoded = decoded_blocks.reshape(*probabilities.shape[:-1], payload.columns)
        weights = decoded[..., :shifted.shape[-1]]
    else:
        payload = None
        weights = mxfp4_uos_quantize(probabilities, allow_underflow=True)
    return payload, weights, weights.sum(dim=-1, keepdim=True)


def _native_attention_mask(
    attn_mask: torch.Tensor | None, *, device: torch.device,
    batch: int, heads: int, queries: int, keys: int, query_tile: int,
    reduce_source: bool = False,
) -> torch.Tensor | None:
    if attn_mask is None:
        return None
    if attn_mask.device != device:
        raise ValueError("attention mask must be on the Q/K/V device")
    mask = torch.broadcast_to(attn_mask, (batch, heads, queries, keys))
    if reduce_source and not attn_mask.is_complex():
        if attn_mask.is_floating_point():
            maximum = float(attn_mask.amax().float().item())
            if math.isnan(maximum) or maximum == math.inf:
                raise ValueError("attention mask cannot contain NaN or positive infinity")
        return mask
    if mask.dtype != torch.bool:
        invalid = torch.zeros((), dtype=torch.bool, device=device)
        for batch_index in range(batch):
            for head_index in range(heads):
                for start in range(0, queries, query_tile):
                    values = mask[batch_index, head_index, start:start + query_tile].float()
                    invalid.logical_or_((torch.isnan(values) | torch.isposinf(values)).any())
        if bool(invalid):
            raise ValueError("attention mask cannot contain NaN or positive infinity")
    return mask


def _mxfp4_native_attention_impl(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None,
    sink: torch.Tensor | None, softcap: float, causal: bool,
    window: tuple[int, int] | None, native_pv: bool, staged_pnq: bool = False,
    fused_triton: bool = False,
) -> torch.Tensor:
    expected = LowBitMode.MX_FP4_SEQUENCE_V if native_pv else LowBitMode.MX_FP4
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("native MXFP4 attention does not support CUDA graph capture")
    _validate_inputs(query, key, value)
    if staged_pnq and not native_pv:
        raise ValueError("staged MXFP4 PNQ requires sequence-axis V mode")
    if fused_triton and (not native_pv or staged_pnq):
        raise ValueError("fused Triton attention requires sequence-axis V without staged PNQ")
    if policy.mode != expected:
        raise ValueError(f"native MXFP4 attention policy requires {expected.value}")
    if value.shape[-1] == 0:
        raise ValueError("native MXFP4 attention requires at least one value channel")
    if not math.isfinite(softcap):
        raise ValueError("attention softcap must be finite")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, sink) if t is not None):
        raise ValueError("native MXFP4 attention is inference-only")
    if sink is not None and (sink.ndim != 2 or sink.shape[1] != query.shape[2]):
        raise ValueError("sink must have shape [sink_tokens, query_heads]")
    if sink is not None and sink.numel():
        if sink.device != query.device:
            raise ValueError("sink must have shape [sink_tokens, query_heads] on the input device")
        if bool((torch.isnan(sink) | torch.isposinf(sink)).any()):
            raise ValueError("sink logits cannot contain NaN or positive infinity")
    if window is not None:
        left, right = window
        if left < 0 or right < 0:
            raise ValueError("attention window extents must be non-negative")
    batch, nq, hq, dim = query.shape
    nk, hk = key.shape[1:3]
    sink_count = 0 if sink is None else sink.shape[0]
    # V uses whole 32-column UOS groups even when the Triton launch rounds to
    # the next power-of-two key tile.
    padded_score_width = ((nk + sink_count + 31) // 32) * 32
    fused_module = None
    if fused_triton:
        available, reason = native_mxfp4_attention_status(query.device)
        if not available:
            raise RuntimeError(f"native MXFP4 attention unavailable: {reason}")
        try:
            fused_module = _load_native_mxfp4_sequence_attention()
        except Exception as exc:
            raise RuntimeError(f"native MXFP4 fused sequence attention unavailable: {exc}") from exc
        qk_columns = 1 << (dim - 1).bit_length()
        value_width = int(value.shape[-1])
        if (dim < fused_module.MIN_SCORE_DIM or dim > fused_module.MAX_SCORE_DIM
                or qk_columns < fused_module.MIN_SCORE_DIM
                or qk_columns > fused_module.MAX_SCORE_DIM):
            raise ValueError(
                "fused MXFP4 sequence attention score dimensions must be in [64, 256]"
            )
        if (value_width < fused_module.MIN_VALUE_CHANNELS
                or value_width > fused_module.MAX_VALUE_CHANNELS):
            raise ValueError(
                "fused MXFP4 sequence attention value channels must be in [16, 128]"
            )
        total_columns = nk + sink_count
        if total_columns > fused_module.MAX_TOTAL_KEYS:
            raise ValueError(
                f"fused MXFP4 sequence attention key and sink columns exceed {fused_module.MAX_TOTAL_KEYS}"
            )
        physical_cta_score_elements = fused_module.mxfp4_sequence_attention_score_elements_per_cta(
            total_columns,
        )
        if policy.max_score_elements < physical_cta_score_elements:
            raise ValueError(
                "fused MXFP4 sequence attention score budget cannot fit one physical CTA"
            )
        query_tile = fused_module.QUERY_TILE_ROWS
    else:
        # PNQ reduction includes all key and sink columns; budget rows at padded width.
        query_tile = min(nq, policy.max_score_elements // padded_score_width)
        if query_tile < 1:
            raise ValueError("native MXFP4 attention score budget cannot fit one padded row")
    logical_mask = _native_attention_mask(
        attn_mask, device=query.device, batch=batch, heads=hq, queries=nq,
        keys=nk, query_tile=query_tile, reduce_source=fused_triton,
    )
    if not fused_triton:
        available, reason = native_mxfp4_attention_status(query.device)
        if not available:
            raise RuntimeError(f"native MXFP4 attention unavailable: {reason}")

    q = query.float().transpose(1, 2)
    k, v = key.float().transpose(1, 2), value.float().transpose(1, 2)
    factor = hq // hk
    q_payload = mxfp4_uos_pack(_hadamard(q))
    k_payload = mxfp4_uos_pack(_hadamard(k))
    if q_payload.columns != k_payload.columns:
        raise RuntimeError("native MXFP4 Q/K payload widths diverged")
    value_width = int(v.shape[-1])
    if native_pv:
        v_transposed = v.transpose(-1, -2)
        if sink_count:
            v_transposed = F.pad(v_transposed, (0, sink_count))
        v_payload = mxfp4_uos_pack(v_transposed)
        if v_payload.columns != padded_score_width or v_payload.logical_columns != nk + sink_count:
            raise RuntimeError("native MXFP4 PNQ and sequence-axis V payload widths diverged")
    else:
        v_decoded = mxfp4_uos_quantize(v)

    output = torch.empty((*query.shape[:-1], value_width), device=query.device, dtype=query.dtype)
    if fused_triton:
        if fused_module is None:
            raise RuntimeError("fused MXFP4 sequence attention loader was not initialized")
        raw_operand = fused_module.MXFP4SequenceRawOperand
        request_type = fused_module.MXFP4SequenceAttentionRequest
        launch = fused_module.launch_mxfp4_sequence_attention

        def raw_rows(payload: MXFP4UOSPayload, start: int, stop: int):
            rows = _payload_row_slice(payload, start, stop)
            return raw_operand(
                codes=rows.codes, scales=rows.scales, rows=rows.rows, columns=rows.columns,
            )

        for batch_index in range(batch):
            for head_index in range(hq):
                kv_head = head_index // factor
                q_start = (batch_index * hq + head_index) * nq
                k_start = (batch_index * hk + kv_head) * nk
                v_start = (batch_index * hk + kv_head) * value_width
                head_mask = (None if logical_mask is None else
                             logical_mask[batch_index, head_index])
                if (head_mask is not None and head_mask.dtype != torch.bool
                        and not head_mask.is_floating_point()
                        and head_mask.dtype not in fused_module.SUPPORTED_INTEGER_MASK_DTYPES):
                    head_mask = head_mask.float()
                head_sink = (None if sink is None or sink_count == 0
                             else sink[:, head_index])
                request = request_type(
                    query=raw_rows(q_payload, q_start, q_start + nq),
                    key=raw_rows(k_payload, k_start, k_start + nk),
                    value=raw_rows(v_payload, v_start, v_start + value_width),
                    logical_dim=dim,
                    key_length=nk,
                    attn_mask=head_mask,
                    sink_logits=head_sink,
                    softcap=softcap,
                    causal=causal,
                    window=window,
                    output_dtype=query.dtype,
                )
                result = launch(request)
                if (not isinstance(result, torch.Tensor)
                        or result.shape != (nq, value_width)
                        or result.device != query.device
                        or result.dtype != query.dtype):
                    raise RuntimeError(
                        "fused MXFP4 sequence attention returned an invalid output"
                    )
                output[batch_index, :, head_index] = result
        return output

    for batch_index in range(batch):
        for head_index in range(hq):
            kv_head = head_index // factor
            head_sink = None if sink is None else sink[:, head_index:head_index + 1]
            k_start = (batch_index * hk + kv_head) * nk
            k_rows = _payload_row_slice(k_payload, k_start, k_start + nk)
            if native_pv:
                v_start = (batch_index * hk + kv_head) * value_width
                v_rows = _payload_row_slice(v_payload, v_start, v_start + value_width)
            for start in range(0, nq, query_tile):
                stop = min(nq, start + query_tile)
                q_start = (batch_index * hq + head_index) * nq + start
                scores = _execute_native_mxfp4_matmul(
                    _payload_row_slice(q_payload, q_start, q_start + stop - start), k_rows,
                ).reshape(1, 1, stop - start, nk) / math.sqrt(dim)
                mask = (None if logical_mask is None else
                        logical_mask[batch_index:batch_index + 1, head_index:head_index + 1, start:stop])
                scores = _logits(
                    q[batch_index:batch_index + 1, head_index:head_index + 1, start:stop],
                    k[batch_index:batch_index + 1, kv_head:kv_head + 1],
                    original_dim=dim, attn_mask=mask, permutation=None, causal=causal,
                    window=window, softcap=softcap, precomputed_scores=scores,
                    query_offset=start, mask_validated=True,
                )
                shifted, _ = _weights(scores, head_sink, sink_validated=True)
                p_payload, weights, denominator = _pnq_payload_and_denominator(
                    shifted, native_pv=native_pv, staged_pnq=staged_pnq,
                )
                denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
                if native_pv:
                    if p_payload is None:
                        raise RuntimeError("native MXFP4 PV requires a packed PNQ payload")
                    if (p_payload.columns != v_rows.columns
                            or p_payload.logical_columns != v_rows.logical_columns):
                        raise RuntimeError("native MXFP4 PNQ and sequence-axis V payload widths diverged")
                    numerator = _execute_native_mxfp4_matmul(p_payload, v_rows).reshape(
                        1, 1, stop - start, value_width,
                    )
                else:
                    numerator = torch.matmul(
                        weights[..., :nk], v_decoded[batch_index:batch_index + 1, kv_head:kv_head + 1],
                    )
                output[batch_index, start:stop, head_index] = (numerator / denominator).reshape(
                    stop - start, value_width,
                ).to(query.dtype)
    return output


def mxfp4_native_qk_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Run packed-hardware MXFP4 QK with the reference channel-axis-V PV path.

    This is deliberately named as a QK-native hybrid: PNQ quantization,
    masks/sinks, denominator handling, and the channel-axis-V PV product retain
    the ``mx_fp4`` reference semantics and eager execution.
    """
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _mxfp4_native_attention_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, native_pv=False,
        )


def mxfp4_sequence_v_native_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Run packed-hardware MXFP4 QK and PV for sequence-axis-V semantics.

    V is quantized in blocks along the key-token axis so its scale axis matches
    the PV contraction axis. That matches the pinned MXAttention provider axis,
    not the channel-axis ``mx_fp4`` reference. Softmax, PNQ quantization, and
    denominator normalization remain eager rather than fused into a monolithic
    attention kernel.
    """
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _mxfp4_native_attention_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, native_pv=True,
        )


def mxfp4_sequence_v_triton_pnq_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Use staged Triton PNQ packing with sequence-axis-V native semantics.

    PyTorch retains exact exponential and E8M0 scale selection. Triton packs
    PNQ codes and produces decoded weights; normalization remains a PyTorch
    reduction over the logical, unpadded probabilities.
    """
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _mxfp4_native_attention_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, native_pv=True,
            staged_pnq=True,
        )


def mxfp4_sequence_v_triton_fused_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Run fused Triton PNQ attention with sequence-axis-V native semantics."""
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _mxfp4_native_attention_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, native_pv=True,
            fused_triton=True,
        )


def lowbit_attention_reference(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    causal: bool = False, window: tuple[int, int] | None = None,
    permutation: torch.Tensor | None = None, quantized: bool = True,
) -> torch.Tensor:
    """Evaluate the bounded reference with FP32 accumulation under autocast."""
    with torch.autocast(device_type=query.device.type, enabled=False):
        if policy.mode in {LowBitMode.NVFP4_VSQA, LowBitMode.QK4V8_MPFA}:
            from mirai.core.models.nvfp4_sparse_attention import nvfp4_attention_reference
            if permutation is not None:
                raise ValueError("permutation is unsupported for this low-bit mode")
            return nvfp4_attention_reference(
                query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
                softcap=softcap, causal=causal, window=window, quantized=quantized,
            )
        return _lowbit_attention_reference_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window,
            permutation=permutation, quantized=quantized,
        )


def lowbit_varlen_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int, max_seqlen_k: int, policy: LowBitAttentionPolicy,
    sink: torch.Tensor | None = None, softcap: float = 0.0,
    kernel: bool | str = False,
) -> torch.Tensor:
    if any(t.ndim != 3 for t in (query, key, value)):
        raise ValueError("packed low-bit attention requires THD tensors")
    if kernel == "native_mpfa":
        from mirai.core.models.nvfp4_sparse_attention import native_mpfa_status

        available, reason = native_mpfa_status(query.device)
        if not available:
            raise RuntimeError(f"native MpFA unavailable: {reason}")
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("packed low-bit attention does not support CUDA graph capture")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("packed offsets must be one-dimensional")
    if cu_seqlens_q.dtype not in (torch.int32, torch.int64) or cu_seqlens_k.dtype not in (torch.int32, torch.int64):
        raise ValueError("packed offsets must be int32 or int64")
    q_offsets = tuple(int(x) for x in cu_seqlens_q.tolist())
    k_offsets = tuple(int(x) for x in cu_seqlens_k.tolist())
    if (len(q_offsets) < 2 or len(q_offsets) != len(k_offsets) or q_offsets[0] != 0
            or k_offsets[0] != 0 or q_offsets[-1] != query.shape[0]
            or k_offsets[-1] != key.shape[0]):
        raise ValueError("packed offsets do not match Q/K token counts")
    output = []
    for qa, qb, ka, kb in zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:]):
        if qb < qa or kb <= ka or qb - qa > max_seqlen_q or kb - ka > max_seqlen_k:
            raise ValueError("invalid packed attention sequence lengths")
        if qb == qa:
            continue
        if kernel == "native_qk":
            function = mxfp4_native_qk_attention
        elif kernel == "native_sequence_v":
            function = mxfp4_sequence_v_native_attention
        elif kernel == "native_sequence_v_triton_pnq":
            function = mxfp4_sequence_v_triton_pnq_attention
        elif kernel == "native_sequence_v_triton_fused":
            function = mxfp4_sequence_v_triton_fused_attention
        elif kernel == "native_mpfa":
            from mirai.core.models.nvfp4_sparse_attention import native_mpfa_attention
            function = native_mpfa_attention
        elif kernel is True:
            function = execute_lowbit_kernel
        elif kernel is False:
            function = lowbit_attention_reference
        else:
            raise ValueError(f"unknown packed low-bit attention implementation {kernel!r}")
        output.append(function(query[qa:qb].unsqueeze(0), key[ka:kb].unsqueeze(0),
                               value[ka:kb].unsqueeze(0), policy=policy, sink=sink,
                               softcap=softcap).squeeze(0))
    return torch.cat(output, dim=0) if output else query.new_empty((0, query.shape[1], value.shape[-1]))
