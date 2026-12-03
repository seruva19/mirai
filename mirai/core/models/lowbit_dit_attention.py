"""Bounded reference and explicit kernel contract for low-bit DiT attention.

V-Smooth and ExpCast follow https://arxiv.org/abs/2609.15810; UOS and PNQ
follow https://arxiv.org/abs/2607.24377. The eager implementation materializes
attention scores and is a numerical reference, not a fused low-bit kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from mirai.core.models.nvfp4_sparse_attention import VSQARequest


class LowBitMode(str, Enum):
    VC_FP8 = "vc_fp8"
    MX_FP4 = "mx_fp4"
    NVFP4_VSQA = "nvfp4_vsqa"
    QK4V8_MPFA = "qk4v8_mpfa"


class VSQAKernelNumerics(str, Enum):
    """The VSQA reference a kernel implements, including its block partition."""

    ZEN_NVFP4_EFQ = "zen_nvfp4_efq"


@dataclass(frozen=True)
class LowBitAttentionPolicy:
    """Numerical policy and reference workspace limits.

    For sparse VSQA, ``max_score_elements`` bounds score-dependent workspace in
    FP32-element equivalents; linear Q/K/V and quantization buffers are separate.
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


def mxfp4_uos_quantize(value: torch.Tensor, *, block_size: int = 32) -> torch.Tensor:
    """Dequantized E2M1 values with E8M0 UOS scales on the last axis."""
    if block_size != 32:
        raise ValueError("MXFP4 requires 32-element blocks")
    length = value.shape[-1]
    if length == 0:
        return value.float()
    padded = F.pad(value.float(), (0, (-length) % block_size))
    blocks = padded.reshape(*padded.shape[:-1], -1, block_size)
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    safe_maximum = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
    exponent = torch.ceil(torch.log2(safe_maximum / 7.25))
    if bool(((maximum > 0) & ((exponent < -127) | (exponent > 127))).any()):
        raise ValueError("MXFP4 UOS scale is outside the E8M0 range")
    scale = torch.where(maximum > 0, torch.exp2(exponent), torch.ones_like(maximum))
    levels = blocks.new_tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    magnitude = (blocks.abs() / scale).clamp(max=6.0)
    boundaries = (levels[:-1] + levels[1:]) / 2
    index = torch.bucketize(magnitude.contiguous(), boundaries, right=False)
    lower = index.clamp(max=6)
    tie = (index < 7) & (magnitude == boundaries[lower]) & ((lower % 2) == 1)
    index = index + tie.to(index.dtype)
    decoded = torch.copysign(levels[index] * scale, blocks)
    return decoded.reshape(*padded.shape)[..., :length]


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
    weights = mxfp4_uos_quantize(torch.exp(shifted_scores.float()))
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
) -> torch.Tensor:
    batch, heads, nq, _ = q.shape
    nk = k.shape[-2]
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(original_dim)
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
            if bool((torch.isnan(logical_mask) | torch.isposinf(logical_mask)).any()):
                raise ValueError("attention mask cannot contain NaN or positive infinity")
    if causal or window is not None:
        qi = torch.arange(nq, device=q.device).view(1, 1, nq, 1)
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


def _weights(scores: torch.Tensor, sink: torch.Tensor | None) -> tuple[torch.Tensor, int]:
    heads = scores.shape[1]
    if sink is not None and sink.numel():
        if sink.ndim != 2 or sink.shape[1] != heads or sink.device != scores.device:
            raise ValueError("sink must have shape [sink_tokens, query_heads] on the input device")
        if bool((torch.isnan(sink) | torch.isposinf(sink)).any()):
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
    elif quantized and policy.mode == LowBitMode.MX_FP4:
        q = mxfp4_uos_quantize(_hadamard(q))
        k = mxfp4_uos_quantize(_hadamard(k))
        v = mxfp4_uos_quantize(v)
    scores = _logits(q, k, original_dim=dim, attn_mask=attn_mask, permutation=perm_heads,
                     causal=causal, window=window, softcap=softcap)
    shifted, _ = _weights(scores, sink)
    unquantized = torch.exp(shifted)
    if quantized and policy.mode == LowBitMode.MX_FP4:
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
    kernel: bool = False,
) -> torch.Tensor:
    if any(t.ndim != 3 for t in (query, key, value)):
        raise ValueError("packed low-bit attention requires THD tensors")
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
        function = execute_lowbit_kernel if kernel else lowbit_attention_reference
        output.append(function(query[qa:qb].unsqueeze(0), key[ka:kb].unsqueeze(0),
                               value[ka:kb].unsqueeze(0), policy=policy, sink=sink,
                               softcap=softcap).squeeze(0))
    return torch.cat(output, dim=0) if output else query.new_empty((0, query.shape[1], value.shape[-1]))
