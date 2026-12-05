"""Narrow FlashInfer DiT contracts and their PyTorch reference mathematics.

The layouts follow FlashInfer 0.7.6: https://docs.flashinfer.ai/api/diffusion_ops.html.
No model weights are converted unless their owner explicitly declares the H3 recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math

import torch
import torch.nn.functional as F


def _api(device: torch.device, *, sm120: bool = False):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FlashInfer DiT requires CUDA.")
    capability = tuple(torch.cuda.get_device_capability(device))
    if (sm120 and capability != (12, 0)) or (not sm120 and capability < (8, 0)):
        raise RuntimeError("FlashInfer DiT requires SM120 for H3 or SM80+ for BF16 norm.")
    try:
        package = importlib.import_module("flashinfer")
        version = str(getattr(package, "__version__", "")).split("+", 1)[0]
        if version != "0.7.6" and not version.startswith("0.7.6.post"):
            raise RuntimeError("FlashInfer 0.7.6 is required.")
        return importlib.import_module("flashinfer.diffusion_ops")
    except ImportError as exc:
        raise RuntimeError("FlashInfer 0.7.6 diffusion_ops is required.") from exc


def _inference_only(*tensors: torch.Tensor | None) -> None:
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError("FlashInfer diffusion operations are inference-only.")


@dataclass(frozen=True)
class ResidualAdaLN:
    x: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    gate_bias: torch.Tensor | None = None
    scale_bias: torch.Tensor | None = None
    shift_bias: torch.Tensor | None = None
    eps: float = 1e-6


def residual_adaln_reference(p: ResidualAdaLN) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated residual followed by affine-free LayerNorm and modulation."""
    def bias(value: torch.Tensor | None) -> torch.Tensor | float:
        return value.float() if value is not None else 0.0

    residual = p.residual.float() + p.x.float() * (p.gate.float() + bias(p.gate_bias))
    norm = F.layer_norm(residual, (residual.shape[-1],), eps=p.eps)
    norm = norm * (1 + p.scale.float() + bias(p.scale_bias)) + p.shift.float() + bias(p.shift_bias)
    return residual.to(p.x.dtype), norm.to(p.x.dtype)


def residual_adaln_flashinfer(p: ResidualAdaLN) -> tuple[torch.Tensor, torch.Tensor]:
    _inference_only(p.x, p.residual, p.gate, p.scale, p.shift, p.gate_bias, p.scale_bias, p.shift_bias)
    if p.x.ndim != 3 or p.x.shape[-1] != 3072 or p.residual.shape != p.x.shape:
        raise ValueError("FlashInfer residual AdaLN requires WAN [batch, rows, 3072] layout.")
    if p.x.dtype != torch.bfloat16 or p.residual.dtype != torch.bfloat16:
        raise ValueError("FlashInfer residual AdaLN requires BF16 input and residual.")
    if not p.x.is_contiguous() or not p.residual.is_contiguous():
        raise ValueError("FlashInfer residual AdaLN requires contiguous input and residual.")
    for tensor in (p.gate, p.scale, p.shift):
        if (tensor.shape != p.x.shape or tensor.dtype != torch.bfloat16
                or tensor.device != p.x.device or tensor.stride() != (p.x.shape[1] * 6 * 3072, 6 * 3072, 1)):
            raise ValueError("FlashInfer residual AdaLN requires six-way strided BF16 modulation.")
    for tensor in (p.gate_bias, p.scale_bias, p.shift_bias):
        if tensor is not None and (tensor.shape not in {(3072,), (1, 3072)}
                                   or tensor.dtype != torch.float32 or tensor.device != p.x.device):
            raise ValueError("FlashInfer residual AdaLN biases must be FP32 [3072] on the input device.")
    if not math.isfinite(p.eps) or p.eps <= 0:
        raise ValueError("epsilon must be positive and finite.")
    zero_bias = None
    if p.gate_bias is None or p.scale_bias is None or p.shift_bias is None:
        # FlashInfer 0.7.6.post1 dereferences empty bias buffers on SM120 when None is passed.
        zero_bias = torch.zeros((3072,), device=p.x.device, dtype=torch.float32)
    return _api(p.x.device).fused_dit_gate_residual_layernorm_scale_shift(
        p.x, p.residual, p.gate, p.scale, p.shift,
        gate_bias=p.gate_bias if p.gate_bias is not None else zero_bias,
        scale_bias=p.scale_bias if p.scale_bias is not None else zero_bias,
        shift_bias=p.shift_bias if p.shift_bias is not None else zero_bias,
        epsilon=p.eps,
    )


@dataclass(frozen=True)
class QKRopeLayout:
    patches: tuple[int, int, int]
    channels: tuple[int, int, int]
    heads_q: int
    heads_k: int
    heads_v: int
    head_dim: int
    eps: float = 1e-6
    base: float = 10000.0

    def validate(self, qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor) -> None:
        if (len(self.patches) != 3 or len(self.channels) != 3
                or any(n <= 0 for n in self.patches)
                or any(n < 0 or n % 2 for n in self.channels)
                or sum(self.channels) != self.head_dim
                or self.head_dim not in (64, 128, 256)
                or min(self.heads_q, self.heads_k, self.heads_v) <= 0):
            raise ValueError("Unsupported 3D RoPE geometry.")
        if not (math.isfinite(self.eps) and self.eps > 0 and math.isfinite(self.base) and self.base > 0):
            raise ValueError("RoPE base and epsilon must be positive and finite.")
        if qkv.ndim not in (2, 3) or qkv.shape[-1] != (self.heads_q + self.heads_k + self.heads_v) * self.head_dim:
            raise ValueError("QKV projection does not match the declared head layout.")
        if math.prod(qkv.shape[:-1]) % math.prod(self.patches):
            raise ValueError("Token count must be a multiple of the patch grid.")
        if qkv.ndim == 3 and qkv.shape[1] != math.prod(self.patches):
            raise ValueError("Each batch element must contain exactly one patch grid.")
        if q_weight.shape != (self.heads_q * self.head_dim,) or k_weight.shape != (self.heads_k * self.head_dim,):
            raise ValueError("Q/K RMSNorm weights must span all corresponding heads.")


def qk_rope_reference(qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
                      layout: QKRopeLayout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Across-head RMSNorm and interleaved, unscaled 3D RoPE."""
    layout.validate(qkv, q_weight, k_weight)
    h = layout.head_dim
    q, k, v = qkv.split((layout.heads_q * h, layout.heads_k * h, layout.heads_v * h), dim=-1)
    def norm(x: torch.Tensor, weight: torch.Tensor, heads: int) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + layout.eps)
        return (y * weight.float()).to(x.dtype).reshape(-1, heads, h).float()
    q, k = norm(q, q_weight, layout.heads_q), norm(k, k_weight, layout.heads_k)
    grid = math.prod(layout.patches)
    position = torch.arange(q.shape[0], device=q.device) % grid
    t, y, x = layout.patches
    coordinates = (position // (y * x), (position // x) % y, position % x)
    angles = []
    for coordinate, channels in zip(coordinates, layout.channels):
        if channels:
            freq = layout.base ** (-torch.arange(0, channels, 2, device=q.device, dtype=torch.float32) / channels)
            angles.append(coordinate.float().unsqueeze(-1) * freq)
    angle = torch.cat(angles, -1).unsqueeze(1)
    def rotate(value: torch.Tensor) -> torch.Tensor:
        even, odd = value[..., 0::2], value[..., 1::2]
        return torch.stack((even * angle.cos() - odd * angle.sin(),
                            even * angle.sin() + odd * angle.cos()), -1).flatten(-2).to(qkv.dtype)
    leading = qkv.shape[:-1]
    return (rotate(q).reshape(*leading, layout.heads_q, h),
            rotate(k).reshape(*leading, layout.heads_k, h),
            v.reshape(*leading, layout.heads_v, h).clone())


def qk_rope_flashinfer(qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
                       layout: QKRopeLayout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layout.validate(qkv, q_weight, k_weight)
    _inference_only(qkv, q_weight, k_weight)
    if any(t.dtype != torch.bfloat16 or t.device != qkv.device or not t.is_contiguous()
           for t in (qkv, q_weight, k_weight)):
        raise ValueError("FlashInfer QK RoPE requires contiguous BF16 tensors on one device.")
    return _api(qkv.device).fused_qk_rmsnorm_rope(
        qkv, q_weight, k_weight, ppf=layout.patches[0], pph=layout.patches[1], ppw=layout.patches[2],
        num_frame_channels=layout.channels[0], num_height_channels=layout.channels[1],
        num_width_channels=layout.channels[2], num_heads_q=layout.heads_q, num_heads_k=layout.heads_k,
        num_heads_v=layout.heads_v, head_dim=layout.head_dim, eps=layout.eps, base=layout.base,
        interleave=True, factor=1.0, attention_factor=1.0,
    )


def headwise_qk_rope_flashinfer(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_weight: torch.Tensor, k_weight: torch.Tensor, layout: QKRopeLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one grid per head when norm weights are shared across heads.

    FlashInfer normalizes over every head in a row. Folding the head axis into
    the batch gives each row a single head and resets the grid for each head.
    FP32 norm weights are rounded to BF16 at this inference-only boundary.
    """
    _inference_only(q, k, v, q_weight, k_weight)
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape
            or q.shape[-1] != layout.head_dim
            or q.shape[1] != math.prod(layout.patches)
            or (layout.heads_q, layout.heads_k, layout.heads_v) != (1, 1, 1)
            or q_weight.shape != (layout.head_dim,) or k_weight.shape != (layout.head_dim,)):
        raise ValueError("Headwise QK RoPE requires equal BSHD tensors and a one-head grid.")
    if (q.dtype != torch.bfloat16 or any(t.dtype != q.dtype or t.device != q.device for t in (k, v))
            or any(t.device != q.device or t.dtype not in (torch.float32, torch.bfloat16)
                   for t in (q_weight, k_weight))):
        raise ValueError("Headwise QK RoPE requires BF16 activations and FP32 or BF16 weights.")
    batch, seq, heads, dim = q.shape
    packed = torch.cat(tuple(t.transpose(1, 2).reshape(batch * heads, seq, dim)
                             for t in (q, k, v)), dim=-1).contiguous()
    qw = q_weight.to(dtype=torch.bfloat16).contiguous()
    kw = k_weight.to(dtype=torch.bfloat16).contiguous()
    q_out, k_out, v_out = qk_rope_flashinfer(packed, qw, kw, layout)

    def restore(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(batch, heads, seq, dim).transpose(1, 2)

    return restore(q_out), restore(k_out), restore(v_out)


def packed_attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               offsets: tuple[int, ...], *, scale: float | None = None) -> torch.Tensor:
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Packed self-attention needs equal THD Q/K/V shapes.")
    if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != q.shape[0] or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Invalid cumulative sequence lengths.")
    parts = []
    for start, end in zip(offsets, offsets[1:]):
        if start != end:
            parts.append(F.scaled_dot_product_attention(
                q[start:end].transpose(0, 1), k[start:end].transpose(0, 1),
                v[start:end].transpose(0, 1), dropout_p=0.0, scale=scale,
            ).transpose(0, 1))
    return torch.cat(parts, 0) if parts else q.clone()


def packed_attention_flashinfer(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                offsets_q: torch.Tensor, offsets_k: torch.Tensor, *,
                                max_seqlen_q: int, max_seqlen_k: int,
                                scale: float | None = None) -> torch.Tensor:
    _inference_only(q, k, v)
    if q.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer packed layout validation must run outside CUDA graph capture.")
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128
            or any(t.dtype != torch.bfloat16 or t.device != q.device or not t.is_contiguous() for t in (q, k, v))):
        raise ValueError("FlashInfer NVFP4 attention requires equal contiguous BF16 THD tensors with head_dim=128.")
    if any(t.ndim != 1 or t.device != q.device or t.dtype not in {torch.int32, torch.int64}
           for t in (offsets_q, offsets_k)):
        raise ValueError("Packed lengths must be 1D integer tensors on the attention device.")
    offsets_host = tuple(int(n) for n in offsets_q.tolist())
    k_host = offsets_host if offsets_q is offsets_k else tuple(int(n) for n in offsets_k.tolist())
    if (offsets_host != k_host or len(offsets_host) < 2 or offsets_host[0] != 0
            or offsets_host[-1] != q.shape[0] or max(offsets_host) > 2147483647
            or any(a > b or b - a > min(max_seqlen_q, max_seqlen_k)
                   for a, b in zip(offsets_host, offsets_host[1:]))):
        raise ValueError("FlashInfer NVFP4 requires matching valid self-attention segment boundaries.")
    if scale is not None and (not math.isfinite(scale) or scale <= 0):
        raise ValueError("Softmax scale must be positive and finite.")
    return _api(q.device, sm120=True).minimax_h3_sm120_varlen_attention_nvfp4(
        q, k, v, offsets_q.to(dtype=torch.int32).contiguous(),
        cu_seqlens_host=offsets_host, softmax_scale=scale,
    )


@dataclass(frozen=True)
class H3MLPInputs:
    x: torch.Tensor
    norm_weight: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    index: torch.Tensor
    gate: torch.Tensor
    residual: torch.Tensor
    eps: float = 1e-5


def h3_mlp_reference(p: H3MLPInputs, fc1: torch.Tensor, fc2: torch.Tensor) -> torch.Tensor:
    """Unquantized H3 RMSNorm, indexed AdaLN, SwiGLU, and gated residual."""
    width = p.x.shape[-1]
    if p.x.ndim != 2 or fc1.ndim != 2 or fc2.ndim != 2 or fc1.shape[1] != width or fc1.shape[0] != 2 * fc2.shape[1] or fc2.shape[0] != width:
        raise ValueError("Invalid H3 MLP projection geometry.")
    if p.index.shape != (p.x.shape[0],) or p.index.dtype != torch.int64:
        raise ValueError("H3 AdaLN requires one int64 index per token.")
    if (p.scale.ndim != 2 or p.scale.shape[0] < 1 or p.scale.shape[1] != width
            or p.shift.shape != p.scale.shape or p.gate.shape != p.scale.shape
            or p.norm_weight.shape != (width,) or p.residual.shape != p.x.shape
            or not math.isfinite(p.eps) or p.eps <= 0):
        raise ValueError("Invalid H3 normalization, modulation, or residual layout.")
    valid = (p.index >= 0) & (p.index < p.scale.shape[0])
    safe = p.index.clamp(0, p.scale.shape[0] - 1)
    n = (p.x.float() * torch.rsqrt(p.x.float().square().mean(-1, keepdim=True) + p.eps) * p.norm_weight.float()).to(p.x.dtype)
    a = (p.shift[safe] + n * (1 + p.scale[safe]).to(p.x.dtype)).to(p.x.dtype)
    a = torch.where(valid[:, None], a, torch.zeros_like(a))
    gate, up = F.linear(a, fc1).chunk(2, -1)
    y = (F.silu(gate).to(p.x.dtype) * up).to(p.x.dtype)
    out = F.linear(y, fc2).to(p.x.dtype)
    g = torch.where(valid[:, None], p.gate[safe], torch.zeros_like(p.gate[safe]))
    return (p.residual + (g * out).to(p.x.dtype)).to(p.x.dtype)


@dataclass(frozen=True)
class H3NVFP4Pack:
    fc1_q: torch.Tensor
    fc1_sf: torch.Tensor
    fc2_q: torch.Tensor
    fc2_sf: torch.Tensor
    fc1_global_scale: float
    fc2_global_scale: float


@dataclass(frozen=True)
class H3MLPWorkspace:
    """Optional caller-owned SM120 output and quantization buffers."""
    out: torch.Tensor | None = None
    a_q: torch.Tensor | None = None
    a_sf: torch.Tensor | None = None
    y_q: torch.Tensor | None = None
    y_sf: torch.Tensor | None = None
    flags: torch.Tensor | None = None


def prepare_h3_nvfp4(fc1: torch.Tensor, fc2: torch.Tensor, *, recipe: str,
                     fc1_global_scale: float, fc2_global_scale: float) -> H3NVFP4Pack:
    """Pack only weights explicitly declared to use H3 gate-then-up SwiGLU."""
    if recipe != "minimax_h3_rms_adaln_swiglu_gate_up_v1":
        raise ValueError("An explicit MiniMax-H3 semantic recipe is required.")
    if (fc1.shape != (28672, 5376) or fc2.shape != (5376, 14336)
            or any(t.dtype != torch.bfloat16 or t.device != fc1.device or not t.is_contiguous() for t in (fc1, fc2))):
        raise ValueError("MiniMax-H3 FC1/FC2 weights require the exact BF16 trained layout.")
    if any(not math.isfinite(s) or s <= 0 for s in (fc1_global_scale, fc2_global_scale)):
        raise ValueError("Weight global scales must be positive and finite.")
    _inference_only(fc1, fc2)
    api = _api(fc1.device, sm120=True)
    # This 0.7.6 helper is not exported from diffusion_ops; the public SM100
    # helper uses a different layout and cannot be substituted.
    try:
        fc1_module = importlib.import_module("flashinfer.diffusion_ops.cake_minimax_h3_sm120_quant_fc1_swiglu")
        prepare_fc1 = fc1_module.prepare_minimax_h3_fc1_weight_nvfp4_sm120
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer 0.7.6 SM120 FC1 packer is unavailable.") from exc
    q1, sf1 = prepare_fc1(fc1, fc1_global_scale)
    q2, sf2 = api.prepare_minimax_h3_fc2_weight_nvfp4_sm120(fc2, fc2_global_scale)
    return H3NVFP4Pack(q1, sf1, q2, sf2, fc1_global_scale, fc2_global_scale)


def h3_mlp_flashinfer(p: H3MLPInputs, pack: H3NVFP4Pack, *, recipe: str,
                       a_global_scale: torch.Tensor, y_global_scale: torch.Tensor,
                       a_scale_value: float, y_scale_value: float,
                       workspace: H3MLPWorkspace | None = None) -> torch.Tensor:
    if recipe != "minimax_h3_rms_adaln_swiglu_gate_up_v1" or p.eps != 1e-5:
        raise ValueError("H3 MLP requires its exact AdaLN/SwiGLU recipe and epsilon 1e-5.")
    tensors = (p.x, p.norm_weight, p.scale, p.shift, p.index, p.gate, p.residual,
               pack.fc1_q, pack.fc1_sf, pack.fc2_q, pack.fc2_sf, a_global_scale, y_global_scale)
    _inference_only(*tensors)
    if any(t.device != p.x.device for t in tensors):
        raise ValueError("H3 operands must be on the same device.")
    if any(not math.isfinite(s) or s <= 0 for s in (a_scale_value, y_scale_value, pack.fc1_global_scale, pack.fc2_global_scale)):
        raise ValueError("H3 global scales must be positive and finite.")
    if (a_global_scale.numel() != 1 or y_global_scale.numel() != 1
            or a_global_scale.dtype != torch.float32 or y_global_scale.dtype != torch.float32
            or float(a_global_scale.item()) != a_scale_value or float(y_global_scale.item()) != y_scale_value):
        raise ValueError("Activation scale tensors must match their declared scalar values.")
    buffers = workspace if workspace is not None else H3MLPWorkspace()
    _inference_only(buffers.out)
    return _api(p.x.device, sm120=True).minimax_h3_mlp_nvfp4_sm120(
        p.x, p.norm_weight, p.scale, p.shift, p.index, p.gate, p.residual,
        a_global_scale, pack.fc1_q, pack.fc1_sf, 1.0 / (a_scale_value * pack.fc1_global_scale),
        y_global_scale, pack.fc2_q, pack.fc2_sf, 1.0 / (y_scale_value * pack.fc2_global_scale),
        out=buffers.out, workspace_a_q=buffers.a_q, workspace_a_sf=buffers.a_sf,
        workspace_y_q=buffers.y_q, workspace_y_sf=buffers.y_sf,
        workspace_flags=buffers.flags, eps=p.eps,
    )
