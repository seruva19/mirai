"""Bounded inference references for VSQA, Zen, MpFA and EFQ attention.

Algorithms: https://arxiv.org/abs/2611.33268, https://arxiv.org/abs/2611.35314,
https://arxiv.org/abs/2609.33135 and https://arxiv.org/abs/2609.09721.
Opt-in native products retain eager attention normalization; there is no fused
attention kernel or streaming KV-cache tier here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from mirai.core.models.lowbit_dit_attention import LowBitAttentionPolicy


@dataclass(frozen=True)
class VSQALayout:
    """Row-major video tokens, their 3-D cube dimensions, and gate lineage."""

    grid: tuple[int, int, int]
    cube: tuple[int, int, int]
    lineage: str
    cube_count: int

    def __post_init__(self) -> None:
        if (len(self.grid) != 3 or len(self.cube) != 3
                or any(type(x) is not int or x < 1 for x in (*self.grid, *self.cube))):
            raise ValueError("VSQA grid and cube must contain three positive integers")
        if not isinstance(self.lineage, str) or not self.lineage.strip():
            raise ValueError("VSQA layout requires a nonempty lineage")
        expected = math.prod((size + extent - 1) // extent for size, extent in zip(self.grid, self.cube))
        if type(self.cube_count) is not int or self.cube_count != expected:
            raise ValueError("VSQA declared cube count does not match the grid and cube shape")


@dataclass(frozen=True)
class VSQARequest:
    layout: VSQALayout
    sparsity: float
    gate: torch.Tensor
    gate_lineage: str
    global_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.layout, VSQALayout):
            raise TypeError("VSQA layout must be a VSQALayout")
        if not math.isfinite(self.sparsity) or not 0 <= self.sparsity < 1:
            raise ValueError("VSQA sparsity must be in [0, 1)")
        if self.gate_lineage != self.layout.lineage:
            raise ValueError("VSQA gate and layout lineage mismatch")
        if not isinstance(self.gate, torch.Tensor):
            raise TypeError("VSQA gate must be a tensor")
        if type(self.global_tokens) is not int or self.global_tokens < 0:
            raise ValueError("VSQA global token count must be a nonnegative integer")


def validate_vsqa_request(query, key, value, request, *, attn_mask, sink, softcap, causal, window):
    if not isinstance(request, VSQARequest):
        raise ValueError("VSQA requires an explicit layout and trained coarse gate")
    video_tokens = math.prod(request.layout.grid)
    if query.shape[1] != video_tokens + request.global_tokens or key.shape[1] != query.shape[1]:
        raise ValueError("VSQA layout does not match the self-attention token sequence")
    expected = (query.shape[0], video_tokens, query.shape[2], value.shape[-1])
    if (request.gate.shape != expected or request.gate.device != query.device
            or not request.gate.is_floating_point() or not bool(torch.isfinite(request.gate).all())):
        raise ValueError("VSQA gate must be finite BSHD on the input device")
    if request.sparsity > 0 and (attn_mask is not None or (sink is not None and sink.numel())
                                  or softcap > 0 or causal or window is not None):
        raise ValueError("sparse VSQA coarse attention does not support masks, sinks, softcap or windows")


@dataclass(frozen=True)
class OnlineAttentionState:
    row_max: torch.Tensor
    denominator: torch.Tensor
    numerator: torch.Tensor


@dataclass(frozen=True)
class EFQParameters:
    tau: float = -3.06
    h: float = 2.30
    microscale: int = 32

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau) or not math.isfinite(self.h) or self.h <= 0 or self.microscale < 1:
            raise ValueError("invalid EFQ affine parameters")


DEFAULT_EFQ_PARAMETERS = EFQParameters()


def efq_unnormalized(shifted: torch.Tensor, params: EFQParameters = DEFAULT_EFQ_PARAMETERS) -> torch.Tensor:
    """Decode the affine E2M1 operand shared by numerator and denominator."""
    if bool((torch.isnan(shifted) | torch.isposinf(shifted) | (shifted > 0)).any()):
        raise ValueError("EFQ requires nonpositive shifted scores or -inf")
    if shifted.shape[-1] == 0:
        return shifted.float()
    return _efq_tensor_decode(shifted, params.tau, params.h, params.microscale)


def _efq_tensor_decode(shifted: torch.Tensor, tau: float, h: float, microscale: int) -> torch.Tensor:
    """Decode a validated nonempty block without host-side tensor checks."""
    length = shifted.shape[-1]
    padded = F.pad(shifted.float(), (0, (-length) % microscale), value=-torch.inf)
    blocks = padded.reshape(*padded.shape[:-1], -1, microscale)
    maxima = blocks.amax(dim=-1, keepdim=True)
    finite = torch.isfinite(maxima)
    safe_maxima = torch.where(finite, maxima, torch.zeros_like(maxima))
    exponent = torch.floor((safe_maxima + math.log(2 / 9)) / math.log(2)).clamp(-149, 127)
    scale = torch.exp2(exponent)
    residual = blocks - exponent * math.log(2) - math.log(6)
    code = (torch.floor((residual - tau) * h) + 1).clamp(0, 7).long()
    levels = blocks.new_tensor((0., .5, 1., 1.5, 2., 3., 4., 6.))
    result = levels[code] * scale
    result = torch.where(finite & torch.isfinite(blocks), result, torch.zeros_like(result))
    return result.reshape(padded.shape)[..., :length]


def _online_efq_tensor_update(row_max: torch.Tensor, denominator: torch.Tensor,
                              numerator: torch.Tensor, scores: torch.Tensor,
                              values: torch.Tensor, *, tau: float, h: float,
                              microscale: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tensor-only EFQ recurrence shared by eager and compiled block updates."""
    new_max = torch.maximum(row_max, scores.amax(dim=-1, keepdim=True))
    safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
    factor = torch.exp(row_max - safe_max)
    operand = _efq_tensor_decode(scores - safe_max, tau, h, microscale)
    return (new_max,
            factor * denominator + operand.sum(-1, keepdim=True),
            factor * numerator + torch.matmul(operand, values))


def _validate_online_attention_update(state: OnlineAttentionState, scores: torch.Tensor,
                                      values: torch.Tensor) -> None:
    if (scores.ndim != 4 or values.ndim != 4 or scores.shape[:2] != values.shape[:2]
            or scores.shape[-1] != values.shape[-2]
            or state.row_max.shape != (*scores.shape[:-1], 1)
            or state.denominator.shape != state.row_max.shape
            or state.numerator.shape != (*scores.shape[:-1], values.shape[-1])):
        raise ValueError("online attention state and block shapes do not match")
    if bool((torch.isnan(scores) | torch.isposinf(scores)).any()):
        raise ValueError("attention scores cannot contain NaN or positive infinity")


@lru_cache(maxsize=8)
def _compiled_efq_block_update(tau: float, h: float, microscale: int):
    """Build a strict, lazy Inductor graph for one EFQ parameter set."""
    def graph(row_max, denominator, numerator, scores, values):
        if not torch.compiler.is_compiling():
            raise RuntimeError("compiled EFQ recurrence cannot fall back to eager execution")
        return _online_efq_tensor_update(
            row_max, denominator, numerator, scores, values,
            tau=tau, h=h, microscale=microscale,
        )

    return torch.compile(graph, backend="inductor", fullgraph=True, dynamic=True)


def _compiled_efq_online_attention_update(state: OnlineAttentionState, scores: torch.Tensor,
                                          values: torch.Tensor,
                                          efq: EFQParameters = DEFAULT_EFQ_PARAMETERS) -> OnlineAttentionState:
    _validate_online_attention_update(state, scores, values)
    if scores.shape[-1] == 0:
        return state
    updated = _compiled_efq_block_update(efq.tau, efq.h, efq.microscale)(
        state.row_max, state.denominator, state.numerator, scores, values,
    )
    return OnlineAttentionState(*updated)


def _triton_efq_online_attention_update(state: OnlineAttentionState, scores: torch.Tensor,
                                        values: torch.Tensor,
                                        efq: EFQParameters = DEFAULT_EFQ_PARAMETERS) -> OnlineAttentionState:
    _validate_online_attention_update(state, scores, values)
    if scores.shape[-1] == 0:
        return state
    tensors = (state.row_max, state.denominator, state.numerator, scores, values)
    if any(t.dtype != torch.float32 or t.device != scores.device for t in tensors):
        raise ValueError("Triton EFQ recurrence requires same-device FP32 state, scores, and values")
    from mirai.core.models.vsqa_efq_triton import update_vsqa_efq_block

    updated = update_vsqa_efq_block(
        state.row_max.contiguous(),
        state.denominator.contiguous(),
        state.numerator.contiguous(),
        scores.contiguous(),
        values.contiguous(),
        tau=efq.tau, h=efq.h, microscale=efq.microscale,
    )
    return OnlineAttentionState(*updated)


def online_attention_update(state: OnlineAttentionState, scores: torch.Tensor, values: torch.Tensor,
                            *, probability: str, efq: EFQParameters = DEFAULT_EFQ_PARAMETERS,
                            native_value_scale: torch.Tensor | None = None,
                            native_value_operand: _NativeMPFAPVRightOperand | None = None) -> OnlineAttentionState:
    """Accumulate one logical KV block, including all-masked and empty blocks."""
    from mirai.core.models.lowbit_dit_attention import _quant_e4m3

    _validate_online_attention_update(state, scores, values)
    if scores.shape[-1] == 0:
        return state
    if native_value_operand is not None and native_value_scale is None:
        raise ValueError("native PV prepared operand requires a value scale")
    if probability == "efq":
        if native_value_scale is not None or native_value_operand is not None:
            raise ValueError("native PV requires FP8 probability operands")
        return OnlineAttentionState(*_online_efq_tensor_update(
            state.row_max, state.denominator, state.numerator, scores, values,
            tau=efq.tau, h=efq.h, microscale=efq.microscale,
        ))
    new_max = torch.maximum(state.row_max, scores.amax(dim=-1, keepdim=True))
    safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
    factor = torch.exp(state.row_max - safe_max)
    shifted = scores - safe_max
    if probability == "fp8":
        denominator_operand = torch.exp(shifted)
        operand = (None if native_value_scale is not None else
                   _quant_e4m3(denominator_operand, denominator_operand.new_tensor(1 / 448)))
    elif probability == "exact":
        operand = denominator_operand = torch.exp(shifted)
    else:
        raise ValueError("unsupported online probability format")
    if native_value_scale is not None:
        if probability != "fp8":
            raise ValueError("native PV requires FP8 probability operands")
        product = _native_mpfa_pv(
            denominator_operand, values, native_value_scale, value_operand=native_value_operand,
        )
    else:
        product = torch.matmul(operand, values)
    return OnlineAttentionState(new_max, factor * state.denominator + denominator_operand.sum(-1, keepdim=True),
                                factor * state.numerator + product)


def _nvfp4(value: torch.Tensor) -> torch.Tensor:
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )
    width = value.shape[-1]
    padded = F.pad(value.float(), (0, (-width) % 16))
    packed, scales, global_scale, meta = quantize_microscaling("nvfp4", padded)
    return dequantize_microscaling(packed, scales, global_scale, meta,
                                   dtype=torch.float32, device=value.device)[..., :width]


@dataclass(frozen=True)
class _NVFP4Rows:
    codes: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    columns: int


@dataclass(frozen=True)
class _NativeFP4QKRightOperand:
    matrix: torch.Tensor
    scales: torch.Tensor
    rows: int
    columns: int


@dataclass(frozen=True)
class _NativeMPFAPVRightOperand:
    """One zero-padded E4M3 value block in the native PV right-hand layout."""

    matrix: torch.Tensor
    key_count: int
    width: int


_NATIVE_MPFA_PV_STAGING_BUDGET_BYTES = 64 * 1024 * 1024


def _native_mpfa_pv_staging_bytes(total_keys: int, width: int, block_size: int) -> int:
    """Estimate physical FP8 panels for one batch/KV head, including per-block padding."""
    if (type(total_keys) is not int or total_keys < 0 or type(width) is not int or width < 1
            or type(block_size) is not int or block_size < 1):
        raise ValueError("native MpFA PV staging dimensions must be nonnegative with positive width and block size")
    full_blocks, tail_keys = divmod(total_keys, block_size)
    padded_full_keys = block_size + (-block_size) % 16
    padded_tail_keys = tail_keys + (-tail_keys) % 16
    padded_width = width + (-width) % 16
    return padded_width * (full_blocks * padded_full_keys + padded_tail_keys)


def _nvfp4_rows(value: torch.Tensor) -> tuple[torch.Tensor, _NVFP4Rows]:
    """Quantize the entire input before exposing row-aligned native payloads."""
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )

    width = value.shape[-1]
    padded = F.pad(value.float(), (0, (-width) % 16))
    packed, scales, global_scale, meta = quantize_microscaling("nvfp4", padded)
    decoded = dequantize_microscaling(packed, scales, global_scale, meta,
                                      dtype=torch.float32, device=value.device)[..., :width]
    groups = padded.shape[-1] // 16
    rows = _NVFP4Rows(packed.reshape(*value.shape[:-1], groups, 8),
                      scales.reshape(*value.shape[:-1], groups), global_scale, padded.shape[-1])
    return decoded, rows


def native_vsqa_qk_status(device: torch.device) -> tuple[bool, str]:
    """Report the strict SM120 and PyTorch requirements without running a matmul."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, "CUDA device required"
    if tuple(torch.cuda.get_device_capability(device)) != (12, 0):
        return False, "native VSQA QK requires SM120 (compute capability 12.0)"
    from mirai.core.moe.runtime.gemm import probe_backend

    status = probe_backend("scaled_mm_fp4", device=device)
    if not status.available:
        return False, status.reason
    if not hasattr(torch, "float8_e4m3fn"):
        return False, "native VSQA QK requires PyTorch E4M3 scales"
    return True, "PyTorch SM120 block-scaled NVFP4 QK with eager VSQA"


def native_vsqa_compiled_efq_status(device: torch.device) -> tuple[bool, str]:
    """Report availability for explicit SM120 NVFP4 QK plus compiled EFQ."""
    available, reason = native_vsqa_qk_status(torch.device(device))
    if not available:
        return False, reason
    if (not callable(getattr(torch, "compile", None)) or not hasattr(torch, "compiler")
            or not callable(getattr(torch.compiler, "is_compiling", None))
            or importlib.util.find_spec("triton") is None):
        return False, "compiled EFQ requires torch.compile with CUDA Triton support"
    from torch import _dynamo

    if _dynamo.config.suppress_errors:
        return False, "compiled EFQ requires torch._dynamo.config.suppress_errors=False"
    return True, "PyTorch SM120 block-scaled NVFP4 QK with compiled EFQ recurrence"


def native_vsqa_triton_efq_status(device: torch.device) -> tuple[bool, str]:
    """Report availability for explicit SM120 NVFP4 QK plus Triton EFQ."""
    available, reason = native_vsqa_qk_status(torch.device(device))
    if not available:
        return False, reason
    if importlib.util.find_spec("triton") is None:
        return False, "Triton EFQ recurrence requires Triton"
    if importlib.util.find_spec("mirai.core.models.vsqa_efq_triton") is None:
        return False, "VSQA Triton EFQ kernel module is unavailable"
    return True, "PyTorch SM120 block-scaled NVFP4 QK with Triton EFQ recurrence"


def _native_fp4_qk_right_operand(key: _NVFP4Rows, *, batch: int, key_head: int,
                                 positions: torch.Tensor) -> _NativeFP4QKRightOperand:
    """Pack selected key rows into a reusable physical QK right operand."""
    from mirai.core.models.compressed_weights.quantization.native_fp4 import _native_payload

    key_count = positions.numel()
    padded_keys = key_count + (-key_count) % 32
    padded_columns = key.columns + (-key.columns) % 128
    k_codes = key.codes[batch, key_head].index_select(0, positions).reshape(-1, 8)
    k_scales = key.scales[batch, key_head].index_select(0, positions).reshape(-1)
    matrix, scales = _native_payload(
        k_codes, k_scales, key_count, key.columns, block_size=16,
        scale_dtype=torch.float8_e4m3fn, padded_rows=padded_keys,
        padded_columns=padded_columns,
    )
    return _NativeFP4QKRightOperand(matrix, scales, key_count, key.columns)


def _native_vsqa_qk(query: _NVFP4Rows, key: _NVFP4Rows, *, batch: int,
                    query_head: int, rows: torch.Tensor, positions: torch.Tensor,
                    key_head: int | None = None,
                    key_operand: _NativeFP4QKRightOperand | None = None) -> torch.Tensor:
    """Multiply selected quantized rows; VSQA uses matching query and key heads by default."""
    from mirai.core.models.compressed_weights.quantization.native_fp4 import _native_payload

    if query.columns != key.columns:
        raise ValueError("native VSQA QK payload widths differ")
    if key_head is None:
        key_head = query_head
    row_count, key_count = rows.numel(), positions.numel()
    padded_rows = row_count + (-row_count) % 32
    padded_columns = query.columns + (-query.columns) % 128
    q_codes = query.codes[batch, query_head].index_select(0, rows).reshape(-1, 8)
    q_scales = query.scales[batch, query_head].index_select(0, rows).reshape(-1)
    a, sa = _native_payload(q_codes, q_scales, row_count, query.columns, block_size=16,
                            scale_dtype=torch.float8_e4m3fn, padded_rows=padded_rows,
                            padded_columns=padded_columns)
    if key_operand is None:
        key_operand = _native_fp4_qk_right_operand(
            key, batch=batch, key_head=key_head, positions=positions,
        )
    if key_operand.rows != key_count or key_operand.columns != key.columns:
        raise ValueError("native VSQA QK key operand does not match the selected rows")
    scale = query.global_scale * key.global_scale
    result = torch._scaled_mm(a, key_operand.matrix.t(), sa, key_operand.scales,
                              out_dtype=torch.float32, use_fast_accum=False)
    result = result[:row_count, :key_count]
    if not bool(torch.isfinite(scale) & (scale > 0)):
        if bool((result == 0).all()):
            return result.unsqueeze(0).unsqueeze(0)
        raise ValueError("native VSQA QK global scale product is not representable in FP32")
    return (result * scale).unsqueeze(0).unsqueeze(0)


def native_mpfa_status(device: torch.device) -> tuple[bool, str]:
    """Require both SM120 NVFP4 QK and scaled E4M3 PV support."""
    available, reason = native_vsqa_qk_status(device)
    if not available:
        return available, reason
    from mirai.core.moe.runtime.gemm import probe_backend

    status = probe_backend("scaled_mm_fp8", device=torch.device(device))
    if not status.available:
        return False, status.reason
    return True, "PyTorch SM120 NVFP4 QK and E4M3 PV with eager MpFA normalization"


def _native_mpfa_pv_right_operand(value_codes: torch.Tensor) -> _NativeMPFAPVRightOperand:
    """Pack one logical key block as a zero-padded, reusable E4M3 right operand."""
    if value_codes.ndim != 2 or value_codes.dtype != torch.uint8:
        raise ValueError("native MpFA PV values must be a rank-two uint8 E4M3 payload")
    key_count, width = value_codes.shape
    padded_columns = key_count + (-key_count) % 16
    padded_width = width + (-width) % 16
    if key_count:
        right = F.pad(value_codes.transpose(0, 1),
                      (0, padded_columns - key_count, 0, padded_width - width))
        right = right.contiguous()
    else:
        right = value_codes.new_zeros((padded_width, padded_columns))
    matrix = right.view(torch.float8_e4m3fn).transpose(0, 1)
    return _NativeMPFAPVRightOperand(matrix, key_count, width)


def _native_mpfa_pv(probability: torch.Tensor, value_codes: torch.Tensor,
                    value_scale: torch.Tensor, *,
                    value_operand: _NativeMPFAPVRightOperand | None = None) -> torch.Tensor:
    """Multiply one logical block using zero-padded tensorwise E4M3 operands.

    ``value_operand`` reuses a previously packed V block. Omitting it retains
    the raw private PV seam and packs the supplied codes for this call.
    """
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _encode_e4m3

    batch, heads, rows, columns = probability.shape
    width = value_codes.shape[-1]
    if (value_codes.dtype != torch.uint8 or value_codes.shape[:3] != (batch, heads, columns)
            or value_scale.shape != (batch, heads, 1, 1)):
        raise ValueError("native MpFA PV payload shapes do not match")
    padded_rows = rows + (-rows) % 16
    padded_columns = columns + (-columns) % 16
    padded_width = width + (-width) % 16
    if value_operand is not None:
        if (not isinstance(value_operand, _NativeMPFAPVRightOperand) or batch != 1 or heads != 1
                or value_operand.key_count != columns or value_operand.width != width
                or value_operand.matrix.shape != (padded_columns, padded_width)
                or value_operand.matrix.dtype != torch.float8_e4m3fn
                or value_operand.matrix.device != probability.device):
            raise ValueError("native MpFA PV prepared V operand does not match its logical block")
    probability_scale = probability.new_tensor(1 / 448)
    probability_codes = _encode_e4m3(probability / probability_scale)
    unit_scale = torch.ones(1, device=probability.device, dtype=torch.float32)
    output = probability.new_empty((batch, heads, rows, width))
    for b in range(batch):
        for h in range(heads):
            left = F.pad(probability_codes[b, h], (0, padded_columns - columns, 0, padded_rows - rows))
            left = left.contiguous().view(torch.float8_e4m3fn)
            right = (value_operand.matrix if value_operand is not None else
                     _native_mpfa_pv_right_operand(value_codes[b, h]).matrix)
            result = torch._scaled_mm(left, right, scale_a=unit_scale, scale_b=unit_scale,
                                      out_dtype=torch.float32, use_fast_accum=False)
            if (not isinstance(result, torch.Tensor) or result.shape != (padded_rows, padded_width)
                    or result.dtype != torch.float32 or result.device != probability.device):
                raise RuntimeError("native MpFA PV returned an invalid shape, dtype, or device")
            output[b, h] = (result[:rows, :width] * probability_scale) * value_scale[b, h]
    return output


def _zen_inputs(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equation 1 for one bidirectional key set and groups of up to 128 queries."""
    dim = q.shape[-1]
    kmean = k.mean(dim=-2, keepdim=True)
    kres = k - kmean
    khat = _nvfp4(kres)
    kdot = (khat * kres).sum(-1, keepdim=True)
    knorm = kres.square().sum(-1, keepdim=True)
    if bool(((knorm > 0) & (kdot <= 0)).any()):
        raise ValueError("Zen key shrinkage correction is undefined")
    beta = torch.where(knorm > 0, knorm / kdot.clamp_min(1e-30), torch.ones_like(knorm))
    parts_q, parts_bias = [], []
    for start in range(0, q.shape[-2], 128):
        block = q[..., start:start + 128, :]
        qmean = block.mean(dim=-2, keepdim=True)
        qres = block - qmean
        qhat = _nvfp4(qres)
        qnorm = qres.square().sum(-1, keepdim=True)
        qdot = (qhat * qres).sum(-1, keepdim=True)
        if bool(((qnorm > 0) & (qdot <= 0)).any()):
            raise ValueError("Zen query shrinkage correction is undefined")
        alpha = torch.where(qnorm > 0, qdot / qnorm.clamp_min(1e-30), torch.ones_like(qnorm))
        variance = ((qhat - qres).square().sum(-1, keepdim=True) @ khat.square().sum(-1).unsqueeze(-2)
                    + block.square().sum(-1, keepdim=True) @ (khat - kres).square().sum(-1).unsqueeze(-2)) / dim**2
        compensation = (qmean @ (beta * khat).transpose(-1, -2) + block @ kmean.transpose(-1, -2)) / math.sqrt(dim)
        parts_q.append(qhat / alpha)
        parts_bias.append(compensation - .5 * variance)
    return torch.cat(parts_q, dim=-2), beta * khat, torch.cat(parts_bias, dim=-2)


def _cube_ids(layout: VSQALayout, device: torch.device) -> tuple[torch.Tensor, int]:
    t, h, w = layout.grid
    ct, ch, cw = layout.cube
    pos = torch.arange(t * h * w, device=device)
    z, y, x = pos // (h * w), (pos // w) % h, pos % w
    ny, nx = math.ceil(h / ch), math.ceil(w / cw)
    ids = ((z // ct) * ny + y // ch) * nx + x // cw
    return ids, layout.cube_count


def vsqa_mask_and_coarse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         request: VSQARequest) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool 3-D cubes, select keys per cube and return the gated global branch."""
    ids, count = _cube_ids(request.layout, q.device)
    def pool(x):
        video = x[..., :ids.numel(), :]
        return torch.stack([video[..., ids == i, :].mean(dim=-2) for i in range(count)], dim=-2)
    qp, kp, vp = pool(q), pool(k), pool(v)
    coarse_scores = qp @ kp.transpose(-1, -2) / math.sqrt(q.shape[-1])
    count_keep = max(1, math.ceil((1 - request.sparsity) * count))
    selected = torch.argsort(coarse_scores, dim=-1, descending=True, stable=True)[..., :count_keep]
    cube_mask = torch.zeros_like(coarse_scores, dtype=torch.bool).scatter(-1, selected, True)
    mask = cube_mask.index_select(-2, ids).index_select(-1, ids)
    coarse = (torch.softmax(coarse_scores, dim=-1) @ vp).index_select(-2, ids)
    coarse = coarse * request.gate.float().transpose(1, 2)
    if request.global_tokens:
        mask = F.pad(mask, (0, request.global_tokens, 0, request.global_tokens), value=True)
        coarse = F.pad(coarse, (0, 0, 0, request.global_tokens))
    return mask, coarse


def _vsqa_chunk_size(batch: int, heads: int, tokens: int, dim: int, value_dim: int,
                     cubes: int, tile: int, budget: int) -> int:
    """Bound score-dependent workspace in FP32-element equivalents."""
    cube_pairs = batch * heads * cubes * cubes
    # Include sorting indices, softmax, masks, and pooled/coarse feature tensors.
    coarse_peak = 8 * cube_pairs + 6 * batch * heads * cubes * (dim + value_dim + 1)
    resident = cube_pairs + batch * heads * cubes * value_dim
    tile = min(tile, tokens)
    padded_tile = ((tile + DEFAULT_EFQ_PARAMETERS.microscale - 1)
                   // DEFAULT_EFQ_PARAMETERS.microscale * DEFAULT_EFQ_PARAMETERS.microscale)
    # Selected K/V and indices, plus score, correction, EFQ and row-state temporaries.
    fixed = 2 * tokens + 2 * tile * (dim + value_dim + 8)
    per_row = 32 * padded_tile + 8 * (dim + value_dim + 1)
    available = budget - resident - fixed
    if coarse_peak > budget or available < per_row:
        raise ValueError("low-bit attention reference score budget exceeded")
    return min(128, available // per_row)


def _sparse_vsqa_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                           policy: LowBitAttentionPolicy, quantized: bool,
                           native_qk: bool = False, compiled_efq: bool = False,
                           triton_efq: bool = False) -> torch.Tensor:
    """Evaluate selected keys in their original online-attention tiles."""
    if compiled_efq and (not native_qk or not quantized):
        raise ValueError("compiled EFQ requires native VSQA QK with quantization enabled")
    if triton_efq and (not native_qk or not quantized):
        raise ValueError("Triton EFQ requires native VSQA QK with quantization enabled")
    request = policy.vsqa
    batch, tokens, heads, dim = query.shape
    value_dim = value.shape[-1]
    chunk_size = _vsqa_chunk_size(batch, heads, tokens, dim, value_dim,
                                  request.layout.cube_count, policy.value_block_size,
                                  policy.max_score_elements)
    q = query.float().transpose(1, 2)
    repeats = heads // key.shape[2]
    k = key.float().transpose(1, 2).repeat_interleave(repeats, 1)
    v = value.float().transpose(1, 2).repeat_interleave(repeats, 1)
    ids, count = _cube_ids(request.layout, query.device)
    video_tokens = ids.numel()

    def pool(x: torch.Tensor) -> torch.Tensor:
        video = x[..., :video_tokens, :]
        return torch.stack([video[..., ids == i, :].mean(dim=-2) for i in range(count)], dim=-2)

    qp, kp, vp = pool(q), pool(k), pool(v)
    cube_scores = qp @ kp.transpose(-1, -2) / math.sqrt(dim)
    count_keep = max(1, math.ceil((1 - request.sparsity) * count))
    selected = torch.argsort(cube_scores, dim=-1, descending=True, stable=True)[..., :count_keep]
    cube_mask = torch.zeros_like(cube_scores, dtype=torch.bool).scatter(-1, selected, True)
    coarse = torch.softmax(cube_scores, dim=-1) @ vp
    del qp, kp, vp, cube_scores, selected

    if quantized:
        kmean = k.mean(dim=-2, keepdim=True)
        kres = k - kmean
        if native_qk:
            khat, k_payload = _nvfp4_rows(kres)
        else:
            khat = _nvfp4(kres)
        kdot = (khat * kres).sum(-1, keepdim=True)
        knorm = kres.square().sum(-1, keepdim=True)
        if bool(((knorm > 0) & (kdot <= 0)).any()):
            raise ValueError("Zen key shrinkage correction is undefined")
        beta = torch.where(knorm > 0, knorm / kdot.clamp_min(1e-30), torch.ones_like(knorm))
        kscore = beta * khat
        khat_norm = khat.square().sum(-1)
        kerror = (khat - kres).square().sum(-1)
        v = _nvfp4(v)
    else:
        kscore = k

    output = q.new_empty((batch, heads, tokens, value_dim))
    probability = "efq" if quantized else "exact"
    gate = request.gate.float().transpose(1, 2)
    token_ids = F.pad(ids, (0, request.global_tokens), value=-1)
    for qstart in range(0, tokens, 128):
        block = q[..., qstart:qstart + 128, :]
        block_ids = token_ids[qstart:qstart + block.shape[-2]]
        if quantized:
            qmean = block.mean(dim=-2, keepdim=True)
            qres = block - qmean
            if native_qk:
                qhat, q_payload = _nvfp4_rows(qres)
            else:
                qhat = _nvfp4(qres)
            qnorm = qres.square().sum(-1, keepdim=True)
            qdot = (qhat * qres).sum(-1, keepdim=True)
            if bool(((qnorm > 0) & (qdot <= 0)).any()):
                raise ValueError("Zen query shrinkage correction is undefined")
            alpha = torch.where(qnorm > 0, qdot / qnorm.clamp_min(1e-30), torch.ones_like(qnorm))
            qscore = qhat / alpha
            qerror = (qhat - qres).square().sum(-1, keepdim=True)
            block_norm = block.square().sum(-1, keepdim=True)
        else:
            qscore = block
        for b in range(batch):
            for h in range(heads):
                for cube in block_ids.unique(sorted=True).tolist():
                    rows = torch.nonzero(block_ids == cube, as_tuple=False).flatten()
                    for offset in range(0, rows.numel(), chunk_size):
                        local = rows[offset:offset + chunk_size]
                        logical = local + qstart
                        qs = qscore[b:b + 1, h:h + 1].index_select(-2, local)
                        shape = (1, 1, local.numel(), 1)
                        state = OnlineAttentionState(q.new_full(shape, -torch.inf), q.new_zeros(shape),
                                                     q.new_zeros((*shape[:-1], value_dim)))
                        for kstart in range(0, tokens, policy.value_block_size):
                            stop = min(kstart + policy.value_block_size, tokens)
                            key_ids = token_ids[kstart:stop]
                            if cube == -1:
                                keep = torch.ones_like(key_ids, dtype=torch.bool)
                            else:
                                keep = (key_ids == -1) | cube_mask[b, h, cube].index_select(
                                    0, key_ids.clamp_min(0))
                            positions = torch.nonzero(keep, as_tuple=False).flatten()
                            if positions.numel() == 0:
                                continue
                            ks = kscore[b:b + 1, h:h + 1, kstart:stop].index_select(-2, positions)
                            if native_qk:
                                fine = _native_vsqa_qk(q_payload, k_payload, batch=b, query_head=h,
                                                       rows=local, positions=positions + kstart)
                                selected_alpha = alpha[b:b + 1, h:h + 1].index_select(-2, local)
                                selected_beta = beta[b:b + 1, h:h + 1, kstart:stop].index_select(-2, positions)
                                fine = fine / selected_alpha * selected_beta.transpose(-1, -2) / math.sqrt(dim)
                            else:
                                fine = qs @ ks.transpose(-1, -2) / math.sqrt(dim)
                            if quantized:
                                qb = block[b:b + 1, h:h + 1].index_select(-2, local)
                                qe = qerror[b:b + 1, h:h + 1].index_select(-2, local)
                                qn = block_norm[b:b + 1, h:h + 1].index_select(-2, local)
                                kn = khat_norm[b:b + 1, h:h + 1, kstart:stop].index_select(-1, positions)
                                ke = kerror[b:b + 1, h:h + 1, kstart:stop].index_select(-1, positions)
                                variance = (qe @ kn.unsqueeze(-2) + qn @ ke.unsqueeze(-2)) / dim**2
                                compensation = (qmean[b:b + 1, h:h + 1] @ ks.transpose(-1, -2)
                                                + qb @ kmean[b:b + 1, h:h + 1].transpose(-1, -2)) / math.sqrt(dim)
                                fine = fine + (compensation - .5 * variance)
                            scores = q.new_full((1, 1, local.numel(), stop - kstart), -torch.inf)
                            scores.index_copy_(-1, positions, fine)
                            block_values = v[b:b + 1, h:h + 1, kstart:stop]
                            if compiled_efq:
                                state = _compiled_efq_online_attention_update(state, scores, block_values)
                            elif triton_efq:
                                state = _triton_efq_online_attention_update(state, scores, block_values)
                            else:
                                state = online_attention_update(
                                    state, scores, block_values, probability=probability,
                                )
                        denominator = torch.where(state.denominator > 0, state.denominator,
                                                  torch.ones_like(state.denominator))
                        result = state.numerator / denominator
                        if cube != -1:
                            gated_coarse = coarse[b, h, cube] * gate[b, h].index_select(0, logical)
                            result = result + gated_coarse
                        output[b, h].index_copy_(0, logical, result[0, 0])
    return output.transpose(1, 2).to(query.dtype)


def native_vsqa_qk_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                             policy: LowBitAttentionPolicy,
                             attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Execute bounded sparse VSQA with an SM120 NVFP4 QK matmul."""
    _validate_native_vsqa_qk_request(query, key, value, policy=policy, attn_mask=attn_mask,
                                    compiled_efq=False)
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _sparse_vsqa_reference(query, key, value, policy=policy, quantized=True, native_qk=True)


def native_vsqa_compiled_efq_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                                       policy: LowBitAttentionPolicy,
                                       attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Run native SM120 NVFP4 QK with an explicit compiled EFQ block recurrence."""
    _validate_native_vsqa_qk_request(query, key, value, policy=policy, attn_mask=attn_mask,
                                    compiled_efq=True)
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _sparse_vsqa_reference(
            query, key, value, policy=policy, quantized=True, native_qk=True, compiled_efq=True,
        )


def native_vsqa_triton_efq_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                                     policy: LowBitAttentionPolicy,
                                     attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Run native SM120 NVFP4 QK with a Triton EFQ block recurrence."""
    _validate_native_vsqa_qk_request(query, key, value, policy=policy, attn_mask=attn_mask,
                                    compiled_efq=False, triton_efq=True)
    from mirai.core.models.vsqa_efq_triton import MAX_KEY_BLOCK, MAX_VALUE_CHANNELS

    if min(policy.value_block_size, key.shape[1]) > MAX_KEY_BLOCK:
        raise ValueError(f"Triton EFQ recurrence supports at most {MAX_KEY_BLOCK} keys per block")
    if value.shape[-1] > MAX_VALUE_CHANNELS:
        raise ValueError(f"Triton EFQ recurrence supports at most {MAX_VALUE_CHANNELS} value channels")
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _sparse_vsqa_reference(
            query, key, value, policy=policy, quantized=True, native_qk=True, triton_efq=True,
        )


def _validate_native_vsqa_qk_request(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                                     policy: LowBitAttentionPolicy,
                                     attn_mask: torch.Tensor | None,
                                     compiled_efq: bool,
                                     triton_efq: bool = False) -> None:
    from mirai.core.models.lowbit_dit_attention import LowBitMode, _validate_inputs

    if compiled_efq and triton_efq:
        raise ValueError("only one native VSQA EFQ recurrence may be selected")
    label = ("Triton EFQ" if triton_efq else
             "compiled EFQ" if compiled_efq else "native VSQA QK")
    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError(f"{label} does not support CUDA graph capture")
    _validate_inputs(query, key, value)
    if policy.mode != LowBitMode.NVFP4_VSQA:
        raise ValueError(f"{label} requires nvfp4_vsqa mode")
    validate_vsqa_request(query, key, value, policy.vsqa, attn_mask=attn_mask, sink=None,
                          softcap=0.0, causal=False, window=None)
    if policy.vsqa.sparsity <= 0:
        raise ValueError(f"{label} requires nonzero sparsity")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, policy.vsqa.gate)):
        raise ValueError(f"{label} is inference-only")
    status = (native_vsqa_triton_efq_status if triton_efq else
              native_vsqa_compiled_efq_status if compiled_efq else native_vsqa_qk_status)
    available, reason = status(query.device)
    if not available:
        raise RuntimeError(f"{label} unavailable: {reason}")


def _native_mpfa_attention_tiled(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
    policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None,
    sink: torch.Tensor | None, softcap: float, causal: bool,
    window: tuple[int, int] | None,
) -> torch.Tensor:
    """Run native MpFA with bounded per-head query score tiles."""
    from mirai.core.models.lowbit_dit_attention import (
        _logits, _native_attention_mask,
    )

    batch, nq, heads, dim = query.shape
    nk, kvheads = key.shape[1:3]
    sink_count = 0 if sink is None else sink.shape[0]
    score_width = nk + sink_count
    query_tile = min(nq, policy.max_score_elements // score_width)
    if query_tile < 1:
        raise ValueError("native MpFA score budget cannot fit one complete query row")
    available, reason = native_mpfa_status(query.device)
    if not available:
        raise RuntimeError(f"native MpFA unavailable: {reason}")

    total_keys = nk + sink_count
    pv_staging_bytes = _native_mpfa_pv_staging_bytes(
        total_keys, value.shape[-1], policy.value_block_size,
    )
    reuse_native_pv = (
        pv_staging_bytes <= _NATIVE_MPFA_PV_STAGING_BUDGET_BYTES
        and heads // kvheads > 1
    )

    logical_mask = _native_attention_mask(
        attn_mask, device=query.device, batch=batch, heads=heads,
        queries=nq, keys=nk, query_tile=query_tile,
    )
    q = query.float().transpose(1, 2)
    k = key.float().transpose(1, 2)
    v = value.float().transpose(1, 2)
    if not bool(torch.isfinite(v).all()):
        raise ValueError("native MpFA values must be representable in FP32")

    # Center and quantize each complete sequence once; query tiling applies only
    # to the native score product and its rank-one compensation.
    qmean, kmean = q.mean(-2, keepdim=True), k.mean(-2, keepdim=True)
    qc, kc = q - qmean, k - kmean
    qscore, q_payload = _nvfp4_rows(qc)
    kscore, k_payload = _nvfp4_rows(kc)

    value_scale = v.abs().amax(dim=(-2, -1), keepdim=True) / 448
    native_value_scale = torch.where(value_scale > 0, value_scale, torch.ones_like(value_scale))
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _encode_e4m3

    value_codes = _encode_e4m3(v / native_value_scale)
    positions = torch.arange(nk, device=query.device)
    output = torch.empty((*query.shape[:-1], value.shape[-1]), device=query.device, dtype=query.dtype)
    scale = math.sqrt(dim)

    heads_per_kv_head = heads // kvheads
    for batch_index in range(batch):
        for kv_head_index in range(kvheads):
            key_operand = _native_fp4_qk_right_operand(
                k_payload, batch=batch_index, key_head=kv_head_index, positions=positions,
            )
            head_values = value_codes[batch_index:batch_index + 1, kv_head_index:kv_head_index + 1]
            head_scale = native_value_scale[batch_index:batch_index + 1, kv_head_index:kv_head_index + 1]
            if sink_count:
                head_values = F.pad(head_values, (0, 0, 0, sink_count))
            pv_operands = None
            if reuse_native_pv:
                pv_operands = tuple(
                    _native_mpfa_pv_right_operand(
                        head_values[0, 0, key_start:min(key_start + policy.value_block_size, total_keys), :],
                    )
                    for key_start in range(0, total_keys, policy.value_block_size)
                )
            first_query_head = kv_head_index * heads_per_kv_head
            for head_index in range(first_query_head, first_query_head + heads_per_kv_head):
                if sink_count:
                    sink_logits = sink[:, head_index].float().view(1, 1, 1, sink_count)
                for start in range(0, nq, query_tile):
                    stop = min(nq, start + query_tile)
                    rows = torch.arange(start, stop, device=query.device)
                    native_scores = _native_vsqa_qk(
                        q_payload, k_payload, batch=batch_index, query_head=head_index,
                        key_head=kv_head_index, rows=rows, positions=positions,
                        key_operand=key_operand,
                    ) / scale
                    q_block = q[batch_index:batch_index + 1, head_index:head_index + 1, start:stop]
                    head_qmean = qmean[batch_index:batch_index + 1, head_index:head_index + 1]
                    head_kmean = kmean[batch_index:batch_index + 1, kv_head_index:kv_head_index + 1]
                    head_kcentered = kc[batch_index:batch_index + 1, kv_head_index:kv_head_index + 1]
                    score_bias = (
                        head_qmean @ head_kcentered.transpose(-1, -2)
                        + q_block @ head_kmean.transpose(-1, -2)
                    ) / scale
                    mask = (None if logical_mask is None else
                            logical_mask[batch_index:batch_index + 1, head_index:head_index + 1, start:stop])
                    scores = _logits(
                        qscore[batch_index:batch_index + 1, head_index:head_index + 1, start:stop],
                        kscore[batch_index:batch_index + 1, kv_head_index:kv_head_index + 1],
                        original_dim=dim, attn_mask=mask, permutation=None,
                        causal=causal, window=window, softcap=softcap,
                        score_bias=score_bias, precomputed_scores=native_scores,
                        query_offset=start, mask_validated=True,
                    )
                    if sink_count:
                        scores = torch.cat((scores, sink_logits.expand(1, 1, stop - start, -1)), dim=-1)
                    shape = (1, 1, stop - start, 1)
                    state = OnlineAttentionState(
                        scores.new_full(shape, -torch.inf), scores.new_zeros(shape),
                        scores.new_zeros((1, 1, stop - start, value.shape[-1])),
                    )
                    for block_index, key_start in enumerate(range(0, total_keys, policy.value_block_size)):
                        key_stop = min(key_start + policy.value_block_size, total_keys)
                        state = online_attention_update(
                            state, scores[..., key_start:key_stop],
                            head_values[..., key_start:key_stop, :], probability="fp8",
                            native_value_scale=head_scale,
                            native_value_operand=(None if pv_operands is None else pv_operands[block_index]),
                        )
                    denominator = torch.where(state.denominator > 0, state.denominator,
                                              torch.ones_like(state.denominator))
                    output[batch_index, start:stop, head_index] = (
                        state.numerator / denominator
                    ).reshape(stop - start, value.shape[-1]).to(query.dtype)
            if pv_operands is not None:
                del pv_operands
    return output


def _nvfp4_attention_reference_impl(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                              policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
                              sink: torch.Tensor | None = None, softcap: float = 0.0,
                              causal: bool = False, window: tuple[int, int] | None = None,
                              quantized: bool = True, native_mpfa: bool = False) -> torch.Tensor:
    from mirai.core.models.lowbit_dit_attention import LowBitMode, _logits, _quant_e4m3, _validate_inputs

    if query.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("low-bit attention reference does not support CUDA graph capture")
    _validate_inputs(query, key, value)
    if not math.isfinite(softcap):
        raise ValueError("attention softcap must be finite")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, sink) if t is not None):
        raise ValueError("low-bit attention references are inference-only")
    if (torch.is_grad_enabled() and policy.vsqa is not None and policy.vsqa.gate.requires_grad):
        raise ValueError("low-bit attention references are inference-only")
    if native_mpfa and (not quantized or policy.mode != LowBitMode.QK4V8_MPFA):
        raise ValueError("native MpFA requires quantized qk4v8_mpfa mode")
    batch, nq, heads, dim = query.shape
    nk, kvheads = key.shape[1:3]
    if sink is not None and (sink.ndim != 2 or sink.shape[1] != heads or sink.device != query.device
                             or bool((torch.isnan(sink) | torch.isposinf(sink)).any())):
        raise ValueError("sink must be [sink_tokens, query_heads] with finite or -inf logits")
    sink_count = 0 if sink is None else sink.shape[0]
    if policy.mode == LowBitMode.NVFP4_VSQA:
        validate_vsqa_request(query, key, value, policy.vsqa, attn_mask=attn_mask, sink=sink,
                              softcap=softcap, causal=causal, window=window)
        if policy.vsqa.sparsity > 0:
            return _sparse_vsqa_reference(query, key, value, policy=policy, quantized=quantized)
    if native_mpfa:
        if value.shape[-1] == 0:
            raise ValueError("native MpFA requires a nonempty value dimension")
        return _native_mpfa_attention_tiled(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window,
        )
    if batch * heads * nq * (nk + sink_count) > policy.max_score_elements:
        raise ValueError("low-bit attention reference score budget exceeded")
    q = query.float().transpose(1, 2)
    k = key.float().transpose(1, 2).repeat_interleave(heads // kvheads, 1)
    v = value.float().transpose(1, 2).repeat_interleave(heads // kvheads, 1)
    bias = None
    if quantized and policy.mode == LowBitMode.NVFP4_VSQA:
        qscore, kscore, bias = _zen_inputs(q, k)
        v = _nvfp4(v)
    elif quantized and policy.mode == LowBitMode.QK4V8_MPFA:
        qmean, kmean = q.mean(-2, keepdim=True), k.mean(-2, keepdim=True)
        qc, kc = q - qmean, k - kmean
        qscore, kscore = _nvfp4(qc), _nvfp4(kc)
        bias = (qmean @ kc.transpose(-1, -2) + q @ kmean.transpose(-1, -2)) / math.sqrt(dim)
        value_scale = v.abs().amax(dim=(-2, -1), keepdim=True) / 448
        v = _quant_e4m3(v, value_scale)
    else:
        qscore, kscore = q, k
    scores = _logits(qscore, kscore, original_dim=dim, attn_mask=attn_mask, permutation=None,
                     causal=causal, window=window, softcap=softcap, score_bias=bias)
    if sink_count:
        extra = sink.float().T.view(1, heads, 1, -1).expand(batch, -1, nq, -1)
        scores = torch.cat((scores, extra), dim=-1)
        v = F.pad(v, (0, 0, 0, sink_count))
    shape = (*scores.shape[:-1], 1)
    state = OnlineAttentionState(scores.new_full(shape, -torch.inf), scores.new_zeros(shape),
                                 scores.new_zeros((*scores.shape[:-1], v.shape[-1])))
    probability = "exact" if not quantized else ("efq" if policy.mode == LowBitMode.NVFP4_VSQA else "fp8")
    for start in range(0, scores.shape[-1], policy.value_block_size):
        stop = min(start + policy.value_block_size, scores.shape[-1])
        state = online_attention_update(state, scores[..., start:stop], v[..., start:stop, :],
                                        probability=probability)
    output = state.numerator / torch.where(state.denominator > 0, state.denominator,
                                            torch.ones_like(state.denominator))
    return output.transpose(1, 2).to(query.dtype)


def nvfp4_attention_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                              policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
                              sink: torch.Tensor | None = None, softcap: float = 0.0,
                              causal: bool = False, window: tuple[int, int] | None = None,
                              quantized: bool = True) -> torch.Tensor:
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _nvfp4_attention_reference_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, quantized=quantized,
        )


def native_mpfa_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                          policy: LowBitAttentionPolicy, attn_mask: torch.Tensor | None = None,
                          sink: torch.Tensor | None = None, softcap: float = 0.0,
                          causal: bool = False, window: tuple[int, int] | None = None) -> torch.Tensor:
    """Use native NVFP4 QK and E4M3 PV in the bounded MpFA recurrence."""
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _nvfp4_attention_reference_impl(
            query, key, value, policy=policy, attn_mask=attn_mask, sink=sink,
            softcap=softcap, causal=causal, window=window, native_mpfa=True,
        )


@dataclass(frozen=True)
class VSQATrainingPolicy:
    """Bounded reference curriculum; step counts are committed optimizer updates."""

    cube: tuple[int, int, int]
    sparsity: float
    quant_start_step: int
    sparse_start_step: int
    max_score_elements: int

    def __post_init__(self) -> None:
        if len(self.cube) != 3 or any(type(x) is not int or x < 1 for x in self.cube):
            raise ValueError("VSQA training cube must contain three positive integers")
        if not math.isfinite(self.sparsity) or not 0 < self.sparsity < 1:
            raise ValueError("VSQA training sparsity must be in (0, 1)")
        if (type(self.quant_start_step) is not int or type(self.sparse_start_step) is not int
                or not 0 <= self.quant_start_step <= self.sparse_start_step):
            raise ValueError("VSQA stage steps must satisfy 0 <= quant <= sparse")
        if type(self.max_score_elements) is not int or self.max_score_elements < 1:
            raise ValueError("VSQA score element limit must be positive")

    def stage(self, step: int) -> str:
        if type(step) is not int or step < 0:
            raise ValueError("VSQA step must be a nonnegative integer")
        if step < self.quant_start_step:
            return "dense"
        return "quantized" if step < self.sparse_start_step else "sparse_quantized"


@dataclass(frozen=True)
class VSQATrainingContext:
    policy: VSQATrainingPolicy
    grid: tuple[int, int, int]
    stage: str
    packed_lengths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if len(self.grid) != 3 or any(type(x) is not int or x < 1 for x in self.grid):
            raise ValueError("VSQA training grid must contain three positive integers")
        if self.stage not in {"dense", "quantized", "sparse_quantized"}:
            raise ValueError("unsupported VSQA training stage")
        if any(type(x) is not int or x < math.prod(self.grid) for x in self.packed_lengths):
            raise ValueError("VSQA packed segments must contain the complete video grid")


@dataclass(frozen=True)
class VSQAInferenceContext:
    """Fixed video grid and the validated checkpoint policy for one forward."""

    policy: VSQATrainingPolicy
    grid: tuple[int, int, int]
    lineage: str

    def __post_init__(self) -> None:
        if not isinstance(self.policy, VSQATrainingPolicy):
            raise TypeError("VSQA inference requires a validated checkpoint policy")
        if len(self.grid) != 3 or any(type(x) is not int or x < 1 for x in self.grid):
            raise ValueError("VSQA inference grid must contain three positive integers")
        if not isinstance(self.lineage, str) or not self.lineage:
            raise ValueError("VSQA inference requires loaded gate lineage")


class VSQACoarseGate(torch.nn.Module):
    """Learn an input-dependent elementwise gate without sequence-sized state."""

    def __init__(self, heads: int, width: int, *, device: torch.device | None = None):
        super().__init__()
        if heads < 1 or width < 1:
            raise ValueError("VSQA gate dimensions must be positive")
        self.scale = torch.nn.Parameter(torch.zeros(heads, width, device=device))
        self.bias = torch.nn.Parameter(torch.zeros(heads, width, device=device))

    def forward(self, query: torch.Tensor) -> torch.Tensor:
        if tuple(query.shape[-2:]) != tuple(self.scale.shape):
            raise ValueError("VSQA gate dimensions do not match query heads")
        return query.float() * self.scale.float() + self.bias.float()


def vsqa_fake_nvfp4(value: torch.Tensor) -> torch.Tensor:
    """Reference NVFP4 dequantization with the identity straight-through derivative."""
    decoded = _nvfp4(value.detach())
    return value + (decoded - value).detach()


def _vsqa_training_attention_impl(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                                  context: VSQATrainingContext, gate: VSQACoarseGate,
                                  attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    """JetDiffusion-style QAT with a joint video/text attention adaptation.

    Video queries retain all valid text keys; text queries remain dense. The
    pooled coarse branch covers video cubes and is added only to video queries.
    This eager implementation materializes scores and is not a sparse kernel.
    """
    if context.stage == "dense":
        raise ValueError("dense VSQA curriculum uses the native attention path")
    if (query.ndim != 4 or query.shape != key.shape or query.shape != value.shape
            or query.device != key.device or query.device != value.device
            or not all(t.is_floating_point() for t in (query, key, value))):
        raise ValueError("VSQA training requires equal floating-point BSHD Q/K/V")
    batch, length, heads, width = query.shape
    video_tokens = math.prod(context.grid)
    if min(batch, length, heads, width) < 1 or video_tokens > length:
        raise ValueError("VSQA grid exceeds the joint token sequence")
    if batch * heads * length * length > context.policy.max_score_elements:
        raise ValueError("VSQA training reference score element limit exceeded")
    if attn_mask is not None:
        if (attn_mask.dtype != torch.bool or attn_mask.device != query.device
                or tuple(attn_mask.shape) != (batch, 1, 1, length)
                or not bool(attn_mask[..., :video_tokens].all())):
            raise ValueError("VSQA training supports only a boolean joint key padding mask")
    q, k, v = (t.float().transpose(1, 2) for t in (query, key, value))
    mask = None
    coarse = None
    if context.stage == "sparse_quantized":
        cube_count = math.prod((g + c - 1) // c for g, c in zip(context.grid, context.policy.cube))
        layout = VSQALayout(context.grid, context.policy.cube, "training", cube_count)
        ids, count = _cube_ids(layout, query.device)

        def pool(x: torch.Tensor) -> torch.Tensor:
            return torch.stack([x[..., :video_tokens, :][..., ids == i, :].mean(dim=-2)
                                for i in range(count)], dim=-2)

        qp, kp, vp = (pool(t) for t in (q, k, v))
        cube_scores = qp @ kp.transpose(-1, -2) / math.sqrt(width)
        keep = max(1, math.ceil((1.0 - context.policy.sparsity) * count))
        selected = torch.argsort(cube_scores, dim=-1, descending=True, stable=True)[..., :keep]
        cube_mask = torch.zeros_like(cube_scores, dtype=torch.bool).scatter(-1, selected, True)
        video_mask = cube_mask.index_select(-2, ids).index_select(-1, ids)
        mask = torch.ones((batch, heads, length, length), dtype=torch.bool, device=query.device)
        mask[..., :video_tokens, :video_tokens] = video_mask
        coarse = (torch.softmax(cube_scores, dim=-1) @ vp).index_select(-2, ids)
    qhat, khat, vhat = (vsqa_fake_nvfp4(t) for t in (q, k, v))
    scores = qhat @ khat.transpose(-1, -2) / math.sqrt(width)
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, -torch.inf)
    probabilities = torch.softmax(scores, dim=-1)
    output = vsqa_fake_nvfp4(probabilities) @ vhat
    if coarse is not None:
        gated = gate(query[:, :video_tokens]).transpose(1, 2) * coarse
        output = torch.cat((output[..., :video_tokens, :] + gated,
                            output[..., video_tokens:, :]), dim=-2)
    return output.transpose(1, 2).to(query.dtype)


def vsqa_training_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                            context: VSQATrainingContext, gate: VSQACoarseGate,
                            attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    with torch.autocast(device_type=query.device.type, enabled=False):
        return _vsqa_training_attention_impl(query, key, value, context=context,
                                              gate=gate, attn_mask=attn_mask)
