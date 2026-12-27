"""Memory-efficient trainable attention for MAGI-2 packed varlen self-attention.

The vendored reference path
(``mirai/vendors/magi2_preview/model/magi2_preview.py::_torch_varlen_attention_with_sink``,
derived from SandAI's Apache-2.0 MAGI-2 preview release) is exact but
materializes a dense ``[heads, Lq, Lk]`` additive mask per sample, so its
activation cost grows with the square of the packed token count. The vendored
FlashAttention-3 sink kernel avoids that but has no backward, so training falls
back to the reference path. This module supplies the third path: PyTorch
FlexAttention, which has a backward and lowers to a fused kernel when compiled.

Sink semantics reproduced here, read off the reference implementation:

* ``sinks`` is a ``[sink_token_num, num_heads_q]`` float32 parameter. Per sample
  and per head it contributes ``sum_j exp(sink[j, head])`` to the softmax
  denominator and contributes nothing to the numerator, because the reference
  appends zero-valued keys and values and adds the sink logit through the
  additive mask. The sink logit is therefore used unscaled: the ``head_dim``
  softmax scale applies to the query-key product only.
* The sinks belong to each sample's own softmax; packed samples never share a
  denominator.
* ``softcap > 0`` caps the query-key logits with ``softcap * tanh(score /
  softcap)`` before the softmax while the sink logits stay uncapped. The
  released preview configuration disables it with ``attn_softcap = -1.0``.
* q/k RMS normalization and rotary embedding happen in ``Attention.forward``
  before this call, so the kernel sees post-RoPE tensors.
* Queries and keys are cast to the value dtype before attention and the output
  is cast back to the query dtype, matching the reference.

Rather than adding a virtual key position per sink, this path computes sinkless
attention with its log-sum-exp and rescales the result by
``sigmoid(lse - logsumexp(sinks))``. That is algebraically the same softmax --
the numerator is unchanged because sink values are zero and the denominator
gains exactly ``sum_j exp(sink_j)`` -- while keeping ``score_mod`` free of
captured parameters and keeping the sink gradient in plain autograd.

Tensor semantics: ``q`` is ``[1, tokens, heads_q, head_dim]`` and ``k``/``v``
are ``[1, tokens, heads_kv, head_dim]``, packed across samples and delimited by
``cu_seqlens``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable

import torch

if TYPE_CHECKING:
    from .tiled_attention import Magi2TiledAttentionBackend

from mirai.core.models.attention_backends import (
    VSQA_BACKENDS,
    attention_backend_status,
    flash4_varlen_with_lse,
    flex_attention_function,
    flex_document_block_mask,
    sage2_varlen_with_lse,
)


class Magi2FlexAttentionUnsupported(ValueError):
    """Raised when the flex attention path cannot serve a MAGI-2 request."""


def validate_flex_attention_support(device: torch.device | None = None) -> None:
    """Reject the flex path before model execution when torch cannot run it."""
    probe = torch.device("cpu") if device is None else torch.device(device)
    status = attention_backend_status("flex", device=probe, varlen=True)
    if not status.available:
        raise Magi2FlexAttentionUnsupported(
            "model.attention_backend='flex' selected PyTorch FlexAttention for "
            f"MAGI-2 attention, which is unavailable: {status.reason}"
        )


def _sink_log_denominator(sink: torch.Tensor, *, heads: int) -> torch.Tensor:
    """Collapse the sink parameter to one log-denominator contribution per head."""
    if sink.ndim != 2:
        raise Magi2FlexAttentionUnsupported(
            "MAGI-2 attention sinks must be a [sink_token_num, heads] tensor; "
            f"got shape {tuple(sink.shape)}."
        )
    if int(sink.shape[1]) != int(heads):
        raise Magi2FlexAttentionUnsupported(
            f"MAGI-2 attention sinks carry {int(sink.shape[1])} heads but the "
            f"query tensor carries {int(heads)}."
        )
    return torch.logsumexp(sink.float(), dim=0)


@lru_cache(maxsize=16)
def _document_block_mask(
    query_offsets: tuple[int, ...],
    key_offsets: tuple[int, ...],
    query_tokens: int,
    key_tokens: int,
    device: torch.device,
    compile_mask: bool,
    stream: torch.cuda.Stream | None,
) -> Any:
    for offsets, tokens in ((query_offsets, query_tokens), (key_offsets, key_tokens)):
        if len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != tokens:
            raise ValueError(
                "Packed cumulative sequence lengths must start at 0 and end at the token count."
            )
        if any(left > right for left, right in zip(offsets, offsets[1:])):
            raise ValueError("Packed cumulative sequence lengths must be nondecreasing.")
    if len(query_offsets) == len(key_offsets) == 2:
        return None

    # Match the producing stream on cache hits, and share across grad modes.
    with torch.inference_mode(False):
        return flex_document_block_mask(
            torch.tensor(query_offsets, dtype=torch.int64, device=device),
            torch.tensor(key_offsets, dtype=torch.int64, device=device),
            query_tokens=query_tokens,
            key_tokens=key_tokens,
            device=device,
            compile_mask=compile_mask,
        )


def _packed_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise Magi2FlexAttentionUnsupported(
            "MAGI-2 flex attention expects packed [tokens, heads, head_dim] "
            "query, key, and value tensors."
        )
    if k.shape[:2] != v.shape[:2] or k.shape[2] != v.shape[2]:
        raise Magi2FlexAttentionUnsupported(
            "MAGI-2 flex attention key and value tensors must share shape."
        )
    return q, k, v


def _softcap_score_mod(softcap: float) -> Callable[..., torch.Tensor] | None:
    if not float(softcap) > 0:
        return None
    cap = float(softcap)

    def score_mod(
        score: torch.Tensor,
        batch: torch.Tensor,
        head: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
    ) -> torch.Tensor:
        return cap * torch.tanh(score / cap)

    return score_mod


def _apply_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_dtype: torch.dtype,
    sink_logits: torch.Tensor | None,
    block_mask: Any,
    score_mod: Callable[..., torch.Tensor] | None,
    flex: Callable[..., Any],
) -> torch.Tensor:
    query = q.to(v.dtype).transpose(0, 1).unsqueeze(0)
    key = k.to(v.dtype).transpose(0, 1).unsqueeze(0)
    value = v.transpose(0, 1).unsqueeze(0)

    attended, log_sum_exp = flex(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        enable_gqa=int(query.shape[1]) != int(key.shape[1]),
        return_lse=True,
    )

    if sink_logits is not None:
        scale = torch.sigmoid(log_sum_exp.float() - sink_logits.view(1, -1, 1))
        attended = attended.float() * scale.unsqueeze(-1)

    return attended.squeeze(0).transpose(0, 1).to(query_dtype)


def _host_offsets(cu: torch.Tensor, tokens: int, cached: tuple[int, ...] | None) -> tuple[int, ...]:
    if cu.ndim != 1:
        raise ValueError("Packed cumulative sequence lengths must be one-dimensional.")
    if cached is None and cu.numel() == 2:
        valid = (cu[0] == 0) & (cu[1] == tokens)
        message = "Packed cumulative sequence lengths must start at 0 and end at the token count."
        if cu.is_cuda:
            torch._assert_async(valid, message)
        elif not bool(valid):
            raise ValueError(message)
        return (0, tokens)
    offsets = cached if cached is not None else tuple(cu.to(dtype=torch.int64).tolist())
    if len(offsets) != cu.numel() or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != tokens:
        raise ValueError("Packed cumulative sequence lengths must start at 0 and end at the token count.")
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("Packed cumulative sequence lengths must be nondecreasing.")
    return offsets


def flex_varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q_offsets: tuple[int, ...] | None = None,
    k_offsets: tuple[int, ...] | None = None,
    softcap: float,
    sink: torch.Tensor | None,
    compile_kernel: bool | None = None,
    compile_block_mask: bool | None = None,
) -> torch.Tensor:
    """FlexAttention equivalent of ``_torch_varlen_attention_with_sink``."""
    query_dtype = q.dtype
    q, k, v = _packed_qkv(q, k, v)
    sink_logits = (
        _sink_log_denominator(sink, heads=int(q.shape[1]))
        if sink is not None and int(sink.numel()) > 0 else None
    )
    device = q.device
    if compile_kernel is None:
        compile_kernel = device.type == "cuda"
    if compile_block_mask is None:
        compile_block_mask = device.type == "cuda"

    query_offsets = _host_offsets(cu_seqlens_q, q.shape[0], q_offsets)
    key_offsets = _host_offsets(cu_seqlens_k, k.shape[0], k_offsets)
    block_mask = _document_block_mask(
        query_offsets,
        key_offsets,
        int(q.shape[0]),
        int(k.shape[0]),
        device,
        bool(compile_block_mask),
        torch.cuda.current_stream(device) if device.type == "cuda" else None,
    )

    return _apply_flex_attention(
        q,
        k,
        v,
        query_dtype=query_dtype,
        sink_logits=sink_logits,
        block_mask=block_mask,
        score_mod=_softcap_score_mod(softcap),
        flex=flex_attention_function(compiled=bool(compile_kernel)),
    )


@dataclass(frozen=True)
class _FlexTensorSpec:
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    requires_grad: bool
    inference: bool
    conjugate: bool
    negative: bool

    @classmethod
    def of(cls, tensor: torch.Tensor) -> _FlexTensorSpec:
        if tensor.layout != torch.strided:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention requires strided tensors.")
        return cls(
            tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device,
            tensor.requires_grad, tensor.is_inference(), tensor.is_conj(), tensor.is_neg(),
        )


@dataclass(frozen=True)
class _FlexExecutionContext:
    grad_enabled: bool
    inference_enabled: bool
    autocast_enabled: bool
    autocast_dtype: torch.dtype
    autocast_cache_enabled: bool
    matmul_precision: str
    deterministic: bool
    deterministic_warn_only: bool

    @classmethod
    def current(cls, device_type: str) -> _FlexExecutionContext:
        return cls(
            torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
            torch.is_autocast_enabled(device_type), torch.get_autocast_dtype(device_type),
            torch.is_autocast_cache_enabled(), torch.get_float32_matmul_precision(),
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )


@dataclass(frozen=True)
class PreparedMagi2FlexAttention:
    """Fixed-layout callable prepared outside CUDA graph capture.

    Call on the preparation stream with the same tensor metadata and execution
    context. Tensor values may change. The block mask, score modifier and
    warmed FlexAttention entry point are retained by the callable.
    """

    _query_spec: _FlexTensorSpec
    _key_spec: _FlexTensorSpec
    _value_spec: _FlexTensorSpec
    _sink_spec: _FlexTensorSpec | None
    _context: _FlexExecutionContext
    _stream: torch.cuda.Stream | None
    _block_mask: Any
    _score_mod: Callable[..., torch.Tensor] | None
    _flex: Callable[..., Any]

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, sink: torch.Tensor | None
    ) -> torch.Tensor:
        specs = tuple(_FlexTensorSpec.of(tensor) for tensor in (q, k, v))
        sink_spec = _FlexTensorSpec.of(sink) if sink is not None else None
        if specs != (self._query_spec, self._key_spec, self._value_spec) or sink_spec != self._sink_spec:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention tensor metadata changed.")
        if _FlexExecutionContext.current(q.device.type) != self._context:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention execution context changed.")
        if self._stream is not None and torch.cuda.current_stream(q.device) != self._stream:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention requires its preparation stream.")
        query_dtype = q.dtype
        q, k, v = _packed_qkv(q, k, v)
        sink_logits = (
            _sink_log_denominator(sink, heads=int(q.shape[1]))
            if sink is not None and int(sink.numel()) > 0 else None
        )
        return _apply_flex_attention(
            q, k, v, query_dtype=query_dtype, sink_logits=sink_logits,
            block_mask=self._block_mask, score_mod=self._score_mod, flex=self._flex,
        )


def prepare_magi2_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_offsets: tuple[int, ...],
    key_offsets: tuple[int, ...],
    softcap: float,
    sink: torch.Tensor | None,
    compile_kernel: bool | None = None,
    compile_block_mask: bool | None = None,
) -> PreparedMagi2FlexAttention:
    """Build and warm a fixed packed layout from host offsets and example tensors.

    Preparation may synchronize or compile and must happen before capture.
    Later calls consume no offset tensors and never construct a block mask.
    """
    if any(type(offsets) is not tuple or any(type(value) is not int for value in offsets)
           for offsets in (query_offsets, key_offsets)):
        raise ValueError("Prepared MAGI-2 attention requires host integer offset tuples.")
    if len(query_offsets) != len(key_offsets):
        raise ValueError("Prepared MAGI-2 query and key layouts must have the same number of documents.")
    packed_q, packed_k, _ = _packed_qkv(q, k, v)
    if (q.device.type not in {"cpu", "cuda"} or q.device != k.device or q.device != v.device
            or packed_q.shape[-1] != packed_k.shape[-1]
            or not packed_q.shape[0] or not packed_k.shape[0]
            or not packed_q.shape[1] or not packed_k.shape[1]
            or packed_q.shape[1] % packed_k.shape[1]):
        raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention has incompatible Q/K/V metadata.")
    if sink is not None and sink.numel() > 0:
        if sink.device != q.device:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention sink must share the query device.")
        if sink.ndim != 2 or sink.shape[1] != packed_q.shape[1]:
            raise Magi2FlexAttentionUnsupported("Prepared MAGI-2 attention sink does not match query heads.")
    stream = torch.cuda.current_stream(q.device) if q.device.type == "cuda" else None
    if stream is not None:
        with torch.cuda.device(q.device):
            if torch.cuda.is_current_stream_capturing():
                raise Magi2FlexAttentionUnsupported("Prepare MAGI-2 attention before CUDA graph capture.")
    if compile_kernel is None:
        compile_kernel = q.device.type == "cuda"
    if compile_block_mask is None:
        compile_block_mask = q.device.type == "cuda"
    block_mask = _document_block_mask(
        query_offsets, key_offsets, int(packed_q.shape[0]), int(packed_k.shape[0]),
        q.device, bool(compile_block_mask), stream,
    )
    prepared = PreparedMagi2FlexAttention(
        _FlexTensorSpec.of(q), _FlexTensorSpec.of(k), _FlexTensorSpec.of(v),
        _FlexTensorSpec.of(sink) if sink is not None else None,
        _FlexExecutionContext.current(q.device.type), stream, block_mask,
        _softcap_score_mod(softcap), flex_attention_function(compiled=bool(compile_kernel)),
    )
    prepared(q, k, v, sink=sink)
    return prepared


@dataclass(frozen=True)
class Magi2FlexAttentionBackend:
    """Execution seam bound to every vendored MAGI-2 ``Attention`` module.

    ``compile_kernel`` and ``compile_block_mask`` default to the device
    decision: CUDA execution compiles, because only the compiled lowering is
    fused, while CPU execution stays eager so reference verification runs
    without an inductor toolchain.
    """

    supports_host_offsets = True
    compile_kernel: bool | None = None
    compile_block_mask: bool | None = None

    def execute(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        q_offsets: tuple[int, ...] | None = None,
        k_offsets: tuple[int, ...] | None = None,
        softcap: float,
        sink: torch.Tensor | None,
    ) -> torch.Tensor:
        return flex_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            softcap=softcap,
            sink=sink,
            q_offsets=q_offsets, k_offsets=k_offsets,
            compile_kernel=self.compile_kernel,
            compile_block_mask=self.compile_block_mask,
        )


class Magi2Flash4AttentionBackend:
    """Apply the MAGI-2 sink denominator to packed FlashAttention-4 output."""

    def execute(self, q, k, v, *, cu_seqlens_q, cu_seqlens_k, softcap, sink):
        if torch.is_grad_enabled() and any(
            tensor is not None and tensor.requires_grad for tensor in (q, k, v, sink)
        ):
            raise Magi2FlexAttentionUnsupported("MAGI-2 FlashAttention-4 is inference-only.")
        if q.ndim == 4 and k.ndim == 4 and v.ndim == 4:
            q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        if any(tensor.ndim != 3 for tensor in (q, k, v)):
            raise Magi2FlexAttentionUnsupported("MAGI-2 FlashAttention-4 requires packed Q/K/V.")
        sink_logits = (
            _sink_log_denominator(sink, heads=q.shape[1])
            if sink is not None and sink.numel() else None
        )
        output, lse = flash4_varlen_with_lse(
            q.to(v.dtype), k.to(v.dtype), v,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, softcap=softcap,
        )
        if sink_logits is not None:
            output = output.float() * torch.sigmoid(lse.float() - sink_logits).unsqueeze(-1)
        return output.to(q.dtype)


class Magi2Sage2AttentionBackend:
    """Apply the MAGI-2 sink denominator to packed SageAttention-2 output."""

    supports_host_offsets = True

    def execute(self, q, k, v, *, cu_seqlens_q, cu_seqlens_k, softcap, sink, q_offsets=None, k_offsets=None):
        if torch.is_grad_enabled():
            raise Magi2FlexAttentionUnsupported("MAGI-2 SageAttention-2 is inference-only.")
        if float(softcap) > 0.0:
            raise Magi2FlexAttentionUnsupported(
                "MAGI-2 SageAttention-2 does not support positive attention softcap."
            )
        query_dtype = q.dtype
        if q.ndim == 4 and k.ndim == 4 and v.ndim == 4:
            q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        if any(tensor.ndim != 3 for tensor in (q, k, v)):
            raise Magi2FlexAttentionUnsupported("MAGI-2 SageAttention-2 requires packed Q/K/V.")
        sink_logits = (
            _sink_log_denominator(sink, heads=int(q.shape[1]))
            if sink is not None and sink.numel() else None
        )
        output, lse = sage2_varlen_with_lse(
            q.to(v.dtype), k.to(v.dtype), v,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            host_offsets_q=q_offsets, host_offsets_k=k_offsets,
        )
        if sink_logits is not None:
            output = output.float() * torch.sigmoid(lse.float() - sink_logits.view(1, -1)).unsqueeze(-1)
        return output.to(query_dtype)


@dataclass(frozen=True)
class Magi2LowBitAttentionBackend:
    supports_host_offsets = True
    name: str

    def execute(self, q, k, v, *, cu_seqlens_q, cu_seqlens_k, softcap, sink, q_offsets=None, k_offsets=None):
        from mirai.core.models.attention_backends import _lowbit_policy
        from mirai.core.models.lowbit_dit_attention import lowbit_varlen_attention

        query_dtype = q.dtype
        if q.ndim == 4 and k.ndim == 4 and v.ndim == 4:
            q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        if any(t.ndim != 3 for t in (q, k, v)):
            raise Magi2FlexAttentionUnsupported("MAGI-2 low-bit attention requires packed Q/K/V.")
        qs = _host_offsets(cu_seqlens_q, q.shape[0], q_offsets)
        ks = _host_offsets(cu_seqlens_k, k.shape[0], k_offsets)
        output = lowbit_varlen_attention(
            q.to(v.dtype), k.to(v.dtype), v,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max(b - a for a, b in zip(qs, qs[1:])),
            max_seqlen_k=max(b - a for a, b in zip(ks, ks[1:])),
            policy=_lowbit_policy(self.name), sink=sink, softcap=softcap,
            kernel=("native_qk" if self.name == "mx_fp4_native_qk"
                    else "native_sequence_v" if self.name == "mx_fp4_sequence_v_native"
                    else "native_sequence_v_triton_pnq" if self.name == "mx_fp4_sequence_v_triton_pnq"
                    else "native_sequence_v_triton_fused" if self.name == "mx_fp4_sequence_v_triton_fused"
                    else "native_mpfa" if self.name == "qk4v8_mpfa_native"
                    else self.name.endswith("_cuda")),
        )
        return output.to(query_dtype)


def resolve_magi2_flex_attention(
    model_config: Any,
) -> (
    Magi2FlexAttentionBackend
    | Magi2Flash4AttentionBackend
    | Magi2Sage2AttentionBackend
    | Magi2LowBitAttentionBackend
    | None
):
    """Return the flex backend when ``model.attention_backend`` selects it.

    FlashAttention-4 and SageAttention-2 apply the same sink denominator in inference.
    Other values keep the vendored dispatch.
    """
    requested = str(getattr(model_config, "attention_backend", "auto")).strip().lower()
    if requested == "open_vc":
        raise Magi2FlexAttentionUnsupported(
            "MAGI-2 attention requires per-head sink logits, which Open-VC does not support."
        )
    if requested in VSQA_BACKENDS:
        raise Magi2FlexAttentionUnsupported("VSQA requires a supported fixed-length video layout and gate lineage.")
    if requested in {"vc_fp8", "mx_fp4", "mx_fp4_native_qk", "mx_fp4_sequence_v",
                     "mx_fp4_sequence_v_native", "mx_fp4_sequence_v_triton_pnq",
                     "mx_fp4_sequence_v_triton_fused", "mx_fp4_sequence_v_cuda",
                     "vc_fp8_cuda", "mx_fp4_cuda",
                     "qk4v8_mpfa", "qk4v8_mpfa_native", "qk4v8_mpfa_cuda"}:
        return Magi2LowBitAttentionBackend(requested)
    if requested == "flash4":
        return Magi2Flash4AttentionBackend()
    if requested == "sage2":
        return Magi2Sage2AttentionBackend()
    if requested != "flex":
        return None
    return Magi2FlexAttentionBackend()


def attach_flex_attention_backend(
    transformer: Any,
    backend: (
        Magi2FlexAttentionBackend
        | Magi2Flash4AttentionBackend
        | Magi2Sage2AttentionBackend
        | Magi2LowBitAttentionBackend
        | Magi2TiledAttentionBackend
        | None
    ),
) -> int:
    """Bind (or clear) the attention execution seam on every vendored module."""
    from mirai.vendors.magi2_preview.model.magi2_preview import Attention

    attached = 0
    for module in transformer.modules():
        if isinstance(module, Attention):
            module._mirai_attention_backend = backend
            attached += 1
    if backend is not None and attached == 0:
        raise Magi2FlexAttentionUnsupported(
            "The configured attention backend matched no MAGI-2 attention layer "
            "in this model."
        )
    return attached


__all__ = [
    "Magi2FlexAttentionBackend",
    "Magi2FlexAttentionUnsupported",
    "Magi2LowBitAttentionBackend",
    "Magi2Sage2AttentionBackend",
    "PreparedMagi2FlexAttention",
    "attach_flex_attention_backend",
    "flex_varlen_attention_with_sink",
    "prepare_magi2_flex_attention",
    "resolve_magi2_flex_attention",
    "validate_flex_attention_support",
]
