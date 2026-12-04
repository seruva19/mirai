"""Bounded Triton execution for block-sparse attention plans.

The caller supplies a CSR row for each original query/head pair. Keys and log
weights are shared by all query positions that name the same logical row.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import torch


_MAX_CSR_ROWS = 8_192
_MAX_CSR_MEMBERSHIPS = 1_048_576
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128, 256)
_BLOCK_KEYS = 32


@lru_cache(maxsize=1)
def _triton_kernel() -> tuple[Any, Any]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.cuda import libdevice
    except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover - optional runtime
        if exc.name == "triton" or (exc.name and exc.name.startswith("triton.")):
            raise RuntimeError("Block-sparse CSR execution requires Triton.") from exc
        raise

    @triton.jit
    def kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        output_ptr,
        query_row_ptr,
        row_offsets_ptr,
        key_indices_ptr,
        log_weights_ptr,
        mask_ptr,
        sink_ptr,
        N_QUERY: tl.constexpr,
        N_KEY: tl.constexpr,
        N_QUERY_HEADS: tl.constexpr,
        N_KV_HEADS: tl.constexpr,
        N_ROWS: tl.constexpr,
        N_NNZ: tl.constexpr,
        N_SINKS: tl.constexpr,
        D: tl.constexpr,
        Q_S0: tl.constexpr,
        Q_S1: tl.constexpr,
        Q_S2: tl.constexpr,
        K_S0: tl.constexpr,
        K_S1: tl.constexpr,
        K_S2: tl.constexpr,
        V_S0: tl.constexpr,
        V_S1: tl.constexpr,
        V_S2: tl.constexpr,
        MASK_S0: tl.constexpr,
        MASK_S1: tl.constexpr,
        MASK_S2: tl.constexpr,
        SINK_S0: tl.constexpr,
        SINK_S1: tl.constexpr,
        MASK_NDIM: tl.constexpr,
        MASK_HEADS: tl.constexpr,
        MASK_IS_BOOL: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_SINKS: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        SCALE: tl.constexpr,
        SOFTCAP: tl.constexpr,
        SOFTCAP_INV: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        query_index = tl.program_id(0)
        query_head = tl.program_id(1)
        dims = tl.arange(0, BLOCK_D)
        query_index_64 = query_index.to(tl.int64)
        query_head_64 = query_head.to(tl.int64)
        dims_64 = dims.to(tl.int64)

        q = tl.load(
            query_ptr + query_index_64 * Q_S0 + query_head_64 * Q_S1 + dims_64 * Q_S2,
            mask=dims < D,
            other=0.0,
        ).to(tl.float32)

        row_id = tl.load(
            query_row_ptr + query_index_64 * N_QUERY_HEADS + query_head_64
        ).to(tl.int32)
        row_valid = (row_id >= 0) & (row_id < N_ROWS)
        safe_row = tl.minimum(tl.maximum(row_id, 0), N_ROWS - 1)
        row_start = tl.load(row_offsets_ptr + safe_row, mask=row_valid, other=0).to(tl.int32)
        row_end = tl.load(row_offsets_ptr + safe_row + 1, mask=row_valid, other=0).to(tl.int32)
        segment_valid = row_valid & (row_start >= 0) & (row_end >= row_start) & (row_end <= N_NNZ)

        kv_head = query_head // (N_QUERY_HEADS // N_KV_HEADS)
        running_max = tl.full((), -float("inf"), tl.float32)
        running_sum = tl.full((), 0.0, tl.float32)
        running_value = tl.full((BLOCK_D,), 0.0, tl.float32)

        key_start = row_start
        while segment_valid & (key_start < row_end):
            positions = key_start + tl.arange(0, BLOCK_K)
            position_valid = positions < row_end
            key_index = tl.load(key_indices_ptr + positions, mask=position_valid, other=-1).to(tl.int32)
            key_valid = position_valid & (key_index >= 0) & (key_index < N_KEY)
            safe_key_index = tl.minimum(tl.maximum(key_index, 0), N_KEY - 1)
            safe_key_index_64 = safe_key_index.to(tl.int64)
            key_offsets = (
                safe_key_index_64[:, None] * K_S0
                + kv_head.to(tl.int64) * K_S1
                + dims_64[None, :] * K_S2
            )
            key_vectors = tl.load(
                key_ptr + key_offsets,
                mask=key_valid[:, None] & (dims[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(key_vectors * q[None, :], axis=1) * SCALE
            if SOFTCAP > 0.0:
                scores = SOFTCAP * libdevice.tanh(scores * SOFTCAP_INV)

            log_weight = tl.load(log_weights_ptr + positions, mask=key_valid, other=0.0).to(tl.float32)
            scores = scores + log_weight

            if HAS_MASK:
                if MASK_NDIM == 2:
                    mask_offsets = query_index_64 * MASK_S0 + safe_key_index_64 * MASK_S1
                else:
                    mask_head = tl.where(MASK_HEADS == 1, 0, query_head_64)
                    mask_offsets = (
                        mask_head * MASK_S0 + query_index_64 * MASK_S1 + safe_key_index_64 * MASK_S2
                    )
                mask_values = tl.load(
                    mask_ptr + mask_offsets,
                    mask=key_valid,
                    other=0,
                )
                if MASK_IS_BOOL:
                    scores = tl.where(mask_values, scores, -float("inf"))
                else:
                    scores = scores + mask_values.to(tl.float32)

            if IS_CAUSAL:
                scores = tl.where(safe_key_index <= query_index, scores, -float("inf"))
            scores = tl.where(key_valid, scores, -float("inf"))

            block_max = tl.max(scores, axis=0)
            next_max = tl.maximum(running_max, block_max)
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            old_scale = tl.exp(running_max - safe_max)
            probabilities = tl.exp(scores - safe_max)
            probabilities = tl.where(key_valid, probabilities, 0.0)

            value_offsets = (
                safe_key_index_64[:, None] * V_S0
                + kv_head.to(tl.int64) * V_S1
                + dims_64[None, :] * V_S2
            )
            value_vectors = tl.load(
                value_ptr + value_offsets,
                mask=key_valid[:, None] & (dims[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            running_value = (
                running_value * old_scale
                + tl.sum(probabilities[:, None] * value_vectors, axis=0)
            )
            running_sum = old_scale * running_sum + tl.sum(probabilities, axis=0)
            running_max = next_max
            key_start += BLOCK_K

        if HAS_SINKS:
            sink_start = 0
            while sink_start < N_SINKS:
                sink_indices = sink_start + tl.arange(0, BLOCK_K)
                sink_valid = sink_indices < N_SINKS
                sink_indices_64 = sink_indices.to(tl.int64)
                sink_scores = tl.load(
                    sink_ptr + sink_indices_64 * SINK_S0 + query_head_64 * SINK_S1,
                    mask=sink_valid,
                    other=-float("inf"),
                ).to(tl.float32)
                sink_max = tl.max(sink_scores, axis=0)
                next_max = tl.maximum(running_max, sink_max)
                safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
                old_scale = tl.exp(running_max - safe_max)
                sink_probabilities = tl.exp(sink_scores - safe_max)
                sink_probabilities = tl.where(sink_valid, sink_probabilities, 0.0)
                running_value = running_value * old_scale
                running_sum = old_scale * running_sum + tl.sum(sink_probabilities, axis=0)
                running_max = next_max
                sink_start += BLOCK_K

        has_denominator = running_sum != 0.0
        safe_denominator = tl.where(has_denominator, running_sum, 1.0)
        output = tl.where(has_denominator, running_value / safe_denominator, 0.0)
        output_offsets = (query_index_64 * N_QUERY_HEADS + query_head_64) * D + dims_64
        tl.store(output_ptr + output_offsets, output, mask=dims < D)

    return triton, kernel


def _validate_csr_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_row: torch.Tensor,
    row_offsets: torch.Tensor,
    key_indices: torch.Tensor,
    log_weights: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    sink_logits: torch.Tensor | None,
    softcap: float,
    scale: float | None,
) -> tuple[int, int, int, int, int, int]:
    if (query.ndim != 3 or key.ndim != 3 or value.ndim != 3
            or query.shape[0] < 1 or key.shape[0] < 1):
        raise ValueError("Block-sparse CSR attention requires nonempty packed THD Q/K/V tensors.")
    tokens, query_heads, dimension = query.shape
    key_tokens, kv_heads, key_dimension = key.shape
    if (key_tokens != tokens or value.shape != key.shape
            or query.device != key.device or value.device != key.device
            or query.dtype != key.dtype or value.dtype != key.dtype
            or query.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or dimension != key_dimension or dimension not in _SUPPORTED_HEAD_DIMS
            or query_heads < 1 or query_heads > 65_535 or kv_heads < 1 or query_heads % kv_heads):
        raise ValueError("Block-sparse CSR attention received unsupported Q/K/V geometry or dtype.")
    if query.device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Block-sparse CSR attention requires a CUDA device.")
    try:
        capability = torch.cuda.get_device_capability(query.device)
    except Exception as exc:  # pragma: no cover - device runtime failure
        raise ValueError("Block-sparse CSR attention could not determine CUDA capability.") from exc
    if capability < (8, 0):
        raise ValueError("Block-sparse CSR attention requires CUDA SM80 or newer.")
    if query_heads * tokens > _MAX_CSR_MEMBERSHIPS:
        raise ValueError("Block-sparse CSR attention exceeds its bounded query/head capacity.")

    if (query_row.shape != (tokens, query_heads) or query_row.dtype != torch.int32
            or row_offsets.ndim != 1 or row_offsets.dtype != torch.int32
            or key_indices.ndim != 1 or key_indices.dtype != torch.int32
            or log_weights.ndim != 1 or log_weights.dtype != torch.float32
            or query_row.device != query.device or row_offsets.device != query.device
            or key_indices.device != query.device or log_weights.device != query.device
            or not query_row.is_contiguous() or not row_offsets.is_contiguous()
            or not key_indices.is_contiguous() or not log_weights.is_contiguous()):
        raise ValueError("Block-sparse CSR metadata must be contiguous, device-local int32/fp32 tensors.")
    rows = row_offsets.numel() - 1
    nnz = key_indices.numel()
    if (rows < 1 or rows > _MAX_CSR_ROWS or nnz < 1 or nnz > _MAX_CSR_MEMBERSHIPS
            or log_weights.numel() != nnz or rows > nnz):
        raise ValueError("Block-sparse CSR metadata exceeds its bounded row or membership capacity.")

    # Validate raw indices and offsets before the kernel can form any unmasked
    # pointer into the CSR arrays or Q/K/V tensors.
    if (int(row_offsets[0].item()) != 0 or int(row_offsets[-1].item()) != nnz
            or not bool((row_offsets[1:] > row_offsets[:-1]).all().item())):
        raise ValueError("Block-sparse CSR offsets must delimit nonempty in-range rows.")
    if (int(query_row.min().item()) < 0 or int(query_row.max().item()) >= rows):
        raise ValueError("Block-sparse CSR query/head map contains an invalid row id.")
    if (int(key_indices.min().item()) < 0 or int(key_indices.max().item()) >= key_tokens):
        raise ValueError("Block-sparse CSR key indices are outside the key sequence.")
    weight_min, weight_max = torch.aminmax(log_weights)
    weight_min_value, weight_max_value = float(weight_min.item()), float(weight_max.item())
    if (not math.isfinite(weight_min_value) or not math.isfinite(weight_max_value)):
        raise ValueError("Block-sparse CSR log weights must be finite.")

    if type(is_causal) is not bool or not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError("Block-sparse CSR attention received invalid causal or softcap settings.")
    if scale is not None and not math.isfinite(scale):
        raise ValueError("Block-sparse CSR attention scale must be finite.")
    if attn_mask is not None:
        if (attn_mask.device != query.device or attn_mask.ndim not in (2, 3)
                or attn_mask.shape[-2:] != (tokens, key_tokens)
                or attn_mask.ndim == 3 and attn_mask.shape[0] not in (1, query_heads)
                or attn_mask.dtype != torch.bool and not attn_mask.is_floating_point()):
            raise ValueError("Attention mask must be bool or additive [tokens, keys] or [heads, tokens, keys].")
        if attn_mask.is_floating_point():
            mask_max = float(attn_mask.amax().item())
            if math.isnan(mask_max) or mask_max == math.inf:
                raise ValueError("Additive attention masks cannot contain NaN or positive infinity.")
    if sink_logits is not None:
        if (sink_logits.ndim != 2 or sink_logits.shape[1] != query_heads
                or sink_logits.device != query.device or not sink_logits.is_floating_point()
                or sink_logits.shape[0] > _MAX_CSR_MEMBERSHIPS):
            raise ValueError("Sink logits must have shape [sinks, query_heads] on the attention device.")
        if sink_logits.numel():
            sink_max = float(sink_logits.amax().item())
            if math.isnan(sink_max) or sink_max == math.inf:
                raise ValueError("Sink logits cannot contain NaN or positive infinity.")
    if torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad
        for tensor in (query, key, value, log_weights, attn_mask, sink_logits)
    ):
        raise ValueError("Block-sparse CSR Triton execution supports inference without gradients only.")
    for tensor in (query, key, value):
        tensor_min, tensor_max = torch.aminmax(tensor)
        min_value, max_value = float(tensor_min.item()), float(tensor_max.item())
        if (not math.isfinite(min_value) or not math.isfinite(max_value)):
            raise ValueError("Block-sparse CSR Triton execution requires finite Q/K/V tensors.")

    return tokens, key_tokens, query_heads, kv_heads, dimension, rows


def bsa_csr_triton_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_row: torch.Tensor,
    row_offsets: torch.Tensor,
    key_indices: torch.Tensor,
    log_weights: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    sink_logits: torch.Tensor | None = None,
    softcap: float = 0.0,
    scale: float | None = None,
) -> torch.Tensor:
    """Run one bounded CSR attention row for each original query/head pair.

    ``query_row[t, h]`` selects one row in ``row_offsets``. Each row owns the
    key indices and log weights in its half-open CSR interval. Mask tensors are
    indexed with their original strides and are never expanded or copied.
    """
    tokens, key_tokens, query_heads, kv_heads, dimension, rows = _validate_csr_inputs(
        query,
        key,
        value,
        query_row,
        row_offsets,
        key_indices,
        log_weights,
        attn_mask=attn_mask,
        is_causal=is_causal,
        sink_logits=sink_logits,
        softcap=softcap,
        scale=scale,
    )
    triton, kernel = _triton_kernel()
    output = torch.empty((tokens, query_heads, dimension), dtype=query.dtype, device=query.device)
    mask = attn_mask if attn_mask is not None else query
    sinks = sink_logits if sink_logits is not None else query
    mask_strides = attn_mask.stride() if attn_mask is not None else (0, 0, 0)
    sink_stride_0 = sink_logits.stride(0) if sink_logits is not None else 0
    sink_stride_1 = sink_logits.stride(1) if sink_logits is not None else 0
    effective_scale = float(scale) if scale is not None else dimension ** -0.5

    kernel[(tokens, query_heads)](
        query,
        key,
        value,
        output,
        query_row,
        row_offsets,
        key_indices,
        log_weights,
        mask,
        sinks,
        N_QUERY=tokens,
        N_KEY=key_tokens,
        N_QUERY_HEADS=query_heads,
        N_KV_HEADS=kv_heads,
        N_ROWS=rows,
        N_NNZ=key_indices.numel(),
        N_SINKS=0 if sink_logits is None else sink_logits.shape[0],
        D=dimension,
        Q_S0=query.stride(0),
        Q_S1=query.stride(1),
        Q_S2=query.stride(2),
        K_S0=key.stride(0),
        K_S1=key.stride(1),
        K_S2=key.stride(2),
        V_S0=value.stride(0),
        V_S1=value.stride(1),
        V_S2=value.stride(2),
        MASK_S0=mask_strides[0] if attn_mask is not None else 0,
        MASK_S1=mask_strides[1] if attn_mask is not None else 0,
        MASK_S2=mask_strides[2] if attn_mask is not None and attn_mask.ndim == 3 else 0,
        SINK_S0=sink_stride_0,
        SINK_S1=sink_stride_1,
        MASK_NDIM=0 if attn_mask is None else attn_mask.ndim,
        MASK_HEADS=0 if attn_mask is None or attn_mask.ndim == 2 else attn_mask.shape[0],
        MASK_IS_BOOL=attn_mask is not None and attn_mask.dtype == torch.bool,
        HAS_MASK=attn_mask is not None,
        HAS_SINKS=sink_logits is not None and sink_logits.shape[0] > 0,
        IS_CAUSAL=is_causal,
        SCALE=effective_scale,
        SOFTCAP=float(softcap),
        SOFTCAP_INV=1.0 / float(softcap) if softcap else 0.0,
        BLOCK_K=_BLOCK_KEYS,
        BLOCK_D=triton.next_power_of_2(dimension),
        num_warps=4,
        enable_fp_fusion=False,
    )
    output_min, output_max = torch.aminmax(output)
    if not math.isfinite(float(output_min.item())) or not math.isfinite(float(output_max.item())):
        raise ValueError("Block-sparse CSR attention produced a non-finite softmax result.")
    return output


__all__ = ["bsa_csr_triton_attention"]
