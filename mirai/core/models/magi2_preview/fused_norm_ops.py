"""Fused inference Triton kernels for MAGI-2 mHC norm+project and QK norm+permute+RoPE."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Iterator

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


_SAVES_ENABLED: ContextVar[bool] = ContextVar("mirai_mhc_saves_enabled", default=True)
_DEAD_COTANGENT_ALIAS: ContextVar[bool] = ContextVar(
    "mirai_mhc_dead_cotangent_alias", default=False
)


def is_mhc_saves_enabled() -> bool:
    """Return True when mHC autograd ops should save backward intermediates."""
    return bool(_SAVES_ENABLED.get())


@contextmanager
def mhc_saves_enabled(enabled: bool = True) -> Iterator[None]:
    """Suppress/enable saved backward buffers (e.g. pass-1 of non-reentrant checkpoint)."""
    token = _SAVES_ENABLED.set(bool(enabled))
    try:
        yield
    finally:
        _SAVES_ENABLED.reset(token)


def is_mhc_dead_cotangent_alias() -> bool:
    """Return True when mHC hyper-connect backward may alias dead grad_output in-place."""
    return bool(_DEAD_COTANGENT_ALIAS.get())


@contextmanager
def mhc_dead_cotangent_alias(enabled: bool = True) -> Iterator[None]:
    """Enable/disable in-place reuse of dead 4-stream cotangent buffers in mHC backward."""
    token = _DEAD_COTANGENT_ALIAS.set(bool(enabled))
    try:
        yield
    finally:
        _DEAD_COTANGENT_ALIAS.reset(token)


def fused_norm_ops_enabled(tensor: torch.Tensor, *, backend: str = "triton") -> bool:
    """Return True when fused MAGI-2 inference norm kernels are permitted."""
    if os.environ.get("MIRAI_MAGI2_FUSED_NORM_OPS", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    return (
        triton is not None
        and backend in {"triton", "auto"}
        and tensor.is_cuda
        and not torch.is_grad_enabled()
    )


if triton is not None:

    @triton.jit
    def _fused_mhc_norm_project_kernel(
        X,
        W,
        PHI,
        MOD_MAP,
        OUT,
        M,
        D: tl.constexpr,
        P: tl.constexpr,
        STRIDE_XM,
        STRIDE_XD: tl.constexpr,
        STRIDE_PHID: tl.constexpr,
        STRIDE_PHIP: tl.constexpr,
        STRIDE_OM: tl.constexpr,
        STRIDE_OP: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_BIAS: tl.constexpr,
        NUM_MODALITY: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        P_PAD: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_mask = rows < M
        stride_xm = STRIDE_XM.to(tl.int64)
        if NUM_MODALITY > 1:
            raw_mods = tl.load(MOD_MAP + rows, row_mask, 0).to(tl.int64)
            mod_valid = row_mask & (raw_mods >= 0) & (raw_mods < NUM_MODALITY)
            mods = tl.where(mod_valid, raw_mods, 0)
        else:
            mods = tl.zeros((BLOCK_M,), dtype=tl.int64)
            mod_valid = row_mask

        sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            ds = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
            d_mask = ds < D
            xv = tl.load(
                X + rows[:, None] * stride_xm + ds[None, :] * STRIDE_XD,
                row_mask[:, None] & d_mask[None, :],
                0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            sum_sq += tl.sum(xv * xv, axis=1)

        inv_rms = tl.rsqrt(sum_sq / D + EPS)

        ps = tl.arange(0, P_PAD).to(tl.int64)
        p_mask = ps < P
        acc = tl.zeros((BLOCK_M, P_PAD), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            ds = d_start + tl.arange(0, BLOCK_D).to(tl.int64)
            d_mask = ds < D
            tile_mask = row_mask[:, None] & d_mask[None, :]
            xv = tl.load(
                X + rows[:, None] * stride_xm + ds[None, :] * STRIDE_XD,
                tile_mask,
                0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            wv = tl.load(
                W + mods[:, None] * D + ds[None, :],
                mod_valid[:, None] & d_mask[None, :],
                0.0,
            ).to(tl.float32)
            norm_tile = (xv * inv_rms[:, None]) * (wv + WEIGHT_BIAS)
            phi_tile = tl.load(
                PHI + ds[:, None] * STRIDE_PHID + ps[None, :] * STRIDE_PHIP,
                d_mask[:, None] & p_mask[None, :],
                0.0,
            ).to(tl.float32)
            acc = tl.dot(norm_tile, phi_tile, acc, input_precision="ieee")

        tl.store(
            OUT + rows[:, None] * STRIDE_OM + ps[None, :] * STRIDE_OP,
            acc,
            row_mask[:, None] & p_mask[None, :],
        )

    @triton.jit
    def _qk_norm_rope_head(
        IN_PTR,
        W_PTR,
        COS,
        SIN,
        OUT_PTR,
        src,
        dst,
        h,
        mod,
        IN_SM,
        IN_SH,
        SC_M,
        SS_M,
        OUT_SM,
        OUT_SH,
        M_TOKENS,
        NUM_MODALITY: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_RO: tl.constexpr,
        TAIL_DIM: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_BIAS: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        half_idx = tl.arange(0, BLOCK_HALF).to(tl.int64)
        half_mask = half_idx < HALF_RO
        hi_idx = HALF_RO + half_idx

        src_valid = (src >= 0) & (src < M_TOKENS)
        src_safe = tl.where(src_valid, src, 0)
        mod_valid = (mod >= 0) & (mod < NUM_MODALITY)
        mod_safe = tl.where(mod_valid, mod, 0)
        in_half_mask = half_mask & src_valid
        w_half_mask = half_mask & mod_valid

        in_base = IN_PTR + src_safe * IN_SM.to(tl.int64) + h * IN_SH.to(tl.int64)
        w_base = W_PTR + mod_safe * HEAD_DIM
        out_base = OUT_PTR + dst * OUT_SM.to(tl.int64) + h * OUT_SH.to(tl.int64)

        x_lo = tl.load(in_base + half_idx, in_half_mask, 0.0).to(tl.float32)
        x_hi = tl.load(in_base + hi_idx, in_half_mask, 0.0).to(tl.float32)
        sum_sq = tl.sum(x_lo * x_lo, axis=0) + tl.sum(x_hi * x_hi, axis=0)

        if TAIL_DIM > 0:
            tail_idx = tl.arange(0, BLOCK_TAIL).to(tl.int64)
            tail_mask = tail_idx < TAIL_DIM
            tail_off = 2 * HALF_RO + tail_idx
            x_tail = tl.load(in_base + tail_off, tail_mask & src_valid, 0.0).to(tl.float32)
            sum_sq = sum_sq + tl.sum(x_tail * x_tail, axis=0)

        inv_rms = tl.rsqrt(sum_sq / HEAD_DIM + EPS)

        w_lo = tl.load(w_base + half_idx, w_half_mask, 0.0).to(tl.float32)
        w_hi = tl.load(w_base + hi_idx, w_half_mask, 0.0).to(tl.float32)
        y_lo = x_lo * inv_rms * (w_lo + WEIGHT_BIAS)
        y_hi = x_hi * inv_rms * (w_hi + WEIGHT_BIAS)

        c = tl.load(COS + dst * SC_M.to(tl.int64) + half_idx, half_mask, 1.0).to(tl.float32)
        s = tl.load(SIN + dst * SS_M.to(tl.int64) + half_idx, half_mask, 0.0).to(tl.float32)
        out_lo = y_lo * c - y_hi * s
        out_hi = y_hi * c + y_lo * s

        tl.store(out_base + half_idx, out_lo, half_mask)
        tl.store(out_base + hi_idx, out_hi, half_mask)

        if TAIL_DIM > 0:
            tail_idx = tl.arange(0, BLOCK_TAIL).to(tl.int64)
            tail_mask = tail_idx < TAIL_DIM
            tail_off = 2 * HALF_RO + tail_idx
            w_tail = tl.load(w_base + tail_off, tail_mask & mod_valid, 0.0).to(tl.float32)
            out_tail = x_tail * inv_rms * (w_tail + WEIGHT_BIAS)
            tl.store(out_base + tail_off, out_tail, tail_mask)

    @triton.jit
    def _fused_qk_norm_inv_permute_rope_kernel(
        Q_IN,
        K_IN,
        QW,
        KW,
        INV_PERMUTE,
        MOD_MAP,
        COS,
        SIN,
        Q_OUT,
        K_OUT,
        M_TOKENS,
        SQ_M,
        SQ_H,
        SK_M,
        SK_H,
        SC_M,
        SS_M,
        OQ_M,
        OQ_H,
        OK_M,
        OK_H,
        H_Q: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_RO: tl.constexpr,
        TAIL_DIM: tl.constexpr,
        EPS: tl.constexpr,
        WEIGHT_BIAS: tl.constexpr,
        NUM_MODALITY: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
    ):
        dst = tl.program_id(0).to(tl.int64)
        h_global = tl.program_id(1)
        src = tl.load(INV_PERMUTE + dst).to(tl.int64)
        if NUM_MODALITY > 1:
            mod = tl.load(MOD_MAP + dst).to(tl.int64)
        else:
            mod = tl.full((), 0, tl.int64)

        if h_global < H_Q:
            _qk_norm_rope_head(
                Q_IN,
                QW,
                COS,
                SIN,
                Q_OUT,
                src,
                dst,
                h_global.to(tl.int64),
                mod,
                SQ_M,
                SQ_H,
                SC_M,
                SS_M,
                OQ_M,
                OQ_H,
                M_TOKENS,
                NUM_MODALITY,
                HEAD_DIM,
                HALF_RO,
                TAIL_DIM,
                EPS,
                WEIGHT_BIAS,
                BLOCK_HALF,
                BLOCK_TAIL,
            )
        else:
            _qk_norm_rope_head(
                K_IN,
                KW,
                COS,
                SIN,
                K_OUT,
                src,
                dst,
                (h_global - H_Q).to(tl.int64),
                mod,
                SK_M,
                SK_H,
                SC_M,
                SS_M,
                OK_M,
                OK_H,
                M_TOKENS,
                NUM_MODALITY,
                HEAD_DIM,
                HALF_RO,
                TAIL_DIM,
                EPS,
                WEIGHT_BIAS,
                BLOCK_HALF,
                BLOCK_TAIL,
            )


def fused_mhc_norm_project_chunked(
    x: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    *,
    num_modality: int,
    permuted_modality_mapping: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Streaming chunked reference for RMSNorm + projection without full [M, D] FP32 allocation."""
    m, d = x.shape
    p = phi_fused.shape[-1]
    if m == 0:
        return x.new_empty((0, p), dtype=out_dtype)
    w_table = weight.float().view(num_modality, d) + weight_bias
    phi = phi_fused.to(out_dtype)
    out = x.new_empty((m, p), dtype=out_dtype)
    for start in range(0, m, max(1, chunk_rows)):
        stop = min(m, start + max(1, chunk_rows))
        chunk = x[start:stop].float()
        inv_rms = torch.rsqrt(torch.mean(chunk * chunk, dim=-1, keepdim=True) + eps)
        if num_modality > 1:
            assert permuted_modality_mapping is not None
            mods = permuted_modality_mapping[start:stop].to(device=x.device, dtype=torch.long)
            w_rows = w_table.index_select(0, mods)
        else:
            w_rows = w_table[0].unsqueeze(0)
        normed = (chunk * inv_rms) * w_rows
        out[start:stop] = torch.matmul(normed.to(out_dtype), phi)
    return out


def fused_mhc_norm_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    *,
    num_modality: int,
    permuted_modality_mapping: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
    use_triton: bool = True,
) -> torch.Tensor:
    """Fused multi-modality RMSNorm and linear projection for mHC stream coefficients."""
    if x.ndim != 2 or phi_fused.ndim != 2 or x.shape[1] != phi_fused.shape[0]:
        raise ValueError("Expected x [M, D] and phi_fused [D, P] with matching inner dim")
    m, d = x.shape
    p = phi_fused.shape[1]
    if num_modality < 1 or weight.numel() != num_modality * d:
        raise ValueError("weight size must equal num_modality * D")
    if weight.device != x.device or phi_fused.device != x.device:
        raise ValueError("x, weight, and phi_fused must reside on the same device")
    if num_modality > 1:
        if permuted_modality_mapping is None:
            raise ValueError("permuted_modality_mapping is required when num_modality > 1")
        if permuted_modality_mapping.ndim != 1 or permuted_modality_mapping.shape[0] != m:
            raise ValueError("permuted_modality_mapping must have shape [M]")
    if m == 0:
        if torch.is_grad_enabled() and (
            x.requires_grad or weight.requires_grad or phi_fused.requires_grad
        ):
            zero_w = weight.reshape(-1)[:1].sum().to(out_dtype) * 0
            return torch.matmul(x.to(out_dtype), phi_fused.to(out_dtype)) + zero_w
        return x.new_empty((0, p), dtype=out_dtype)

    if (
        use_triton
        and triton is not None
        and x.is_cuda
        and not torch.is_grad_enabled()
        and p <= 128
        and out_dtype == torch.float32
    ):
        x_c = x if x.stride(-1) == 1 else x.contiguous()
        w_c = weight.contiguous()
        phi_c = phi_fused.contiguous()
        if num_modality > 1:
            assert permuted_modality_mapping is not None
            mod_c = permuted_modality_mapping.to(device=x.device, dtype=torch.int32).contiguous()
        else:
            mod_c = x_c  # Unused when NUM_MODALITY == 1.
        out = torch.empty((m, p), device=x.device, dtype=torch.float32)
        block_m = 16
        block_d = 256 if d >= 256 else max(16, triton.next_power_of_2(d))
        p_pad = max(16, triton.next_power_of_2(p))
        _fused_mhc_norm_project_kernel[(triton.cdiv(m, block_m),)](
            x_c,
            w_c,
            phi_c,
            mod_c,
            out,
            m,
            d,
            p,
            x_c.stride(0),
            x_c.stride(1),
            phi_c.stride(0),
            phi_c.stride(1),
            out.stride(0),
            out.stride(1),
            float(eps),
            float(weight_bias),
            int(num_modality),
            block_m,
            block_d,
            p_pad,
            num_warps=4,
            num_stages=2,
        )
        return out

    return fused_mhc_norm_project_chunked(
        x,
        weight,
        phi_fused,
        num_modality=num_modality,
        permuted_modality_mapping=permuted_modality_mapping,
        eps=eps,
        weight_bias=weight_bias,
        out_dtype=out_dtype,
    )


def fused_qk_norm_inv_permute_rope_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    modality_mapping: torch.Tensor | None,
    cos_emb: torch.Tensor,
    sin_emb: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference matching MultiModalityRMSNorm + _inv_permute + apply_rotary_emb_torch."""
    m, _, head_dim = q.shape
    half_ro = cos_emb.shape[-1]
    ro_dim = half_ro * 2
    cos_2d = cos_emb.reshape(m, half_ro).float().unsqueeze(1)
    sin_2d = sin_emb.reshape(m, half_ro).float().unsqueeze(1)
    inv_idx = inv_permute_mapping.to(device=q.device, dtype=torch.long)
    mods = (
        modality_mapping.to(device=q.device, dtype=torch.long)
        if num_modality > 1 and modality_mapping is not None
        else None
    )

    def _run_one(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        t_sel = t.index_select(0, inv_idx).float()
        inv_rms = torch.rsqrt(torch.mean(t_sel * t_sel, dim=-1, keepdim=True) + eps)
        w_table = w.float().view(num_modality, head_dim) + weight_bias
        if mods is not None:
            w_rows = w_table.index_select(0, mods).unsqueeze(1)
        else:
            w_rows = w_table[0].view(1, 1, head_dim)
        normed = (t_sel * inv_rms) * w_rows
        x_lo = normed[..., :half_ro]
        x_hi = normed[..., half_ro:ro_dim]
        rot_lo = x_lo * cos_2d - x_hi * sin_2d
        rot_hi = x_hi * cos_2d + x_lo * sin_2d
        if ro_dim < head_dim:
            out = torch.cat((rot_lo, rot_hi, normed[..., ro_dim:]), dim=-1)
        else:
            out = torch.cat((rot_lo, rot_hi), dim=-1)
        return out.to(out_dtype).unsqueeze(0)

    return _run_one(q, q_weight), _run_one(k, k_weight)


def _as_strided_2d_rope(t: torch.Tensor, m: int, half_ro: int) -> torch.Tensor:
    """View a rotary embedding tensor as [M, half_ro] without copying when stride(-1)==1."""
    if t.stride(-1) == 1:
        if t.ndim == 2 and t.shape == (m, half_ro):
            return t
        squeezed = t
        while squeezed.ndim > 2 and 1 in squeezed.shape[:-1]:
            for dim_idx in range(squeezed.ndim - 1):
                if squeezed.shape[dim_idx] == 1:
                    squeezed = squeezed.squeeze(dim_idx)
                    break
        if squeezed.ndim == 2 and squeezed.shape == (m, half_ro) and squeezed.stride(-1) == 1:
            return squeezed
    return t.reshape(m, half_ro).contiguous()


def fused_qk_norm_inv_permute_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    modality_mapping: torch.Tensor | None,
    cos_emb: torch.Tensor,
    sin_emb: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K multi-modality RMSNorm, unpermute, and non-interleaved RoPE for inference."""
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("Expected q [M, H_q, D] and k [M, H_kv, D] with matching M and D")
    m, h_q, head_dim = q.shape
    h_kv = k.shape[1]
    half_ro = cos_emb.shape[-1]
    ro_dim = half_ro * 2
    if ro_dim > head_dim or cos_emb.numel() != m * half_ro or sin_emb.numel() != m * half_ro:
        raise ValueError("Incompatible rotary embedding shape for fused QK norm+RoPE")
    if (
        num_modality < 1
        or q_weight.numel() != num_modality * head_dim
        or k_weight.numel() != num_modality * head_dim
    ):
        raise ValueError("q_weight and k_weight sizes must equal num_modality * head_dim")
    if (
        k.device != q.device
        or q_weight.device != q.device
        or k_weight.device != q.device
        or cos_emb.device != q.device
        or sin_emb.device != q.device
    ):
        raise ValueError("All fused QK norm+RoPE tensors must reside on the same device")
    if inv_permute_mapping.ndim != 1 or inv_permute_mapping.shape[0] != m:
        raise ValueError("inv_permute_mapping must have shape [M]")
    if num_modality > 1:
        if modality_mapping is None:
            raise ValueError("modality_mapping is required when num_modality > 1")
        if modality_mapping.ndim != 1 or modality_mapping.shape[0] != m:
            raise ValueError("modality_mapping must have shape [M]")
    if m == 0:
        if torch.is_grad_enabled() and (
            q.requires_grad
            or k.requires_grad
            or q_weight.requires_grad
            or k_weight.requires_grad
        ):
            return fused_qk_norm_inv_permute_rope_reference(
                q,
                k,
                q_weight,
                k_weight,
                inv_permute_mapping,
                modality_mapping,
                cos_emb,
                sin_emb,
                num_modality=num_modality,
                eps=eps,
                weight_bias=weight_bias,
                out_dtype=out_dtype,
            )
        return (
            q.new_empty((1, 0, h_q, head_dim), dtype=out_dtype),
            k.new_empty((1, 0, h_kv, head_dim), dtype=out_dtype),
        )

    if (
        use_triton
        and triton is not None
        and q.is_cuda
        and k.is_cuda
        and not torch.is_grad_enabled()
        and out_dtype == torch.float32
        and half_ro > 0
    ):
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()
        inv_c = inv_permute_mapping.to(device=q.device, dtype=torch.int64).contiguous()
        if num_modality > 1:
            assert modality_mapping is not None
            mod_c = modality_mapping.to(device=q.device, dtype=torch.int32).contiguous()
        else:
            mod_c = inv_c  # Unused when NUM_MODALITY == 1.
        cos_c = _as_strided_2d_rope(cos_emb, m, half_ro)
        sin_c = _as_strided_2d_rope(sin_emb, m, half_ro)
        q_out = torch.empty((1, m, h_q, head_dim), device=q.device, dtype=torch.float32)
        k_out = torch.empty((1, m, h_kv, head_dim), device=k.device, dtype=torch.float32)
        tail_dim = head_dim - ro_dim
        block_half = triton.next_power_of_2(half_ro)
        block_tail = triton.next_power_of_2(tail_dim) if tail_dim > 0 else 1
        num_warps = 2 if max(block_half, block_tail) <= 64 else 4
        _fused_qk_norm_inv_permute_rope_kernel[(m, h_q + h_kv)](
            q_c,
            k_c,
            qw_c,
            kw_c,
            inv_c,
            mod_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            m,
            q_c.stride(0),
            q_c.stride(1),
            k_c.stride(0),
            k_c.stride(1),
            cos_c.stride(0),
            sin_c.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(1),
            k_out.stride(2),
            h_q,
            head_dim,
            half_ro,
            tail_dim,
            float(eps),
            float(weight_bias),
            int(num_modality),
            block_half,
            block_tail,
            num_warps=num_warps,
        )
        return q_out, k_out

    return fused_qk_norm_inv_permute_rope_reference(
        q,
        k,
        q_weight,
        k_weight,
        inv_permute_mapping,
        modality_mapping,
        cos_emb,
        sin_emb,
        num_modality=num_modality,
        eps=eps,
        weight_bias=weight_bias,
        out_dtype=out_dtype,
    )


# ============================================================
# Fused mHC=4 reversible Sinkhorn-Knopp & L2-.cs ops
# ============================================================


if triton is not None:

    @triton.jit
    def _sinkhorn_knopp_affine_fwd_denoms_kernel(
        x_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        m_save_ptr,
        denoms_ptr,
        max_mask_ptr,
        scale,
        sk_eps,
        stride_xb,
        stride_xr,
        stride_xc,
        stride_ob,
        stride_or,
        stride_oc,
        stride_sb,
        stride_sr,
        stride_sc,
        stride_db,
        stride_ds,
        stride_dn,
        stride_mmb,
        stride_mmr,
        stride_mmc,
        n_batch,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        num_iters: tl.constexpr,
        block_batch: tl.constexpr,
        block_r: tl.constexpr,
        block_c: tl.constexpr,
        SAVE_DENOMS: tl.constexpr,
        SAVE_M_SEPARATE: tl.constexpr,
    ):
        batch_pid = tl.program_id(0)
        batch_offsets = batch_pid * block_batch + tl.arange(0, block_batch)
        batch_mask = batch_offsets < n_batch
        row_offsets = tl.arange(0, block_r)
        col_offsets = tl.arange(0, block_c)
        r_mask = row_offsets < n_rows
        c_mask = col_offsets < n_cols
        mask = batch_mask[:, None, None] & r_mask[None, :, None] & c_mask[None, None, :]

        x = tl.load(
            x_ptr
            + batch_offsets[:, None, None] * stride_xb
            + row_offsets[None, :, None] * stride_xr
            + col_offsets[None, None, :] * stride_xc,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        alpha = tl.load(alpha_ptr).to(tl.float32)
        bias = tl.load(
            bias_ptr + row_offsets[:, None] * stride_xr + col_offsets[None, :] * stride_xc,
            mask=r_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        h = alpha * scale * x + bias[None, :, :]
        h_max = tl.max(tl.max(tl.where(mask, h, -float("inf")), axis=2), axis=1)
        h_max = tl.where(h_max == -float("inf"), 0.0, h_max)
        if SAVE_DENOMS:
            is_max = (mask & (h == h_max[:, None, None])).to(tl.uint8)
            tl.store(
                max_mask_ptr
                + batch_offsets[:, None, None] * stride_mmb
                + row_offsets[None, :, None] * stride_mmr
                + col_offsets[None, None, :] * stride_mmc,
                is_max,
                mask=mask,
            )
        m = tl.where(mask, tl.exp(h - h_max[:, None, None]), 0.0)

        for k in range(num_iters):
            col_sum = tl.sum(m, axis=1) + sk_eps
            if SAVE_DENOMS:
                if k > 0:
                    slot_c = 2 * k - 1
                    tl.store(
                        denoms_ptr
                        + batch_offsets[:, None] * stride_db
                        + slot_c * stride_ds
                        + col_offsets[None, :] * stride_dn,
                        tl.log(tl.maximum(col_sum, 1e-38)).to(denoms_ptr.dtype.element_ty),
                        mask=batch_mask[:, None] & c_mask[None, :],
                    )
            m = tl.where(mask, m / col_sum[:, None, :], 0.0)
            row_sum = tl.sum(m, axis=2) + sk_eps
            if SAVE_DENOMS:
                slot_r = 2 * k
                tl.store(
                    denoms_ptr
                    + batch_offsets[:, None] * stride_db
                    + slot_r * stride_ds
                    + row_offsets[None, :] * stride_dn,
                    tl.log(tl.maximum(row_sum, 1e-38)).to(denoms_ptr.dtype.element_ty),
                    mask=batch_mask[:, None] & r_mask[None, :],
                )
            m = tl.where(mask, m / row_sum[:, :, None], 0.0)

        tl.store(
            out_ptr
            + batch_offsets[:, None, None] * stride_ob
            + row_offsets[None, :, None] * stride_or
            + col_offsets[None, None, :] * stride_oc,
            m.to(out_ptr.dtype.element_ty),
            mask=mask,
        )
        if SAVE_M_SEPARATE:
            tl.store(
                m_save_ptr
                + batch_offsets[:, None, None] * stride_sb
                + row_offsets[None, :, None] * stride_sr
                + col_offsets[None, None, :] * stride_sc,
                m.to(m_save_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _sinkhorn_knopp_affine_bwd_kernel(
        m_ptr,
        denoms_ptr,
        max_mask_ptr,
        grad_out_ptr,
        x_ptr,
        alpha_ptr,
        grad_x_ptr,
        partial_dalpha_ptr,
        partial_dbias_ptr,
        scale,
        sk_eps,
        stride_mb,
        stride_mr,
        stride_mc,
        stride_db,
        stride_ds,
        stride_dn,
        stride_mmb,
        stride_mmr,
        stride_mmc,
        stride_gb,
        stride_gr,
        stride_gc,
        stride_xb,
        stride_xr,
        stride_xc,
        stride_gxb,
        stride_gxr,
        stride_gxc,
        stride_pbb,
        stride_pbr,
        stride_pbc,
        n_batch,
        n_rows: tl.constexpr,
        n_cols: tl.constexpr,
        num_iters: tl.constexpr,
        block_batch: tl.constexpr,
        block_r: tl.constexpr,
        block_c: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DALPHA: tl.constexpr,
        NEED_DBIAS: tl.constexpr,
        RENORM_M: tl.constexpr,
    ):
        batch_pid = tl.program_id(0)
        batch_offsets = batch_pid * block_batch + tl.arange(0, block_batch)
        batch_mask = batch_offsets < n_batch
        row_offsets = tl.arange(0, block_r)
        col_offsets = tl.arange(0, block_c)
        r_mask = row_offsets < n_rows
        c_mask = col_offsets < n_cols
        mask = batch_mask[:, None, None] & r_mask[None, :, None] & c_mask[None, None, :]

        m = tl.load(
            m_ptr
            + batch_offsets[:, None, None] * stride_mb
            + row_offsets[None, :, None] * stride_mr
            + col_offsets[None, None, :] * stride_mc,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        g = tl.load(
            grad_out_ptr
            + batch_offsets[:, None, None] * stride_gb
            + row_offsets[None, :, None] * stride_gr
            + col_offsets[None, None, :] * stride_gc,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        p = tl.where(mask, g * m, 0.0)

        for rev_idx in range(num_iters):
            k = num_iters - 1 - rev_idx
            row_dot = tl.sum(p, axis=2)
            p = tl.where(mask, p - m * row_dot[:, :, None], 0.0)
            slot_r = 2 * k
            d_row = tl.exp(
                tl.load(
                    denoms_ptr
                    + batch_offsets[:, None] * stride_db
                    + slot_r * stride_ds
                    + row_offsets[None, :] * stride_dn,
                    mask=batch_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            )
            m = tl.where(mask, m * d_row[:, :, None], 0.0)
            if k > 0:
                slot_c = 2 * k - 1
                d_col = tl.exp(
                    tl.load(
                        denoms_ptr
                        + batch_offsets[:, None] * stride_db
                        + slot_c * stride_ds
                        + col_offsets[None, :] * stride_dn,
                        mask=batch_mask[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                )
                if RENORM_M:
                    target_col = tl.maximum(1.0 - sk_eps / tl.maximum(d_col, sk_eps), 0.0)
                    cs = tl.sum(m, axis=1)
                    m = tl.where(
                        mask & (cs[:, None, :] > 0.0),
                        m * (target_col[:, None, :] / tl.maximum(cs[:, None, :], 1e-30)),
                        m,
                    )
                col_dot = tl.sum(p, axis=1)
                p = tl.where(mask, p - m * col_dot[:, None, :], 0.0)
                m = tl.where(mask, m * d_col[:, None, :], 0.0)
                if RENORM_M:
                    slot_rp = 2 * (k - 1)
                    d_row_prev = tl.exp(
                        tl.load(
                            denoms_ptr
                            + batch_offsets[:, None] * stride_db
                            + slot_rp * stride_ds
                            + row_offsets[None, :] * stride_dn,
                            mask=batch_mask[:, None] & r_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    )
                    target_row = tl.maximum(1.0 - sk_eps / tl.maximum(d_row_prev, sk_eps), 0.0)
                    rs = tl.sum(m, axis=2)
                    m = tl.where(
                        mask & (rs[:, :, None] > 0.0),
                        m * (target_row[:, :, None] / tl.maximum(rs[:, :, None], 1e-30)),
                        m,
                    )
            else:
                col_dot = tl.sum(p, axis=1)
                p = tl.where(mask, p - m * col_dot[:, None, :], 0.0)

        max_mask = tl.load(
            max_mask_ptr
            + batch_offsets[:, None, None] * stride_mmb
            + row_offsets[None, :, None] * stride_mmr
            + col_offsets[None, None, :] * stride_mmc,
            mask=mask,
            other=0,
        ).to(tl.float32)
        max_cnt = tl.maximum(tl.sum(tl.sum(max_mask, axis=2), axis=1), 1.0)
        p_sum = tl.sum(tl.sum(p, axis=2), axis=1)
        dh = tl.where(mask, p - (max_mask / max_cnt[:, None, None]) * p_sum[:, None, None], 0.0)
        if NEED_DX:
            alpha = tl.load(alpha_ptr).to(tl.float32)
            dx = dh * (alpha * scale)
            tl.store(
                grad_x_ptr
                + batch_offsets[:, None, None] * stride_gxb
                + row_offsets[None, :, None] * stride_gxr
                + col_offsets[None, None, :] * stride_gxc,
                dx.to(grad_x_ptr.dtype.element_ty),
                mask=mask,
            )
        if NEED_DALPHA:
            x = tl.load(
                x_ptr
                + batch_offsets[:, None, None] * stride_xb
                + row_offsets[None, :, None] * stride_xr
                + col_offsets[None, None, :] * stride_xc,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            block_da = tl.sum(tl.where(mask, dh * (scale * x), 0.0))
            tl.store(partial_dalpha_ptr + batch_pid, block_da)
        if NEED_DBIAS:
            block_db = tl.sum(tl.where(mask, dh, 0.0), axis=0)
            tl.store(
                partial_dbias_ptr
                + batch_pid * stride_pbb
                + row_offsets[:, None] * stride_pbr
                + col_offsets[None, :] * stride_pbc,
                block_db,
                mask=r_mask[:, None] & c_mask[None, :],
            )

    @triton.jit
    def _mhc_apply_hpre_fwd_cs_kernel(
        h_pre_ptr,
        x_ptr,
        out_ptr,
        hpre_stride_t,
        hpre_stride_n,
        x_stride_t,
        x_stride_n,
        x_stride_c,
        out_stride_t,
        out_stride_c,
        n_stream: tl.constexpr,
        hidden_size: tl.constexpr,
        block_size_c: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        n_offsets = tl.arange(0, n_stream).to(tl.int64)
        c_offsets_base = tl.arange(0, block_size_c).to(tl.int64)
        hpre = tl.load(h_pre_ptr + t * hpre_stride_t + n_offsets * hpre_stride_n).to(
            tl.float32
        )[:, None]

        for c_start in tl.range(0, hidden_size, block_size_c):
            c_offsets = c_start + c_offsets_base
            c_mask = c_offsets < hidden_size
            x = tl.load(
                x_ptr
                + t * x_stride_t
                + n_offsets[:, None] * x_stride_n
                + c_offsets[None, :] * x_stride_c,
                mask=c_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            out = tl.sum(hpre * x, axis=0)
            tl.store(
                out_ptr + t * out_stride_t + c_offsets * out_stride_c,
                out.to(out_ptr.dtype.element_ty),
                mask=c_mask,
            )

    @triton.jit
    def _mhc_apply_hpre_bwd_cs_kernel(
        h_pre_ptr,
        x_ptr,
        grad_out_ptr,
        grad_h_pre_ptr,
        grad_x_ptr,
        hpre_stride_t,
        hpre_stride_n,
        x_stride_t,
        x_stride_n,
        x_stride_c,
        go_stride_t,
        go_stride_c,
        gh_stride_t,
        gh_stride_n,
        gx_stride_t,
        gx_stride_n,
        gx_stride_c,
        n_stream: tl.constexpr,
        hidden_size: tl.constexpr,
        block_size_c: tl.constexpr,
        NEED_GH: tl.constexpr,
        NEED_GX: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        n_offsets = tl.arange(0, n_stream).to(tl.int64)
        c_offsets_base = tl.arange(0, block_size_c).to(tl.int64)
        hpre = tl.load(h_pre_ptr + t * hpre_stride_t + n_offsets * hpre_stride_n).to(
            tl.float32
        )[:, None]
        gh_acc = tl.zeros([n_stream], dtype=tl.float32)

        for c_start in tl.range(0, hidden_size, block_size_c):
            c_offsets = c_start + c_offsets_base
            c_mask = c_offsets < hidden_size
            go = tl.load(
                grad_out_ptr + t * go_stride_t + c_offsets * go_stride_c,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            if NEED_GH:
                x = tl.load(
                    x_ptr
                    + t * x_stride_t
                    + n_offsets[:, None] * x_stride_n
                    + c_offsets[None, :] * x_stride_c,
                    mask=c_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                gh_acc += tl.sum(x * go[None, :], axis=1)
            if NEED_GX:
                gx = hpre * go[None, :]
                tl.store(
                    grad_x_ptr
                    + t * gx_stride_t
                    + n_offsets[:, None] * gx_stride_n
                    + c_offsets[None, :] * gx_stride_c,
                    gx.to(grad_x_ptr.dtype.element_ty),
                    mask=c_mask[None, :],
                    eviction_policy="evict_first",
                )

        if NEED_GH:
            tl.store(
                grad_h_pre_ptr + t * gh_stride_t + n_offsets * gh_stride_n,
                gh_acc.to(grad_h_pre_ptr.dtype.element_ty),
            )

    @triton.jit
    def _mhc_hyper_connect_fwd_cs_kernel(
        res_ptr,
        out_ptr,
        h_post_ptr,
        h_res_ptr,
        output_ptr,
        stride_res_t,
        stride_res_n,
        stride_res_c,
        stride_out_t,
        stride_out_c,
        stride_h_post_t,
        stride_h_post_n,
        stride_h_res_t,
        stride_h_res_n,
        stride_h_res_n2,
        stride_output_t,
        stride_output_n,
        stride_output_c,
        n_stream: tl.constexpr,
        hidden_size: tl.constexpr,
        block_size_c: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        c_offsets_base = tl.arange(0, block_size_c).to(tl.int64)

        for c_start in tl.range(0, hidden_size, block_size_c):
            c_offsets = c_start + c_offsets_base
            c_mask = c_offsets < hidden_size
            out_row = tl.load(
                out_ptr + t * stride_out_t + c_offsets * stride_out_c,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            for i in tl.static_range(0, n_stream):
                acc = tl.zeros([block_size_c], dtype=tl.float32)
                for j in tl.static_range(0, n_stream):
                    h_res_ij = tl.load(
                        h_res_ptr + t * stride_h_res_t + i * stride_h_res_n + j * stride_h_res_n2
                    ).to(tl.float32)
                    res_row = tl.load(
                        res_ptr
                        + t * stride_res_t
                        + j * stride_res_n
                        + c_offsets * stride_res_c,
                        mask=c_mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc += h_res_ij * res_row
                h_post_i = tl.load(
                    h_post_ptr + t * stride_h_post_t + i * stride_h_post_n
                ).to(tl.float32)
                acc += h_post_i * out_row
                tl.store(
                    output_ptr
                    + t * stride_output_t
                    + i * stride_output_n
                    + c_offsets * stride_output_c,
                    acc.to(output_ptr.dtype.element_ty),
                    mask=c_mask,
                    eviction_policy="evict_first",
                )

    @triton.jit
    def _mhc_hyper_connect_bwd_cs_kernel(
        res_ptr,
        out_ptr,
        h_post_ptr,
        h_res_ptr,
        grad_output_ptr,
        grad_res_ptr,
        grad_out_ptr,
        grad_h_post_ptr,
        grad_h_res_ptr,
        stride_res_t,
        stride_res_n,
        stride_res_c,
        stride_out_t,
        stride_out_c,
        stride_hp_t,
        stride_hp_n,
        stride_hr_t,
        stride_hr_n,
        stride_hr_n2,
        stride_go_t,
        stride_go_n,
        stride_go_c,
        stride_gr_t,
        stride_gr_n,
        stride_gr_c,
        stride_gout_t,
        stride_gout_c,
        stride_ghp_t,
        stride_ghp_n,
        stride_ghr_t,
        stride_ghr_n,
        stride_ghr_n2,
        n_stream: tl.constexpr,
        hidden_size: tl.constexpr,
        block_size_c: tl.constexpr,
        NEED_GRAD_RES: tl.constexpr,
        NEED_GRAD_OUT: tl.constexpr,
        NEED_GRAD_HPOST: tl.constexpr,
        NEED_GRAD_HRES: tl.constexpr,
    ):
        # Single-pass tiled backward over hidden_size: all n_stream cotangent rows
        # for a (t, c_block) tile are loaded into registers BEFORE writing grad_res,
        # making dead-cotangent alias (grad_res_ptr == grad_output_ptr) race-free.
        t = tl.program_id(0).to(tl.int64)
        n_offsets = tl.arange(0, n_stream).to(tl.int64)
        c_offsets_base = tl.arange(0, block_size_c).to(tl.int64)

        h_post = tl.load(h_post_ptr + t * stride_hp_t + n_offsets * stride_hp_n).to(tl.float32)
        h_res = tl.load(
            h_res_ptr
            + t * stride_hr_t
            + n_offsets[:, None] * stride_hr_n
            + n_offsets[None, :] * stride_hr_n2
        ).to(tl.float32)

        gh_post_acc = tl.zeros([n_stream], dtype=tl.float32)
        gh_res_acc = tl.zeros([n_stream, n_stream], dtype=tl.float32)

        for c_start in tl.range(0, hidden_size, block_size_c):
            c_offsets = c_start + c_offsets_base
            c_mask = c_offsets < hidden_size
            go_tile = tl.load(
                grad_output_ptr
                + t * stride_go_t
                + n_offsets[:, None] * stride_go_n
                + c_offsets[None, :] * stride_go_c,
                mask=c_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

            if NEED_GRAD_OUT:
                gout_tile = tl.sum(h_post[:, None] * go_tile, axis=0)
                tl.store(
                    grad_out_ptr + t * stride_gout_t + c_offsets * stride_gout_c,
                    gout_tile.to(grad_out_ptr.dtype.element_ty),
                    mask=c_mask,
                )

            if NEED_GRAD_HPOST:
                out_tile = tl.load(
                    out_ptr + t * stride_out_t + c_offsets * stride_out_c,
                    mask=c_mask,
                    other=0.0,
                ).to(tl.float32)
                gh_post_acc += tl.sum(go_tile * out_tile[None, :], axis=1)

            if NEED_GRAD_HRES:
                res_tile = tl.load(
                    res_ptr
                    + t * stride_res_t
                    + n_offsets[:, None] * stride_res_n
                    + c_offsets[None, :] * stride_res_c,
                    mask=c_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                gh_res_acc += tl.sum(go_tile[:, None, :] * res_tile[None, :, :], axis=2)

            if NEED_GRAD_RES:
                # grad_res[j, c] = sum_i h_res[i, j] * go[i, c]
                gr_tile = tl.sum(h_res[:, :, None] * go_tile[:, None, :], axis=0)
                tl.store(
                    grad_res_ptr
                    + t * stride_gr_t
                    + n_offsets[:, None] * stride_gr_n
                    + c_offsets[None, :] * stride_gr_c,
                    gr_tile.to(grad_res_ptr.dtype.element_ty),
                    mask=c_mask[None, :],
                    eviction_policy="evict_first",
                )

        if NEED_GRAD_HPOST:
            tl.store(
                grad_h_post_ptr + t * stride_ghp_t + n_offsets * stride_ghp_n,
                gh_post_acc.to(grad_h_post_ptr.dtype.element_ty),
            )
        if NEED_GRAD_HRES:
            tl.store(
                grad_h_res_ptr
                + t * stride_ghr_t
                + n_offsets[:, None] * stride_ghr_n
                + n_offsets[None, :] * stride_ghr_n2,
                gh_res_acc.to(grad_h_res_ptr.dtype.element_ty),
            )


def _sinkhorn_knopp_reversible_forward_ref(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    num_sk_iters: int,
    sk_eps: float,
    out_dtype: torch.dtype,
    save_denoms: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    denom_dtype = torch.float64 if x.dtype == torch.float64 else torch.float16
    h = (
        alpha.to(compute_dtype) * float(matmul_scale) * x.to(compute_dtype)
        + bias.unsqueeze(0).to(compute_dtype)
    )
    h_max = h.amax(dim=(-2, -1), keepdim=True)
    max_mask: torch.Tensor | None = (h == h_max).to(torch.uint8) if save_denoms else None
    m = torch.exp(h - h_max)
    t, n_rows, n_cols = m.shape
    denoms: torch.Tensor | None = None
    if save_denoms and num_sk_iters > 0:
        denoms = torch.empty(
            (t, 2 * num_sk_iters - 1, max(n_rows, n_cols)),
            device=m.device,
            dtype=denom_dtype,
        )
    log_floor = 1e-300 if compute_dtype == torch.float64 else 1e-38
    for k in range(num_sk_iters):
        d_col = m.sum(dim=-2, keepdim=True) + sk_eps
        if denoms is not None and k > 0:
            denoms[:, 2 * k - 1, :n_cols] = torch.log(d_col.squeeze(-2).clamp_min(log_floor)).to(denom_dtype)
        m = m / d_col
        d_row = m.sum(dim=-1, keepdim=True) + sk_eps
        if denoms is not None:
            denoms[:, 2 * k, :n_rows] = torch.log(d_row.squeeze(-1).clamp_min(log_floor)).to(denom_dtype)
        m = m / d_row
    out = m.to(out_dtype)
    m_saved: torch.Tensor | None = None
    if save_denoms:
        if num_sk_iters == 0:
            m_saved = m
        else:
            m_saved = m.to(torch.float16) if out_dtype == torch.bfloat16 else out
    return out, m_saved, denoms, max_mask


def _sinkhorn_knopp_reversible_backward_ref(
    m_saved: torch.Tensor,
    denoms: torch.Tensor | None,
    max_mask: torch.Tensor | None,
    grad_out: torch.Tensor,
    x: torch.Tensor | None,
    alpha: torch.Tensor,
    matmul_scale: float,
    num_sk_iters: int,
    sk_eps: float,
    need_dx: bool,
    need_dalpha: bool,
    need_dbias: bool,
    x_dtype: torch.dtype,
    bias_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    compute_dtype = (
        torch.float64
        if (x_dtype == torch.float64 or (denoms is not None and denoms.dtype == torch.float64))
        else torch.float32
    )
    renorm = denoms is not None and denoms.dtype == torch.float16
    _, n_rows, n_cols = m_saved.shape
    m = m_saved.to(compute_dtype).clone()
    p = grad_out.to(compute_dtype) * m
    for k in range(num_sk_iters - 1, -1, -1):
        assert denoms is not None
        p = p - m * p.sum(dim=-1, keepdim=True)
        d_row = torch.exp(denoms[:, 2 * k, :n_rows].to(compute_dtype)).unsqueeze(-1)
        m = m * d_row
        if k > 0:
            d_col = torch.exp(denoms[:, 2 * k - 1, :n_cols].to(compute_dtype)).unsqueeze(-2)
            if renorm:
                target_col = (1.0 - sk_eps / d_col.clamp_min(sk_eps)).clamp_min(0.0)
                col_s = m.sum(dim=-2, keepdim=True)
                m = torch.where(col_s > 0.0, m * (target_col / col_s.clamp_min(1e-30)), m)
            p = p - m * p.sum(dim=-2, keepdim=True)
            m = m * d_col
            if renorm:
                d_row_prev = torch.exp(denoms[:, 2 * (k - 1), :n_rows].to(compute_dtype)).unsqueeze(-1)
                target_row = (1.0 - sk_eps / d_row_prev.clamp_min(sk_eps)).clamp_min(0.0)
                row_s = m.sum(dim=-1, keepdim=True)
                m = torch.where(row_s > 0.0, m * (target_row / row_s.clamp_min(1e-30)), m)
        else:
            p = p - m * p.sum(dim=-2, keepdim=True)
    if max_mask is not None:
        max_f = max_mask.to(compute_dtype)
        max_cnt = max_f.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        p = p - (max_f / max_cnt) * p.sum(dim=(-2, -1), keepdim=True)
    dh = p
    dx = (dh * (alpha.to(compute_dtype) * float(matmul_scale))).to(x_dtype) if need_dx else None
    dalpha = None
    if need_dalpha:
        assert x is not None
        dalpha = (dh * (float(matmul_scale) * x.to(compute_dtype))).sum().to(alpha.dtype).reshape_as(alpha)
    dbias = dh.sum(dim=0).to(bias_dtype) if need_dbias else None
    return dx, dalpha, dbias


# A lazy import during inference must still create flags that autograd can save.
with torch.inference_mode(False):
    _MHC_SAVES_DISABLED_FLAG = torch.tensor(0, dtype=torch.uint8)
    _MHC_SAVES_ENABLED_FLAG = torch.tensor(1, dtype=torch.uint8)


def _mhc_zero_storage_sentinel(
    template: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    """Return a 1-scalar stride-0 view matching (shape, dtype, device) for checkpoint pass-1."""
    return template.new_empty((), dtype=dtype).expand(shape)


class _FusedSinkhornKnoppAffineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        alpha: torch.Tensor,
        bias: torch.Tensor,
        matmul_scale: float,
        num_sk_iters: int,
        sk_eps: float,
        out_dtype: torch.dtype,
        use_triton: bool,
    ) -> torch.Tensor:
        need_any_grad = any(ctx.needs_input_grad[:3])
        saves_enabled = is_mhc_saves_enabled()
        save_denoms = bool(need_any_grad and saves_enabled and x.numel() > 0)
        can_triton = (
            use_triton
            and triton is not None
            and x.is_cuda
            and x.dtype != torch.float64
            and num_sk_iters > 0
            and x.shape[0] > 0
        )
        if can_triton:
            x_c = x.contiguous()
            alpha_c = alpha.contiguous()
            bias_c = bias.contiguous()
            t, n_rows, n_cols = x_c.shape
            out = torch.empty_like(x_c, dtype=out_dtype)
            save_m_separate = save_denoms and out_dtype == torch.bfloat16
            m_save = (
                torch.empty_like(x_c, dtype=torch.float16)
                if save_m_separate
                else out
            )
            denoms = (
                torch.empty((t, 2 * num_sk_iters - 1, max(n_rows, n_cols)), device=x.device, dtype=torch.float16)
                if save_denoms
                else torch.empty((1, 1, 1), device=x.device, dtype=torch.float16)
            )
            max_mask = (
                torch.empty((t, n_rows, n_cols), device=x.device, dtype=torch.uint8)
                if save_denoms
                else torch.empty((1, 1, 1), device=x.device, dtype=torch.uint8)
            )
            block_r = triton.next_power_of_2(n_rows)
            block_c = triton.next_power_of_2(n_cols)
            block_batch = max(1, 256 // (block_r * block_c))
            grid = (triton.cdiv(t, block_batch),)
            _sinkhorn_knopp_affine_fwd_denoms_kernel[grid](
                x_c,
                alpha_c,
                bias_c,
                out,
                m_save,
                denoms,
                max_mask,
                float(matmul_scale),
                float(sk_eps),
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                m_save.stride(0),
                m_save.stride(1),
                m_save.stride(2),
                denoms.stride(0),
                denoms.stride(1),
                denoms.stride(2),
                max_mask.stride(0),
                max_mask.stride(1),
                max_mask.stride(2),
                t,
                n_rows,
                n_cols,
                num_sk_iters,
                block_batch,
                block_r,
                block_c,
                SAVE_DENOMS=save_denoms,
                SAVE_M_SEPARATE=save_m_separate,
            )
            m_saved = m_save if save_denoms else None
            denoms_saved = denoms if save_denoms else None
            max_mask_saved = max_mask if save_denoms else None
        else:
            out, m_saved, denoms_saved, max_mask_saved = _sinkhorn_knopp_reversible_forward_ref(
                x, alpha, bias, matmul_scale, num_sk_iters, sk_eps, out_dtype, save_denoms
            )

        ctx.matmul_scale = float(matmul_scale)
        ctx.num_sk_iters = int(num_sk_iters)
        ctx.sk_eps = float(sk_eps)
        ctx.use_triton = bool(use_triton)
        ctx.x_dtype = x.dtype
        ctx.alpha_dtype = alpha.dtype
        ctx.alpha_shape = tuple(alpha.shape)
        ctx.bias_dtype = bias.dtype
        ctx.bias_shape = tuple(bias.shape)
        if save_denoms:
            x_to_save = x if ctx.needs_input_grad[1] else None
            ctx.save_for_backward(
                m_saved, denoms_saved, x_to_save, alpha, max_mask_saved, _MHC_SAVES_ENABLED_FLAG
            )
        elif need_any_grad and x.numel() > 0:
            # Register 1-scalar stride-0 sentinels matching exact (shape, dtype, device)
            # metadata required by torch.utils.checkpoint(..., use_reentrant=False)
            # without allocating or writing denominator buffers on pass-1.
            t_dim, n_r, n_c = x.shape
            if num_sk_iters == 0:
                m_save_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            else:
                m_save_dtype = torch.float16 if out_dtype == torch.bfloat16 else out_dtype
            denom_dtype = torch.float64 if x.dtype == torch.float64 else torch.float16
            denom_count = max(1, 2 * num_sk_iters - 1)
            ctx.save_for_backward(
                _mhc_zero_storage_sentinel(x, (t_dim, n_r, n_c), m_save_dtype),
                _mhc_zero_storage_sentinel(x, (t_dim, denom_count, max(n_r, n_c)), denom_dtype)
                if num_sk_iters > 0
                else None,
                _mhc_zero_storage_sentinel(x, tuple(x.shape), x.dtype)
                if ctx.needs_input_grad[1]
                else None,
                _mhc_zero_storage_sentinel(alpha, tuple(alpha.shape), alpha.dtype),
                _mhc_zero_storage_sentinel(x, (t_dim, n_r, n_c), torch.uint8),
                _MHC_SAVES_DISABLED_FLAG,
            )
        else:
            ctx.save_for_backward()
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_dx, need_dalpha, need_dbias = ctx.needs_input_grad[:3]
        if not (need_dx or need_dalpha or need_dbias):
            return None, None, None, None, None, None, None, None
        if grad_output.numel() == 0:
            dx = torch.zeros_like(grad_output, dtype=ctx.x_dtype) if need_dx else None
            dalpha = (
                torch.zeros(ctx.alpha_shape, device=grad_output.device, dtype=ctx.alpha_dtype)
                if need_dalpha
                else None
            )
            dbias = (
                torch.zeros(ctx.bias_shape, device=grad_output.device, dtype=ctx.bias_dtype)
                if need_dbias
                else None
            )
            return dx, dalpha, dbias, None, None, None, None, None
        saved = ctx.saved_tensors
        if len(saved) != 6 or int(saved[5].item()) == 0:
            raise RuntimeError(
                "fused_mhc_sinkhorn_knopp_affine backward invoked on a forward pass "
                "with mhc_saves_enabled(False)."
            )
        m_saved, denoms, x_saved, alpha, max_mask, _ = saved
        can_triton = (
            ctx.use_triton
            and triton is not None
            and grad_output.is_cuda
            and denoms is not None
            and denoms.dtype == torch.float16
            and ctx.num_sk_iters > 0
            and grad_output.shape[0] > 0
        )
        if can_triton:
            m_c = m_saved.contiguous()
            d_c = denoms.contiguous()
            mm_c = max_mask.contiguous()
            g_c = grad_output.contiguous()
            alpha_c = alpha.contiguous()
            x_c = x_saved.contiguous() if x_saved is not None else g_c
            t, n_rows, n_cols = m_c.shape
            block_r = triton.next_power_of_2(n_rows)
            block_c = triton.next_power_of_2(n_cols)
            block_batch = max(1, 256 // (block_r * block_c))
            num_blocks = triton.cdiv(t, block_batch)
            grad_x = (
                torch.empty((t, n_rows, n_cols), device=m_c.device, dtype=ctx.x_dtype)
                if need_dx
                else torch.empty((1, 1, 1), device=m_c.device, dtype=ctx.x_dtype)
            )
            partial_da = (
                torch.empty((num_blocks,), device=m_c.device, dtype=torch.float32)
                if need_dalpha
                else torch.empty((1,), device=m_c.device, dtype=torch.float32)
            )
            partial_db = (
                torch.empty((num_blocks, n_rows, n_cols), device=m_c.device, dtype=torch.float32)
                if need_dbias
                else torch.empty((1, 1, 1), device=m_c.device, dtype=torch.float32)
            )
            _sinkhorn_knopp_affine_bwd_kernel[(num_blocks,)](
                m_c,
                d_c,
                mm_c,
                g_c,
                x_c,
                alpha_c,
                grad_x,
                partial_da,
                partial_db,
                ctx.matmul_scale,
                ctx.sk_eps,
                m_c.stride(0),
                m_c.stride(1),
                m_c.stride(2),
                d_c.stride(0),
                d_c.stride(1),
                d_c.stride(2),
                mm_c.stride(0),
                mm_c.stride(1),
                mm_c.stride(2),
                g_c.stride(0),
                g_c.stride(1),
                g_c.stride(2),
                x_c.stride(0),
                x_c.stride(1),
                x_c.stride(2),
                grad_x.stride(0),
                grad_x.stride(1),
                grad_x.stride(2),
                partial_db.stride(0),
                partial_db.stride(1),
                partial_db.stride(2),
                t,
                n_rows,
                n_cols,
                ctx.num_sk_iters,
                block_batch,
                block_r,
                block_c,
                NEED_DX=need_dx,
                NEED_DALPHA=need_dalpha,
                NEED_DBIAS=need_dbias,
                RENORM_M=True,
            )
            dx = grad_x if need_dx else None
            dalpha = (
                partial_da.sum().to(alpha.dtype).reshape_as(alpha)
                if need_dalpha
                else None
            )
            dbias = (
                partial_db.sum(dim=0).to(ctx.bias_dtype)
                if need_dbias
                else None
            )
        else:
            dx, dalpha, dbias = _sinkhorn_knopp_reversible_backward_ref(
                m_saved,
                denoms,
                max_mask,
                grad_output,
                x_saved,
                alpha,
                ctx.matmul_scale,
                ctx.num_sk_iters,
                ctx.sk_eps,
                need_dx,
                need_dalpha,
                need_dbias,
                ctx.x_dtype,
                ctx.bias_dtype,
            )
        return dx, dalpha, dbias, None, None, None, None, None


def fused_mhc_sinkhorn_knopp_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    matmul_scale: float,
    num_sk_iters: int = 20,
    sk_eps: float = 1e-12,
    out_dtype: torch.dtype | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Reversible Sinkhorn-Knopp affine op saving 2*K-1 FP16 denominators."""
    target_dtype = out_dtype or x.dtype
    return _FusedSinkhornKnoppAffineFn.apply(
        x,
        alpha,
        bias,
        float(matmul_scale),
        int(num_sk_iters),
        float(sk_eps),
        target_dtype,
        bool(use_triton),
    )


class _FusedMHCApplyHPreFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_pre: torch.Tensor,
        x: torch.Tensor,
        use_triton: bool,
    ) -> torch.Tensor:
        t, n_stream, hidden_size = x.shape
        can_triton = (
            use_triton
            and triton is not None
            and x.is_cuda
            and t > 0
            and hidden_size > 0
            and (n_stream & (n_stream - 1)) == 0
        )
        if can_triton:
            out = torch.empty((t, hidden_size), device=x.device, dtype=x.dtype)
            block_size_c = min(1024, triton.next_power_of_2(max(1, hidden_size // 2)))
            _mhc_apply_hpre_fwd_cs_kernel[(t,)](
                h_pre,
                x,
                out,
                h_pre.stride(0),
                h_pre.stride(1),
                x.stride(0),
                x.stride(1),
                x.stride(2),
                out.stride(0),
                out.stride(1),
                n_stream,
                hidden_size,
                block_size_c,
                num_warps=4,
            )
        else:
            out = torch.einsum("tn,tnc->tc", h_pre.float(), x.float()).to(x.dtype)

        ctx.use_triton = bool(use_triton)
        ctx.h_pre_dtype = h_pre.dtype
        ctx.x_dtype = x.dtype
        need_any = any(ctx.needs_input_grad[:2])
        saves_enabled = is_mhc_saves_enabled()
        save_tensors = bool(need_any and saves_enabled)
        if save_tensors:
            ctx.save_for_backward(
                h_pre if ctx.needs_input_grad[1] else None,
                x if ctx.needs_input_grad[0] else None,
                _MHC_SAVES_ENABLED_FLAG,
            )
        elif need_any and x.numel() > 0:
            ctx.save_for_backward(
                _mhc_zero_storage_sentinel(h_pre, tuple(h_pre.shape), h_pre.dtype)
                if ctx.needs_input_grad[1]
                else None,
                _mhc_zero_storage_sentinel(x, tuple(x.shape), x.dtype)
                if ctx.needs_input_grad[0]
                else None,
                _MHC_SAVES_DISABLED_FLAG,
            )
        else:
            ctx.save_for_backward()
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_gh, need_gx = ctx.needs_input_grad[:2]
        if not (need_gh or need_gx):
            return None, None, None
        saved = ctx.saved_tensors
        if len(saved) != 3 or int(saved[2].item()) == 0:
            raise RuntimeError(
                "fused_mhc_apply_hpre backward invoked on a forward pass "
                "with mhc_saves_enabled(False)."
            )
        h_pre, x, _ = saved
        t, hidden_size = grad_output.shape
        n_stream = h_pre.shape[1] if h_pre is not None else x.shape[1]
        can_triton = (
            ctx.use_triton
            and triton is not None
            and grad_output.is_cuda
            and t > 0
            and hidden_size > 0
            and (n_stream & (n_stream - 1)) == 0
        )
        if can_triton:
            grad_h = (
                torch.empty((t, n_stream), device=grad_output.device, dtype=ctx.h_pre_dtype)
                if need_gh
                else torch.empty((1, n_stream), device=grad_output.device, dtype=ctx.h_pre_dtype)
            )
            grad_x = (
                torch.empty((t, n_stream, hidden_size), device=grad_output.device, dtype=ctx.x_dtype)
                if need_gx
                else torch.empty((1, n_stream, 1), device=grad_output.device, dtype=ctx.x_dtype)
            )
            h_arg = h_pre if h_pre is not None else grad_h
            x_arg = x if x is not None else grad_x
            block_size_c = min(1024, triton.next_power_of_2(max(1, hidden_size // 2)))
            _mhc_apply_hpre_bwd_cs_kernel[(t,)](
                h_arg,
                x_arg,
                grad_output,
                grad_h,
                grad_x,
                h_arg.stride(0),
                h_arg.stride(1),
                x_arg.stride(0),
                x_arg.stride(1),
                x_arg.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_h.stride(0),
                grad_h.stride(1),
                grad_x.stride(0),
                grad_x.stride(1),
                grad_x.stride(2),
                n_stream,
                hidden_size,
                block_size_c,
                NEED_GH=need_gh,
                NEED_GX=need_gx,
                num_warps=4,
            )
            return (grad_h if need_gh else None), (grad_x if need_gx else None), None

        go_f = grad_output.float()
        grad_h_out = (
            torch.einsum("tc,tnc->tn", go_f, x.float()).to(ctx.h_pre_dtype)
            if need_gh
            else None
        )
        grad_x_out = (
            torch.einsum("tc,tn->tnc", go_f, h_pre.float()).to(ctx.x_dtype)
            if need_gx
            else None
        )
        return grad_h_out, grad_x_out, None


def fused_mhc_apply_hpre(
    h_pre: torch.Tensor,
    x: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply mHC h_pre mixing with L2 .cs streaming on 4-stream activations."""
    return _FusedMHCApplyHPreFn.apply(h_pre, x, bool(use_triton))


class _FusedMHCHyperConnectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        res: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
        reuse_grad_output: bool,
        use_triton: bool,
    ) -> torch.Tensor:
        t, n_stream, hidden_size = res.shape
        can_triton = (
            use_triton
            and triton is not None
            and res.is_cuda
            and t > 0
            and hidden_size > 0
            and (n_stream & (n_stream - 1)) == 0
        )
        if can_triton:
            output = torch.empty_like(res)
            _mhc_hyper_connect_fwd_cs_kernel[(t,)](
                res,
                out,
                h_post,
                h_res,
                output,
                res.stride(0),
                res.stride(1),
                res.stride(2),
                out.stride(0),
                out.stride(1),
                h_post.stride(0),
                h_post.stride(1),
                h_res.stride(0),
                h_res.stride(1),
                h_res.stride(2),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                n_stream,
                hidden_size,
                256,
                num_warps=4,
            )
        else:
            output = (
                torch.einsum("tij,tjc->tic", h_res.float(), res.float())
                + torch.einsum("tn,tc->tnc", h_post.float(), out.float())
            ).to(res.dtype)

        ctx.reuse_grad_output = bool(reuse_grad_output)
        ctx.use_triton = bool(use_triton)
        ctx.res_dtype = res.dtype
        ctx.out_dtype = out.dtype
        ctx.h_post_dtype = h_post.dtype
        ctx.h_res_dtype = h_res.dtype
        need_any = any(ctx.needs_input_grad[:4])
        saves_enabled = is_mhc_saves_enabled()
        save_tensors = bool(need_any and saves_enabled)
        if save_tensors:
            ctx.save_for_backward(
                res if ctx.needs_input_grad[3] else None,
                out if ctx.needs_input_grad[2] else None,
                h_post if ctx.needs_input_grad[1] else None,
                h_res if ctx.needs_input_grad[0] else None,
                _MHC_SAVES_ENABLED_FLAG,
            )
        elif need_any and res.numel() > 0:
            ctx.save_for_backward(
                _mhc_zero_storage_sentinel(res, tuple(res.shape), res.dtype)
                if ctx.needs_input_grad[3]
                else None,
                _mhc_zero_storage_sentinel(out, tuple(out.shape), out.dtype)
                if ctx.needs_input_grad[2]
                else None,
                _mhc_zero_storage_sentinel(h_post, tuple(h_post.shape), h_post.dtype)
                if ctx.needs_input_grad[1]
                else None,
                _mhc_zero_storage_sentinel(h_res, tuple(h_res.shape), h_res.dtype)
                if ctx.needs_input_grad[0]
                else None,
                _MHC_SAVES_DISABLED_FLAG,
            )
        else:
            ctx.save_for_backward()
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_res, need_out, need_hp, need_hr = ctx.needs_input_grad[:4]
        if not (need_res or need_out or need_hp or need_hr):
            return None, None, None, None, None, None
        saved = ctx.saved_tensors
        if len(saved) != 5 or int(saved[4].item()) == 0:
            raise RuntimeError(
                "fused_mhc_hyper_connect backward invoked on a forward pass "
                "with mhc_saves_enabled(False)."
            )
        res, out, h_post, h_res, _ = saved
        t, n_stream, hidden_size = grad_output.shape
        # Never overwrite grad_output in-place: PyTorch autograd can share the
        # incoming grad_output tensor across fan-out branches (e.g. y + q).
        can_triton = (
            ctx.use_triton
            and triton is not None
            and grad_output.is_cuda
            and t > 0
            and hidden_size > 0
            and (n_stream & (n_stream - 1)) == 0
        )
        if can_triton:
            grad_res = (
                torch.empty((t, n_stream, hidden_size), device=grad_output.device, dtype=ctx.res_dtype)
                if need_res
                else torch.empty((1, n_stream, 1), device=grad_output.device, dtype=ctx.res_dtype)
            )
            grad_out = (
                torch.empty((t, hidden_size), device=grad_output.device, dtype=ctx.out_dtype)
                if need_out
                else torch.empty((1, 1), device=grad_output.device, dtype=ctx.out_dtype)
            )
            grad_hp = (
                torch.empty((t, n_stream), device=grad_output.device, dtype=ctx.h_post_dtype)
                if need_hp
                else torch.empty((1, n_stream), device=grad_output.device, dtype=ctx.h_post_dtype)
            )
            grad_hr = (
                torch.empty((t, n_stream, n_stream), device=grad_output.device, dtype=ctx.h_res_dtype)
                if need_hr
                else torch.empty((1, n_stream, n_stream), device=grad_output.device, dtype=ctx.h_res_dtype)
            )
            res_arg = res if res is not None else grad_res
            out_arg = out if out is not None else grad_out
            hp_arg = h_post if h_post is not None else grad_hp
            hr_arg = h_res if h_res is not None else grad_hr
            _mhc_hyper_connect_bwd_cs_kernel[(t,)](
                res_arg,
                out_arg,
                hp_arg,
                hr_arg,
                grad_output,
                grad_res,
                grad_out,
                grad_hp,
                grad_hr,
                res_arg.stride(0),
                res_arg.stride(1),
                res_arg.stride(2),
                out_arg.stride(0),
                out_arg.stride(1),
                hp_arg.stride(0),
                hp_arg.stride(1),
                hr_arg.stride(0),
                hr_arg.stride(1),
                hr_arg.stride(2),
                grad_output.stride(0),
                grad_output.stride(1),
                grad_output.stride(2),
                grad_res.stride(0),
                grad_res.stride(1),
                grad_res.stride(2),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_hp.stride(0),
                grad_hp.stride(1),
                grad_hr.stride(0),
                grad_hr.stride(1),
                grad_hr.stride(2),
                n_stream,
                hidden_size,
                256,
                NEED_GRAD_RES=need_res,
                NEED_GRAD_OUT=need_out,
                NEED_GRAD_HPOST=need_hp,
                NEED_GRAD_HRES=need_hr,
                num_warps=4,
            )
            return (
                grad_res if need_res else None,
                grad_out if need_out else None,
                grad_hp if need_hp else None,
                grad_hr if need_hr else None,
                None,
                None,
            )

        go_f = grad_output.float()
        grad_out_v = (
            torch.einsum("tn,tnc->tc", h_post.float(), go_f).to(ctx.out_dtype)
            if need_out
            else None
        )
        grad_hp_v = (
            torch.einsum("tnc,tc->tn", go_f, out.float()).to(ctx.h_post_dtype)
            if need_hp
            else None
        )
        grad_hr_v = (
            torch.einsum("tic,tjc->tij", go_f, res.float()).to(ctx.h_res_dtype)
            if need_hr
            else None
        )
        grad_res_v: torch.Tensor | None = None
        if need_res:
            grad_res_v = torch.einsum("tij,tic->tjc", h_res.float(), go_f).to(ctx.res_dtype)
        return grad_res_v, grad_out_v, grad_hp_v, grad_hr_v, None, None


def fused_mhc_hyper_connect(
    res: torch.Tensor,
    out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    reuse_grad_output: bool | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Apply mHC hyper-connect with L2 .cs streaming and optional dead-cotangent reuse."""
    alias = is_mhc_dead_cotangent_alias() if reuse_grad_output is None else bool(reuse_grad_output)
    return _FusedMHCHyperConnectFn.apply(res, out, h_post, h_res, alias, bool(use_triton))
