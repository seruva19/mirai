"""Fused inference Triton kernels for MAGI-2 mHC norm+project and QK norm+permute+RoPE."""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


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
