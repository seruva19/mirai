"""DiT modulation, RoFormer rotary pairs and SwiGLU with row-local recomputation."""

from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class FusedDiTBlockPolicy:
    enabled: bool = False


def fused_dit_block_enabled(module):
    return getattr(module, "_mirai_fused_dit", False)


def _compute(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _native(x, use_triton):
    if use_triton and not x.is_cuda:
        raise RuntimeError("Triton DiT requires CUDA.")
    return x.is_cuda and use_triton is not False and x.numel() > 0


def fused_rmsnorm_adaln_modulate(
    x, weight, scale, shift, gate=None, eps=1e-6, *, center=False, use_triton=None
):
    if _native(x, use_triton):
        return _Row.apply(x, weight, scale, shift, gate, eps, center, 0)
    z = _compute(x)
    if center:
        z = z - z.mean(-1, keepdim=True)
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        z = z * weight
    if scale is not None:
        z = z * (1 + scale.to(z.dtype))
    if shift is not None:
        z = z + shift
    return (z if gate is None else z * gate).to(x.dtype)


def fused_qk_norm_3d_mrope(
    q, k, q_weight, k_weight, cos, sin, eps=1e-6, *, interleaved=True, use_triton=None
):
    def rotate(x, w):
        if x.size(-1) % 2:
            raise ValueError("Rotary width must be even.")
        if _native(x, use_triton) and not (cos.requires_grad or sin.requires_grad):
            return _Row.apply(x, w, cos, sin, None, eps, False, 1 if interleaved else 2)
        z = _compute(x)
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
        if w is not None:
            z = z * w
        a, b = z.unflatten(-1, (-1, 2)).unbind(-1) if interleaved else z.chunk(2, -1)
        pair = (a * cos - b * sin, b * cos + a * sin)
        return (torch.stack(pair, -1).flatten(-2) if interleaved else torch.cat(pair, -1)).to(
            x.dtype
        )

    return rotate(q, q_weight), rotate(k, k_weight)


def fused_swiglu(gate_up_or_gate, up=None, *, use_triton=None):
    gate = gate_up_or_gate
    if up is None:
        gate, up = gate.chunk(2, -1)
    if gate.shape != up.shape:
        raise ValueError("SwiGLU requires two equal halves.")
    if _native(gate, use_triton):
        return _Row.apply(gate, None, up, None, None, 0.0, False, 3)
    return (F.silu(_compute(gate)) * up).to(gate.dtype)


@cache
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def offset(row, col, shape: tl.constexpr, strides: tl.constexpr):
        idx = col * strides[-1]
        r = row
        for i in tl.static_range(len(shape) - 2, -1, -1):
            idx += r % shape[i] * strides[i]
            r = r // shape[i]
        return idx

    @triton.jit
    def row_op(
        X,
        W,
        S,
        B,
        G,
        DY,
        Y,
        DW,
        DS,
        DB,
        DG,
        eps,
        numel,
        shape: tl.constexpr,
        ws: tl.constexpr,
        ss: tl.constexpr,
        bs: tl.constexpr,
        gs: tl.constexpr,
        center: tl.constexpr,
        op: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        d: tl.constexpr = shape[-1]
        j = tl.arange(0, block)
        if op == 3:
            i = row * block + j
            mask = i < numel
        else:
            mask = j < d
            i = row * d + j
        x = tl.load(X + i, mask, 0.0).to(tl.float32)
        if DY is not None:
            dy = tl.load(DY + i, mask, 0.0).to(tl.float32)
        if op == 3:
            u = tl.load(S + i, mask, 0.0).to(tl.float32)
            sigmoid = tl.sigmoid(x)
            if DY is None:
                tl.store(Y + i, x * sigmoid * u, mask)
            else:
                if Y is not None:
                    tl.store(Y + i, dy * u * sigmoid * (1.0 + x * (1.0 - sigmoid)), mask)
                if DS is not None:
                    tl.store(DS + i, dy * x * sigmoid, mask)
        else:
            if center:
                x = tl.where(mask, x - tl.sum(x, 0) / d, 0.0)
            inv = tl.rsqrt(tl.sum(x * x, 0) / d + eps)
            z = x * inv
            w = 1.0
            if W is not None:
                wi = offset(row, j, shape, ws)
                w = tl.load(W + wi, mask, 0.0).to(tl.float32)
            if op == 0:
                scale = 1.0
                bias = 0.0
                gate = 1.0
                if S is not None:
                    si = offset(row, j, shape, ss)
                    scale = 1.0 + tl.load(S + si, mask, 0.0).to(tl.float32)
                if B is not None:
                    bi = offset(row, j, shape, bs)
                    bias = tl.load(B + bi, mask, 0.0).to(tl.float32)
                if G is not None:
                    gi = offset(row, j, shape, gs)
                    gate = tl.load(G + gi, mask, 0.0).to(tl.float32)
                val = z * w * scale + bias
                if DY is None:
                    tl.store(Y + i, val * gate, mask)
                else:
                    if DG is not None:
                        tl.atomic_add(DG + gi, dy * val, mask, sem="relaxed")
                    if DB is not None:
                        tl.atomic_add(DB + bi, dy * gate, mask, sem="relaxed")
                    if DS is not None:
                        tl.atomic_add(DS + si, dy * gate * z * w, mask, sem="relaxed")
                    grad = dy * gate * scale
            else:
                if op == 1:
                    pair = j ^ 1
                    col = j // 2
                    first = j % 2 == 0
                else:
                    first = j < d // 2
                    pair = tl.where(first, j + d // 2, j - d // 2)
                    col = j % (d // 2)
                c = tl.load(S + offset(row, col, shape, ss), mask, 0.0).to(tl.float32)
                s = tl.load(B + offset(row, col, shape, bs), mask, 0.0).to(tl.float32)
                s = tl.where(first, -s, s)
                if DY is None:
                    other = tl.load(X + row * d + pair, mask, 0.0).to(tl.float32) * inv
                    if W is not None:
                        other *= tl.load(W + offset(row, pair, shape, ws), mask, 0.0).to(tl.float32)
                    tl.store(Y + i, z * w * c + other * s, mask)
                else:
                    grad = dy * c - tl.load(DY + row * d + pair, mask, 0.0).to(tl.float32) * s
            if DY is not None:
                if DW is not None:
                    tl.atomic_add(DW + wi, grad * z, mask, sem="relaxed")
                if Y is not None:
                    g = grad * w
                    dx = g - z * (tl.sum(g * z, 0) / d)
                    if center:
                        dx -= tl.sum(g, 0) / d
                    tl.store(Y + i, inv * dx, mask)

    return row_op


class _Row(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, s, b, g, eps, center, op):
        args = tuple(t.contiguous() if t is not None else None for t in (x, w, s, b, g))
        ctx.save_for_backward(*args)
        shape = tuple(x.shape)

        def strides(t, half=False):
            target = (*shape[:-1], shape[-1] // 2) if half else shape
            return t.expand(target).stride() if t is not None else ()

        x, w, s, b, g = args
        ctx.swiglu = op == 3
        if ctx.swiglu:
            block = 1024
            ctx.grid = ((x.numel() + block - 1) // block,)
        else:
            block = 1 << (shape[-1] - 1).bit_length()
            ctx.grid = (x.numel() // shape[-1],)
        ctx.meta = (
            eps,
            x.numel(),
            shape,
            strides(w),
            strides(s, op in (1, 2)),
            strides(b, op in (1, 2)),
            strides(g),
            center,
            op,
            block,
        )
        y = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _kernel()[ctx.grid](*args, None, y, None, None, None, None, *ctx.meta)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, *params = ctx.saved_tensors
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None

        def grad_buffer(p):
            if ctx.swiglu:
                return torch.empty_like(p)
            return torch.zeros_like(p, dtype=torch.float32)

        grads = [
            grad_buffer(p) if need else None
            for p, need in zip(params, ctx.needs_input_grad[1:5])
        ]
        with torch.cuda.device(x.device):
            _kernel()[ctx.grid](x, *params, dy.contiguous(), dx, *grads, *ctx.meta)
        return (
            dx,
            *(g.to(p.dtype) if g is not None else None for g, p in zip(grads, params)),
            None,
            None,
            None,
        )
