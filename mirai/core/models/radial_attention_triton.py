"""Online softmax over symmetric video block lists, following FlashAttention (arXiv:2205.14135)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _radial(
    Q,
    K,
    V,
    Neighbors,
    Lengths,
    O,
    L,
    DO,
    Delta,
    DQ,
    DK,
    DV,
    S: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    Scale: tl.constexpr,
    Mode: tl.constexpr,
):
    block = tl.program_id(0)
    base = tl.program_id(1) * S
    rows = base + block * B + tl.arange(0, B)
    d = tl.arange(0, D)
    off = rows[:, None] * D + d[None, :]
    valid = rows - base < S
    acc = tl.zeros((B, D), tl.float32)
    aux = tl.zeros((B, D), tl.float32)
    if Mode == 2:
        k = tl.load(K + off, valid[:, None], 0.0)
        v = tl.load(V + off, valid[:, None], 0.0)
    else:
        q = tl.load(Q + off, valid[:, None], 0.0)
        if Mode == 1:
            go = tl.load(DO + off, valid[:, None], 0.0)
            l = tl.load(L + rows, valid, 0.0)
            delta = tl.load(Delta + rows, valid, 0.0)
    mx = tl.full((B,), -float("inf"), tl.float32)
    den = tl.zeros((B,), tl.float32)
    for j in range(tl.load(Lengths + block)):
        cols = base + tl.load(Neighbors + block * N + j) * B + tl.arange(0, B)
        other = cols[:, None] * D + d[None, :]
        live = cols - base < S
        if Mode == 2:
            qt = tl.load(Q + other, live[:, None], 0.0)
            gt = tl.load(DO + other, live[:, None], 0.0)
            p = tl.exp(tl.dot(k, tl.trans(qt)) * Scale - tl.load(L + cols, live, 0.0)[None, :])
            if S % B:
                p = tl.where(live[None, :], p, 0.0)
            ds = p * (tl.dot(v, tl.trans(gt)) - tl.load(Delta + cols, live, 0.0)[None, :]) * Scale
            acc = tl.dot(ds.to(qt.dtype), qt, acc)
            aux = tl.dot(p.to(gt.dtype), gt, aux)
        else:
            kt = tl.load(K + other, live[:, None], 0.0)
            vt = tl.load(V + other, live[:, None], 0.0)
            scores = tl.dot(q, tl.trans(kt)) * Scale
            if S % B:
                scores = tl.where(live[None, :], scores, -float("inf"))
            if Mode == 0:
                new = tl.maximum(mx, tl.max(scores, 1))
                factor = tl.exp(mx - new)
                p = tl.exp(scores - new[:, None])
                den = den * factor + tl.sum(p, 1)
                acc = tl.dot(p.to(vt.dtype), vt, acc * factor[:, None])
                mx = new
            else:
                p = tl.exp(scores - l[:, None])
                ds = p * (tl.dot(go, tl.trans(vt)) - delta[:, None]) * Scale
                acc = tl.dot(ds.to(kt.dtype), kt, acc)
    if Mode == 0:
        tl.store(O + off, acc / den[:, None], valid[:, None])
        tl.store(L + rows, mx + tl.log(den), valid)
    elif Mode == 1:
        tl.store(DQ + off, acc, valid[:, None])
    else:
        tl.store(DK + off, acc, valid[:, None])
        tl.store(DV + off, aux, valid[:, None])


class RadialAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, neighbors, lengths, block):
        batch, heads, size, width = q.shape
        ctx.grid = (triton.cdiv(size, block), batch * heads)
        ctx.meta = (size, width, block, neighbors.shape[1], width**-0.5)
        out = torch.empty_like(q, dtype=torch.float32)
        lse = q.new_empty(q.shape[:-1], dtype=torch.float32)
        with torch.cuda.device(q.device):
            _radial[ctx.grid](
                q,
                k,
                v,
                neighbors,
                lengths,
                out,
                lse,
                None,
                None,
                None,
                None,
                None,
                *ctx.meta,
                0,
                num_stages=2,
                num_warps=8 if block == 128 else 4,
            )
        ctx.save_for_backward(q, k, v, neighbors, lengths, out, lse)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, dy):
        q, k, v, neighbors, lengths, out, lse = ctx.saved_tensors
        dy = dy.contiguous()
        delta = (out * dy).sum(-1)
        grads = [torch.empty_like(q) for _ in range(3)]
        with torch.cuda.device(q.device):
            for mode in (1, 2):
                _radial[ctx.grid](
                    q,
                    k,
                    v,
                    neighbors,
                    lengths,
                    out,
                    lse,
                    dy,
                    delta,
                    *grads,
                    *ctx.meta,
                    mode,
                    num_stages=2,
                    num_warps=8 if ctx.meta[2] == 128 else 4,
                )
        return (*grads, None, None, None)
