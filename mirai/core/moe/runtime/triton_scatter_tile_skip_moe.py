"""Indexed projections following ScatterMoE (https://arxiv.org/abs/2403.08245)."""

from functools import cache

import torch


def build_active_tile_worklist(counts, *, null_experts, out_features, block_m=64, block_n=64):
    """Enumerate local row and column tiles, dropping empty and null groups."""
    if (
        min(block_m, block_n, out_features) <= 0
        or counts.ndim != 1
        or null_experts.shape != counts.shape
    ):
        raise ValueError("Invalid group counts or tile dimensions.")
    columns = (out_features + block_n - 1) // block_n
    lengths = ((counts.long() + block_m - 1) // block_m).masked_fill(null_experts, 0) * columns
    experts = torch.arange(len(counts), device=counts.device).repeat_interleave(lengths)
    local = (
        torch.arange(len(experts), device=counts.device) - (lengths.cumsum(0) - lengths)[experts]
    )
    return torch.stack((experts, local // columns, local % columns), 1).int()


@cache
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def project(
        X,
        W,
        I,
        J,
        G,
        Ends,
        Tiles,
        Y,
        DY,
        DG,
        N: tl.constexpr,
        K: tl.constexpr,
        SWE: tl.constexpr,
        SWN: tl.constexpr,
        SWK: tl.constexpr,
        ADD: tl.constexpr,
        B: tl.constexpr,
    ):
        pid = tl.program_id(0) * 3
        e = tl.load(Tiles + pid).to(tl.int64)
        start = tl.load(Ends + e - 1, e > 0, 0)
        end = tl.load(Ends + e)
        rows = start + tl.load(Tiles + pid + 1) * B + tl.arange(0, B)
        tile = tl.load(Tiles + pid + 2)
        cols = tile * B + tl.arange(0, B)
        src = tl.load(I + rows, rows < end, 0).to(tl.int64)
        dst = tl.load(J + rows, rows < end, 0).to(tl.int64)
        acc = tl.zeros((B, B), tl.float32)
        for t in range(0, K, 32):
            k = t + tl.arange(0, 32)
            x = tl.load(
                X + src[:, None] * K + k[None, :], (rows[:, None] < end) & (k[None, :] < K), 0.0
            )
            w = tl.load(
                W + e * SWE + cols[None, :] * SWN + k[:, None] * SWK,
                (k[:, None] < K) & (cols[None, :] < N),
                0.0,
            )
            acc = tl.dot(x, w, acc, input_precision="ieee")
        off = dst[:, None] * N + cols[None, :]
        mask = (rows[:, None] < end) & (cols[None, :] < N)
        if DG is not None:
            dy = tl.load(DY + off, mask, 0.0).to(tl.float32)
            tl.store(DG + rows * tl.cdiv(N, B) + tile, tl.sum(acc * dy, 1), rows < end)
        else:
            acc *= tl.load(G + rows, rows < end, 0.0).to(tl.float32)[:, None]
            if ADD:
                tl.atomic_add(Y + off, acc, mask, sem="relaxed")
            else:
                prev = tl.load(Y + off, mask, 0.0)
                tl.store(Y + off, prev + acc, mask)

    @triton.jit
    def weight_grad(
        X, DY, I, J, G, Ends, Active, DW, N: tl.constexpr, K: tl.constexpr, B: tl.constexpr
    ):
        e = tl.load(Active + tl.program_id(0))
        start = tl.load(Ends + e - 1, e > 0, 0)
        end = tl.load(Ends + e)
        n = tl.program_id(1) * B + tl.arange(0, B)
        k = tl.program_id(2) * B + tl.arange(0, B)
        acc = tl.zeros((B, B), tl.float32)
        for t in range(start, end, 32):
            rows = t + tl.arange(0, 32)
            i = tl.load(I + rows, rows < end, 0).to(tl.int64)
            j = tl.load(J + rows, rows < end, 0).to(tl.int64)
            g = tl.load(G + rows, rows < end, 0.0).to(tl.float32)
            x = tl.load(
                X + i[:, None] * K + k[None, :], (rows[:, None] < end) & (k[None, :] < K), 0.0
            )
            dy = tl.load(
                DY + j[None, :] * N + n[:, None], (rows[None, :] < end) & (n[:, None] < N), 0.0
            )
            acc = tl.dot((dy * g[None, :]).to(x.dtype), x, acc, input_precision="ieee")
        tl.store(
            DW + e * N * K + n[:, None] * K + k[None, :], acc, (n[:, None] < N) & (k[None, :] < K)
        )

    return project, weight_grad


def _launch(x, w, src, dst, g, counts, active, y, *, add, dy=None, dg=None):
    n, k = w.shape[1:]
    tiles = build_active_tile_worklist(counts, null_experts=~active, out_features=n)
    if tiles.numel():
        with torch.cuda.device(x.device):
            _kernels()[0][(len(tiles),)](
                x,
                w,
                src,
                dst,
                g,
                counts.cumsum(0),
                tiles,
                y,
                dy,
                dg,
                n,
                k,
                w.stride(0),
                w.stride(1),
                w.stride(2),
                add,
                64,
            )


class _Indexed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, src, dst, g, counts, active, rows, unique):
        ctx.save_for_backward(x, w, src, dst, g, counts, active)
        ctx.unique = unique
        y = x.new_zeros((rows, w.shape[1]), dtype=torch.float32)
        _launch(x, w, src, dst, g, counts, active, y, add=True)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, w, src, dst, g, counts, active = ctx.saved_tensors
        dy = dy.contiguous()
        dx = dw = dg = None
        if ctx.needs_input_grad[0]:
            dx = torch.zeros_like(x, dtype=torch.float32)
            if ctx.unique:
                _launch(dy, w.mT, dst, src, g, counts, active, dx, add=False)
            elif src.numel():
                # Each inverse pass owns one contribution per input row, in stable expert order.
                order = src.argsort(stable=True)
                freq = torch.bincount(src.long(), minlength=len(x))
                rank = torch.arange(len(src), device=x.device) - (freq.cumsum(0) - freq)[src[order]]
                slot = torch.empty_like(rank).scatter_(0, order, rank)
                experts = torch.arange(len(w), device=x.device).repeat_interleave(
                    counts, output_size=len(src)
                )
                for i in range(int(freq.max())):
                    idx = torch.where(slot == i)[0]
                    local = torch.bincount(experts[idx], minlength=len(w))
                    _launch(dy, w.mT, dst[idx], src[idx], g[idx], local, active, dx, add=False)
            dx = dx.to(x.dtype)
        if ctx.needs_input_grad[1]:
            dw = torch.zeros_like(w, memory_format=torch.contiguous_format)
            ids = torch.where(active & (counts > 0))[0]
            if ids.numel():
                n, k = w.shape[1:]
                with torch.cuda.device(x.device):
                    _kernels()[1][(len(ids), (n + 63) // 64, (k + 63) // 64)](
                        x, dy, src, dst, g, counts.cumsum(0), ids, dw, n, k, 64
                    )
        if ctx.needs_input_grad[4]:
            partial = g.new_zeros((len(g), (w.shape[1] + 63) // 64), dtype=torch.float32)
            _launch(x, w, src, dst, g, counts, active, None, add=False, dy=dy, dg=partial)
            dg = partial.sum(1).to(g.dtype)
        return dx, dw, None, None, dg, None, None, None, None


def indexed_projection(
    x,
    w,
    src,
    dst,
    g,
    counts,
    rows,
    *,
    null=None,
    skip=True,
    elide=True,
    unique=False,
    use_triton=None,
):
    """Project expert-sorted routes with explicit source and destination row maps."""
    if (
        x.ndim != 2
        or w.ndim != 3
        or w.size(2) != x.size(1)
        or counts.shape != (len(w),)
        or src.ndim != 1
        or dst.shape != src.shape
        or g.shape != src.shape
        or any(t.device != x.device for t in (w, src, dst, g, counts))
        or any(t.dtype not in (torch.int32, torch.int64) for t in (src, dst, counts))
        or (
            null is not None
            and (null.shape != counts.shape or null.dtype != torch.bool or null.device != x.device)
        )
    ):
        raise ValueError("Invalid indexed projection operands or route metadata")
    torch._assert_async((counts >= 0).all() & (counts.sum() == len(src)), "Invalid group counts")
    torch._assert_async(
        ((src >= 0) & (src < len(x)) & (dst >= 0) & (dst < rows)).all(),
        "Indexed projection row outside operand",
    )
    if null is None:
        null = torch.zeros_like(counts, dtype=torch.bool)
    else:
        g = g.masked_fill(null.repeat_interleave(counts, output_size=len(src)), 0)
    active = ~null if skip else torch.ones_like(null)
    if not elide:
        x = x.index_select(0, src)
        src = torch.arange(len(src), device=x.device)
        unique = True
    if use_triton and not x.is_cuda:
        raise RuntimeError("Triton indexed projection requires CUDA.")
    if x.is_cuda and use_triton is not False:
        return _Indexed.apply(
            x.contiguous(),
            w,
            src.contiguous(),
            dst.contiguous(),
            g.contiguous(),
            counts.contiguous(),
            active.contiguous(),
            rows,
            unique,
        )
    # Empty slices retain zero gradients without reading inactive expert weights.
    out = x.new_zeros((rows, w.shape[1])) + (x[:0].sum() + w[:0].sum() + g[:0].sum())
    start = 0
    for e, length in enumerate(counts.tolist()):
        stop = start + length
        if length and active[e]:
            value = x.index_select(0, src[start:stop]) @ w[e].t()
            out = out.index_add(0, dst[start:stop], (value * g[start:stop, None]).to(x.dtype))
        start = stop
    return out


def scatter_tile_skip_moe(
    x,
    weight,
    ids,
    scores,
    null_experts,
    *,
    permutation_elision=True,
    tile_skip_null_experts=True,
    use_triton=None,
):
    if (
        x.ndim != 2
        or weight.ndim != 3
        or weight.size(2) != x.size(1)
        or ids.ndim != 2
        or ids.shape != scores.shape
        or len(ids) != len(x)
        or null_experts.shape != (len(weight),)
    ):
        raise ValueError("Expected tokens [T,I], weights [E,O,I], routes [T,K] and null mask [E].")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expert indices must be integers")
    flat = ids.flatten().long()
    counts = torch.bincount(flat, minlength=len(weight))
    if len(counts) != len(weight):
        raise ValueError("Expert index out of range.")
    order = flat.argsort(stable=True)
    from .routed_gemm import RoutedGroupLayout

    layout = RoutedGroupLayout(counts.cumsum(0), order, len(x), ids.size(1), len(weight))
    layout.validate(device=x.device, check_values=False)
    tokens = layout.assignment_rows // layout.top_k
    counts = layout.group_counts()
    return indexed_projection(
        x,
        weight,
        tokens,
        tokens,
        scores.flatten()[order],
        counts,
        len(x),
        null=null_experts,
        elide=permutation_elision,
        skip=tile_skip_null_experts,
        use_triton=use_triton,
    )
