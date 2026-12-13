"""Bounded score tiles for packed MAGI-2 attention with trainable sinks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable


def _tiles(length, size):
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def _heads(tensor, rows, heads):
    # Fold grouped queries into the row dimension without repeating K or V.
    return tensor[rows].transpose(0, 1).float().reshape(heads, -1, tensor.shape[-1])


def _scores(query, key, cap):
    logits = torch.bmm(query, key.transpose(1, 2)).mul_(query.shape[-1] ** -0.5)
    if cap > 0:
        logits.div_(cap).tanh_().mul_(cap)
    return logits


class _DocumentAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, cap, size):
        heads, kv = q.shape[1], k.shape[1]
        output = torch.zeros_like(q, dtype=torch.float32)
        lse = q.new_full(q.shape[:2], -torch.inf, dtype=torch.float32)
        with torch.autocast(q.device.type, enabled=False):
            for rows in _tiles(len(q), size):
                query = _heads(q, rows, kv)
                n = rows.stop - rows.start
                acc = torch.zeros_like(query)
                if sink is None:
                    maximum = query.new_full((*query.shape[:2], 1), -torch.inf)
                    total = torch.zeros_like(maximum)
                else:
                    maximum = sink[:, None].expand(heads, n).reshape(kv, -1, 1)
                    total = torch.ones_like(maximum)
                for cols in _tiles(len(k), size):
                    scores = _scores(query, _heads(k, cols, kv), cap)
                    updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                    correction = (maximum - updated).exp_()
                    weights = scores.sub_(updated).exp_()
                    total.mul_(correction).add_(weights.sum(-1, keepdim=True))
                    acc.mul_(correction).baddbmm_(weights, _heads(v, cols, kv))
                    maximum = updated
                if len(k):
                    output[rows] = acc.div_(total).view(heads, n, -1).transpose(0, 1)
                    lse[rows] = (maximum + total.log_()).view(heads, n).T
        ctx.save_for_backward(q, k, v, sink, output, lse)
        ctx.size, ctx.cap = size, cap
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, sink, output, lse = ctx.saved_tensors
        heads, kv = q.shape[1], k.shape[1]
        dq, dk, dv = (torch.zeros_like(x, dtype=torch.float32) for x in (q, k, v))
        ds = torch.zeros_like(sink) if sink is not None else None
        with torch.autocast(q.device.type, enabled=False):
            for rows in _tiles(len(q) if len(k) else 0, ctx.size):
                n = rows.stop - rows.start
                query = _heads(q, rows, kv)
                dy = _heads(grad, rows, kv)
                delta = (dy * _heads(output, rows, kv)).sum(-1, keepdim=True)
                norm = lse[rows].T.reshape(kv, -1, 1)
                if ds is not None:
                    sink_prob = (sink[:, None] - lse[rows].T).exp_()
                    ds.sub_((sink_prob * delta.view(heads, n)).sum(1))
                grad_q = torch.zeros_like(query)
                for cols in _tiles(len(k), ctx.size):
                    key = _heads(k, cols, kv)
                    scores = _scores(query, key, ctx.cap)
                    prob = (scores - norm).exp_()
                    dv[cols].transpose(0, 1).baddbmm_(prob.transpose(1, 2), dy)
                    grad_scores = torch.bmm(dy, _heads(v, cols, kv).transpose(1, 2))
                    grad_scores.sub_(delta).mul_(prob)
                    if ctx.cap > 0:
                        grad_scores.mul_(scores.div_(ctx.cap).square_().neg_().add_(1))
                    grad_scores.mul_(query.shape[-1] ** -0.5)
                    grad_q.baddbmm_(grad_scores, key)
                    dk[cols].transpose(0, 1).baddbmm_(grad_scores.transpose(1, 2), query)
                dq[rows] = grad_q.view(heads, n, -1).transpose(0, 1)
        return dq.to(q), dk.to(k), dv.to(v), ds, None, None


def _bounds(offsets, tokens):
    if offsets.ndim != 1 or offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("Packed attention requires one-dimensional integer offsets.")
    values = offsets.tolist()
    if len(values) < 2 or values[0] != 0 or values[-1] != tokens or any(
        a > b for a, b in zip(values, values[1:])
    ):
        raise ValueError("Invalid packed attention boundaries.")
    return [slice(a, b) for a, b in zip(values, values[1:])]


@dataclass(frozen=True)
class Magi2TiledAttentionBackend:
    tile_size: int

    def __post_init__(self):
        if type(self.tile_size) is not int or not 1 <= self.tile_size <= 1024:
            raise ValueError("attention_tile_size must be an integer in [1, 1024] when enabled.")

    def estimate_traffic(self, q, k, v, *, cu_seqlens_q, cu_seqlens_k):
        """Logical K/V operand reads and FP32 score storage, excluding allocator and library workspaces."""
        from .flex_attention import _packed_qkv

        q, k, v = _packed_qkv(q, k, v)
        queries = _bounds(cu_seqlens_q, len(q))
        keys = _bounds(cu_seqlens_k, len(k))
        size = self.tile_size
        kv_bytes = k.shape[1] * k.shape[2] * (k.element_size() + v.element_size())
        reads = repeats = score_elements = tiles = 0
        for a, b in zip(queries, keys, strict=True):
            nq, nk = a.stop - a.start, b.stop - b.start
            passes = (nq + size - 1) // size
            tiles += passes * ((nk + size - 1) // size)
            reads += passes * nk * kv_bytes
            repeats += max(0, passes - 1) * nk * kv_bytes
            score_elements = max(score_elements, q.shape[1] * min(nq, size) * min(nk, size))
        return {
            "tiles_per_pass": tiles,
            "kv_read_bytes_per_pass": reads,
            "kv_reread_bytes_per_pass": repeats,
            "largest_score_tile_bytes": 4 * score_elements,
            "saved_output_and_lse_bytes": 4 * (q.numel() + len(q) * q.shape[1]),
        }

    def execute(self, q, k, v, *, cu_seqlens_q, cu_seqlens_k, softcap, sink):
        from .flex_attention import _packed_qkv, _sink_log_denominator

        q, k, v = _packed_qkv(q, k, v)
        if not k.shape[1] or not q.shape[1] or q.shape[1] % k.shape[1] or q.shape[-1] != k.shape[-1]:
            raise ValueError("Incompatible packed attention heads or widths.")
        queries = _bounds(cu_seqlens_q, len(q))
        keys = queries if cu_seqlens_q is cu_seqlens_k and len(q) == len(k) else _bounds(cu_seqlens_k, len(k))
        if len(queries) != len(keys):
            raise ValueError("Packed query and key document counts differ.")
        logits = _sink_log_denominator(sink, heads=q.shape[1]) if sink is not None and sink.numel() else None
        outputs = [
            _DocumentAttention.apply(
                q[a].to(v.dtype), k[b].to(v.dtype), v[b], logits, float(softcap), self.tile_size,
            ).to(q.dtype)
            for a, b in zip(queries, keys, strict=True)
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
