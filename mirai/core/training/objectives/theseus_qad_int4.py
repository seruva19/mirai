"""Plain signed W4A4 reference for native selected-expert Theseus QAD.

The progressive objective follows https://arxiv.org/abs/2609.33601. This
reference quantizes routed expert projections only, using symmetric groups of
32 and straight-through gradients; it does not claim whole-model W4A4.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from mirai.core.models.compressed_weights.quantization.int4_quant import (
    dequantize_int4,
    quantize_int4,
)
from mirai.core.training.objectives.fp4_training_recipe import HybridFP4ExpertExecutor


class _PlainInt4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, activation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if (activation.ndim < 2 or weight.ndim != 2
                or activation.shape[-1] != weight.shape[-1]
                or activation.device != weight.device
                or not activation.is_floating_point() or not weight.is_floating_point()):
            raise ValueError("W4A4 linear requires matching floating activations and weights")
        x = activation.reshape(-1, activation.shape[-1])
        padding = (-x.shape[-1]) % 32
        xpad = F.pad(x, (0, padding))
        wpad = F.pad(weight, (0, padding))
        xc, xs = quantize_int4(xpad)
        wc, ws = quantize_int4(wpad)
        qx = dequantize_int4(xc, xs, xpad.shape, dtype=torch.float32, device=x.device)[..., :x.shape[-1]]
        qw = dequantize_int4(wc, ws, wpad.shape, dtype=torch.float32, device=weight.device)[..., :weight.shape[-1]]
        ctx.save_for_backward(xc, xs, wc, ws)
        ctx.xshape, ctx.wshape = tuple(activation.shape), tuple(weight.shape)
        ctx.xpadshape, ctx.wpadshape = tuple(xpad.shape), tuple(wpad.shape)
        ctx.xdtype, ctx.wdtype = activation.dtype, weight.dtype
        return F.linear(qx, qw).reshape(*activation.shape[:-1], weight.shape[0]).to(activation.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, Any]:
        xc, xs, wc, ws = ctx.saved_tensors
        dy = grad_output.reshape(-1, ctx.wshape[0]).float()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            qw = dequantize_int4(wc, ws, ctx.wpadshape, dtype=torch.float32, device=dy.device)[..., :ctx.wshape[-1]]
            dx = (dy @ qw).reshape(ctx.xshape).to(ctx.xdtype)
        if ctx.needs_input_grad[1]:
            qx = dequantize_int4(xc, xs, ctx.xpadshape, dtype=torch.float32, device=dy.device)[..., :ctx.wshape[-1]]
            dw = (dy.t() @ qx).to(ctx.wdtype)
        return dx, dw


def plain_int4_linear(activation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _PlainInt4Linear.apply(activation, weight)


class PlainInt4ExpertExecutor(HybridFP4ExpertExecutor):
    """Use W4A4 for all routed experts, updating only selected rows."""

    def __init__(self, *, layer: str, selected_ids: Sequence[int]) -> None:
        ids = tuple(int(value) for value in selected_ids)
        if not layer or not ids or min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError("W4A4 experts require a layer and unique non-negative expert ids")
        self.layer, self.selected_ids = layer, frozenset(ids)

    def linear(self, owner: Any, key: str, tokens: torch.Tensor, expert: int) -> torch.Tensor:
        weight = getattr(owner, key)[expert]
        if not owner.training or expert not in self.selected_ids:
            weight = weight.detach()
        return plain_int4_linear(tokens, weight)
