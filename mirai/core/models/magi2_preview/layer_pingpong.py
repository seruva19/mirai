"""Single-stream MAGI-2 block scheduling for whole-layer packed weights."""

from contextlib import nullcontext
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

from .fused_norm_ops import mhc_saves_enabled


class _PingPongInputBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, anchor, residency, layer_id):
        ctx.residency, ctx.layer_id = residency, layer_id
        return x

    @staticmethod
    def backward(ctx, grad):
        ctx.residency.end_backward(ctx.layer_id)
        return grad, None, None, None


class _PingPongOutputBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residency, layer_id, previous, *writes):
        ctx.residency, ctx.layer_id, ctx.previous = residency, layer_id, previous
        return (x, *writes) if writes else x

    @staticmethod
    def backward(ctx, grad, *write_grads):
        if torch._C._autograd._get_current_graph_task_keep_graph():
            raise RuntimeError("layer_pingpong does not support retain_graph=True")
        ctx.residency.begin_backward(ctx.layer_id, ctx.previous)
        return grad, None, None, None, *write_grads


def _checkpoint_fn(layer, args, residency, layer_id, replay):
    recompute = False

    def run(x):
        nonlocal recompute
        if recompute and layer_id is not None:
            residency.assert_active(layer_id)
        with mhc_saves_enabled(recompute):
            recompute = True
            return layer(x, *args)

    if replay:
        from mirai.vendors.magi2_preview.model.magi2_preview import _with_checkpoint_routes

        return _with_checkpoint_routes(run)
    return run


def _block_forward(self, x, rope, varlen_handler, modality_dispatcher, cp_split_sizes, *, residual_replay=None):
    if residual_replay is not None:
        raise RuntimeError("layer_pingpong does not support residual replay")
    side = getattr(self, "_mirai_ladder_side", None)
    if side is not None and getattr(self, "_mirai_ladder_side_mode", "standalone") != "standalone":
        raise RuntimeError("layer_pingpong requires standalone ladder side tuning")
    residency = self._mirai_layer_residency
    args = (rope, varlen_handler, modality_dispatcher, cp_split_sizes)
    x = modality_dispatcher._permute(x.to(torch.bfloat16))
    if side is not None:
        state = side.init_state(x)
        width = side.config.hidden_size
    grad = side is None and torch.is_grad_enabled()
    checkpointed = grad and self.gradient_checkpointing
    residency.prime(self._pingpong_order[0])
    for index, layer in enumerate(self.layers):
        layer_id = self._pingpong_ids.get(index)
        if side is not None:
            scope = nullcontext() if layer_id is None else residency.forward_layer(
                layer_id, self._pingpong_neighbors[layer_id][1]
            )
            with scope, torch.no_grad():
                x = layer(x, *args).detach()
                tap = x if x.shape[-1] == width else x.unflatten(-1, (-1, width)).mean(dim=-2)
            state = side.tap(index, tap, state)
            continue
        if checkpointed:
            run = _checkpoint_fn(layer, args, residency, layer_id, self.checkpoint_route_replay)
        if layer_id is None:
            x = checkpoint(run, x, use_reentrant=False) if checkpointed else layer(x, *args)
            continue
        previous, following = self._pingpong_neighbors[layer_id]
        if grad:
            # A frozen prefix can leave the first input without a grad edge.
            anchor = None if x.requires_grad else x.new_zeros((), requires_grad=True)
            x = _PingPongInputBoundary.apply(x, anchor, residency, layer_id)
        with residency.forward_layer(layer_id, following):
            x = checkpoint(run, x, use_reentrant=False) if checkpointed else layer(x, *args)
        if grad:
            # Auxiliary losses must enter the same backward lease as the main activation.
            capture = getattr(self, "_mirai_sage_writes", None)
            if capture is None:
                x = _PingPongOutputBoundary.apply(x, residency, layer_id, previous)
            else:
                from dataclasses import replace

                key = f"block.layers.{index}.mlp"
                x, write = _PingPongOutputBoundary.apply(x, residency, layer_id, previous, capture[key].values)
                capture[key] = replace(capture[key], values=write)
    if side is not None:
        delta = side.finalize(state, target_dtype=x.dtype)
        x = (x.unflatten(-1, (-1, width)) + delta.unsqueeze(-2)).flatten(-2)
    return modality_dispatcher._inv_permute(x)


def install_layer_schedule(transformer, residency, dynamic_modules):
    block = transformer.block
    ids = {i: dynamic_modules[moe] for i, layer in enumerate(block.layers)
           for moe in layer.modules() if moe in dynamic_modules}
    order = list(ids.values())
    if not order or order != [*residency.host_slabs, *(residency.disk.sources if residency.disk else ())]:
        raise ValueError("Packed MoE layers do not match transformer block order")
    for module in block.modules():
        if hasattr(module, "_mirai_shared_overlap"):
            del module._mirai_shared_overlap
    transformer._mirai_layer_residency = block._mirai_layer_residency = residency
    block._pingpong_ids = ids
    block._pingpong_order = order
    block._pingpong_neighbors = dict(zip(order, zip([None] + order[:-1], order[1:] + [None])))
    block.forward = MethodType(_block_forward, block)
