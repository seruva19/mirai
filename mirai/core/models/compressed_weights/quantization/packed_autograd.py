"""Autograd for packed grouped projections with pluggable matrix products."""

import torch

from ..packed.packed_stream_prefetch import save_packed_reuse, with_packed_reuse


class _PackedGroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, key, project_fn, forward_fn):
        save_packed_reuse(ctx)
        ctx.key = key
        ctx.project_fn = project_fn
        return forward_fn(x, key)

    @staticmethod
    @with_packed_reuse
    def backward(ctx, grad_output):
        return ctx.project_fn(grad_output, ctx.key, transposed=True), None, None, None


def packed_grouped_linear(x, key, project_fn, *, forward_fn=None):
    """Apply a frozen packed projection with an exact transpose callback."""
    if forward_fn is None:
        def forward_fn(value, name):
            return project_fn(value, name, transposed=False)
    return _PackedGroupedLinear.apply(x, key, project_fn, forward_fn)


def _silu_gate_backward(gate, up, grad):
    sigmoid = gate.sigmoid()
    return grad * up * sigmoid * (1 + gate * (1 - sigmoid)), grad * torch.nn.functional.silu(gate)


class PackedGroupedSwiGLU(torch.autograd.Function):
    """SwiGLU over frozen projections owned by a packed weight store."""

    @staticmethod
    def forward(ctx, x, offsets, project_fn, gate_up_key, activation, activation_backward, recompute, forward_fn):
        save_packed_reuse(ctx)
        ctx.project_fn = project_fn
        ctx.gate_up_key = gate_up_key
        ctx.activation = activation
        ctx.activation_backward = activation_backward
        ctx.recompute = recompute
        gate, up = PackedGroupedSwiGLU.gates(x, gate_up_key, forward_fn)
        hidden = activation(gate, up)
        if recompute:
            ctx.forward_fn = forward_fn
            ctx.save_for_backward(x, offsets)
        else:
            ctx.save_for_backward(gate, up)
        return forward_fn(hidden, "W_down")

    @staticmethod
    def gates(x, key, project):
        if key is not None:
            return project(x, key).chunk(2, dim=-1)
        return project(x, "W_gate"), project(x, "W_up")

    @staticmethod
    @with_packed_reuse
    def backward(ctx, grad_output):
        def transpose(value, key):
            return ctx.project_fn(value, key, transposed=True)

        if ctx.recompute:
            x, _offsets = ctx.saved_tensors
            gate, up = PackedGroupedSwiGLU.gates(x, ctx.gate_up_key, ctx.forward_fn)
        else:
            gate, up = ctx.saved_tensors
        grad_hidden = transpose(grad_output, "W_down")
        d_gate, d_up = ctx.activation_backward(gate, up, grad_hidden)
        if ctx.gate_up_key is None:
            dx = transpose(d_gate, "W_gate") + transpose(d_up, "W_up")
        else:
            dx = transpose(torch.cat((d_gate, d_up), dim=-1), ctx.gate_up_key)
        return dx, None, None, None, None, None, None, None


def packed_grouped_swiglu(
    x, offsets, project_fn, *, gate_up_key=None, activation=None, activation_backward=None,
    segmented_recompute=True, lora_fn=None, forward_fn=None,
):
    """Run packed SwiGLU, optionally checkpointing differentiable adapter deltas."""
    if activation is None:
        def activation(gate, up):
            return torch.nn.functional.silu(gate) * up

    if activation_backward is None:
        activation_backward = _silu_gate_backward
    if forward_fn is None:
        def forward_fn(value, key):
            return project_fn(value, key, transposed=False)

    if lora_fn is None:
        return PackedGroupedSwiGLU.apply(
            x, offsets, project_fn, gate_up_key, activation, activation_backward, segmented_recompute, forward_fn,
        )

    class Activation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate, up):
            ctx.save_for_backward(gate, up)
            return activation(gate, up)

        @staticmethod
        def backward(ctx, grad_output):
            return activation_backward(*ctx.saved_tensors, grad_output)

    def execute(rows, _offsets):
        def project(value, key):
            base = packed_grouped_linear(value, key, project_fn, forward_fn=forward_fn)
            delta = lora_fn(value, key)
            return base if delta is None else base + delta

        gate, up = PackedGroupedSwiGLU.gates(rows, gate_up_key, project)
        return project(Activation.apply(gate, up), "W_down")

    if segmented_recompute and torch.is_grad_enabled():
        from torch.utils.checkpoint import checkpoint

        return checkpoint(execute, x, offsets, use_reentrant=False)
    return execute(x, offsets)
