"""Selected-query backward reference for dense attention.

Gradient-mass selection and inverse-probability tail sampling follow
https://arxiv.org/abs/2610.31911. This eager CPU oracle is not a GPU kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch.autograd.function import once_differentiable


@dataclass(frozen=True)
class LazySparseBackwardPolicy:
    energy_fraction: float = 0.9
    tail_probability: float = 0.25
    block_size: int = 128
    seed: int = 0

    @classmethod
    def from_training_config(cls, config) -> "LazySparseBackwardPolicy":
        training = config.training
        policy = cls(energy_fraction=training.lazy_sparse_attention_energy_fraction,
                     tail_probability=training.lazy_sparse_attention_tail_probability,
                     block_size=training.lazy_sparse_attention_block_size).validate()
        if (str(training.gradient_checkpointing).strip().lower() not in {"off", "false", "0"}
                or training.compile or training.moe_token_chunk_size
                or training.activation_cpu_offload or training.activation_compression
                or str(config.memory.activation_checkpointing_policy).lower() != "none"
                or config.optimizer.in_backward_expert_step):
            raise ValueError("Lazy attention requires checkpointing, compile, token chunking, "
                             "activation hooks and in-backward expert updates disabled.")
        if policy.energy_fraction < 1 and str(config.model.attention_backend).strip().lower() not in {"auto", "flex"}:
            raise ValueError("Lazy attention CPU reference requires auto or flex backend.")
        return policy

    def validate(self) -> "LazySparseBackwardPolicy":
        if not math.isfinite(self.energy_fraction) or not 0 <= self.energy_fraction <= 1:
            raise ValueError("Lazy attention energy fraction must be finite and in [0, 1].")
        if not math.isfinite(self.tail_probability) or not 0 < self.tail_probability <= 1:
            raise ValueError("Lazy attention tail probability must be finite and in (0, 1].")
        if type(self.block_size) is not int or self.block_size <= 0:
            raise ValueError("Lazy attention block size must be a positive integer.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Lazy attention seed must be an integer in [0, 2**63).")
        return self

    def next_seed(self) -> "LazySparseBackwardPolicy":
        # The training checkpoint owns the CPU RNG state. Draw once in forward,
        # then keep this seed on the autograd context for deterministic replay.
        return replace(self, seed=int(torch.randint(0, 2**63 - 1, ()).item()))


@dataclass(frozen=True)
class BlockSelection:
    heavy: torch.Tensor
    weights: torch.Tensor


def select_backward_blocks(
    grad_output: torch.Tensor,
    policy: LazySparseBackwardPolicy,
    *,
    draws: torch.Tensor | None = None,
) -> BlockSelection:
    """Select per-(batch, head) query blocks; each tail block has positive inclusion."""
    policy.validate()
    if grad_output.device.type != "cpu" or grad_output.ndim != 4:
        raise ValueError("The selected-query reference requires CPU BSHD output gradients.")
    if not torch.isfinite(grad_output).all():
        raise ValueError("Lazy attention requires finite output gradients.")
    batch, length, heads, _ = grad_output.shape
    if not batch or not length or not heads:
        raise ValueError("Lazy attention requires nonempty batches, queries, and heads.")
    blocks = (length + policy.block_size - 1) // policy.block_size
    scores = torch.stack([
        grad_output[:, start:start + policy.block_size].double().square().sum(dim=(1, 3))
        for start in range(0, length, policy.block_size)
    ], dim=-1)
    if not torch.isfinite(scores).all():
        raise ValueError("Lazy attention block energy overflowed.")
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ordered = scores.gather(-1, order)
    previous_mass = ordered.cumsum(-1) - ordered
    selected_sorted = (previous_mass < policy.energy_fraction * ordered.sum(-1, keepdim=True))
    heavy = torch.zeros_like(selected_sorted).scatter(-1, order, selected_sorted)
    # Integer draws make the actual inclusion probability exact even for a
    # requested probability smaller than the random float's resolution.
    bins = 2**16
    threshold = max(1, min(bins, math.ceil(policy.tail_probability * bins)))
    probability = threshold / bins
    if draws is None:
        generator = torch.Generator(device="cpu").manual_seed(policy.seed)
        draws = torch.randint(0, bins, (batch, heads, blocks), generator=generator).double() / bins
    if draws.shape != scores.shape or draws.device.type != "cpu" or not torch.isfinite(draws).all():
        raise ValueError("Lazy attention draws must be finite CPU tensors matching block energies.")
    if (draws < 0).any() or (draws >= 1).any():
        raise ValueError("Lazy attention draws must lie in [0, 1).")
    weights = torch.where(heavy, 1.0, (draws < probability).double() / probability)
    return BlockSelection(heavy=heavy, weights=weights)


def selected_block_vjp(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    policy: LazySparseBackwardPolicy,
    backend: str,
    self_attention: bool,
    attn_mask: torch.Tensor | None,
    selection: BlockSelection,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Replay selected original query ranges, accumulating shared K/V head VJPs."""
    from mirai.core.models.attention_backends import dispatch_attention

    batch, length, heads, _ = query.shape
    kv_heads = key.shape[2]
    mask = None if attn_mask is None else torch.broadcast_to(
        attn_mask.to(torch.bool), (batch, heads, length, key.shape[1])
    )
    needs = tuple(t.requires_grad for t in (query, key, value))
    grads = [torch.zeros_like(t) if need else None for t, need in zip((query, key, value), needs)]
    for b in range(batch):
        for h in range(heads):
            kv_h = h // (heads // kv_heads)
            for block, start in enumerate(range(0, length, policy.block_size)):
                weight = float(selection.weights[b, h, block])
                if weight == 0:
                    continue
                end = min(start + policy.block_size, length)
                pieces = (query[b:b + 1, start:end, h:h + 1],
                          key[b:b + 1, :, kv_h:kv_h + 1],
                          value[b:b + 1, :, kv_h:kv_h + 1])
                with torch.enable_grad():
                    pieces = tuple(t.detach().requires_grad_(need) for t, need in zip(pieces, needs))
                    output = dispatch_attention(
                        *pieces, backend=backend,
                        self_attention=self_attention,
                        attn_mask=None if mask is None else mask[b:b + 1, h:h + 1, start:end],
                    )
                    upstream = grad_output[b:b + 1, start:end, h:h + 1] * weight
                    if not torch.isfinite(upstream).all():
                        raise ValueError("Lazy attention inverse-probability weighting overflowed.")
                    selected = tuple(t for t, need in zip(pieces, needs) if need)
                    results = iter(torch.autograd.grad(output, selected, upstream, allow_unused=True))
                dq, dk, dv = (next(results) if need else None for need in needs)
                if dq is not None:
                    grads[0][b:b + 1, start:end, h:h + 1] += dq
                if dk is not None:
                    grads[1][b:b + 1, :, kv_h:kv_h + 1] += dk
                if dv is not None:
                    grads[2][b:b + 1, :, kv_h:kv_h + 1] += dv
    return tuple(grads)


class _SelectedQueryAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, attn_mask, backend, self_attention, policy):
        from mirai.core.models.attention_backends import dispatch_attention

        ctx.backend, ctx.self_attention, ctx.policy = backend, self_attention, policy
        ctx.has_mask = attn_mask is not None
        ctx.save_for_backward(query, key, value, *(() if attn_mask is None else (attn_mask,)))
        return dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                  self_attention=self_attention)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if torch.is_autocast_enabled("cpu"):
            raise ValueError("Lazy attention CPU reference does not support autocast.")
        query, key, value = ctx.saved_tensors[:3]
        mask = ctx.saved_tensors[3] if ctx.has_mask else None
        selection = select_backward_blocks(grad_output, ctx.policy)
        grads = selected_block_vjp(query, key, value, grad_output, policy=ctx.policy,
                                   backend=ctx.backend, self_attention=ctx.self_attention,
                                   attn_mask=mask, selection=selection)
        return (*grads, None, None, None, None)


def lazy_sparse_backward_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    backend: str,
    self_attention: bool,
    policy: LazySparseBackwardPolicy,
    training: bool,
) -> torch.Tensor:
    """Apply the CPU reference or preserve the original dense full-budget path."""
    from mirai.core.models.attention_backends import dispatch_attention

    policy.validate()
    if not training or not torch.is_grad_enabled():
        raise ValueError("Lazy attention is available only in grad-enabled training mode.")
    if policy.energy_fraction == 1:
        return dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                  self_attention=self_attention)
    if query.device.type != "cpu":
        raise RuntimeError("Lazy attention has no sparse GPU backward executor.")
    if not any(t.requires_grad for t in (query, key, value)):
        return dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                  self_attention=self_attention)
    if torch.is_autocast_enabled("cpu"):
        raise ValueError("Lazy attention CPU reference does not support autocast.")
    if backend not in {"auto", "flex"}:
        raise ValueError("Lazy attention CPU reference supports auto or flex attention only.")
    if any(t.device != query.device or t.ndim != 4 for t in (query, key, value)):
        raise ValueError("Lazy attention requires CPU BSHD query, key and value tensors.")
    if (query.shape[0] != key.shape[0] or key.shape[:3] != value.shape[:3]
            or query.shape[-1] != key.shape[-1] or not key.shape[2]
            or query.shape[2] % key.shape[2]):
        raise ValueError("Lazy attention received incompatible query and K/V head shapes.")
    if backend == "auto" and query.shape[2] != key.shape[2]:
        raise ValueError("Automatic attention does not support GQA in this reference.")
    if attn_mask is not None:
        if attn_mask.device != query.device or attn_mask.requires_grad:
            raise ValueError("Lazy attention requires a non-differentiable CPU attention mask.")
        try:
            torch.broadcast_shapes(attn_mask.shape, (query.shape[0], query.shape[2], query.shape[1], key.shape[1]))
        except RuntimeError as exc:
            raise ValueError("Attention mask cannot broadcast to B,H,Q,K.") from exc
    return _SelectedQueryAttention.apply(query, key, value, attn_mask, backend, self_attention, policy)
