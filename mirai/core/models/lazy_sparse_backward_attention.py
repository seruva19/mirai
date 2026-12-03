"""Selected-query backward for dense attention.

Gradient-mass selection and inverse-probability tail sampling follow
https://arxiv.org/abs/2610.31911. CUDA replay uses PyTorch fused SDPA:
https://pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch.autograd.function import once_differentiable


_CUDA_MASK_SCRATCH_BYTES = 64 * 1024 * 1024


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
            raise ValueError("Lazy attention requires auto or flex backend.")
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
    if grad_output.device.type not in {"cpu", "cuda"} or grad_output.ndim != 4:
        raise ValueError("Lazy attention requires CPU or CUDA BSHD output gradients.")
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
        draws = (torch.randint(0, bins, (batch, heads, blocks), generator=generator)
                 .to(device=grad_output.device, dtype=torch.float64) / bins)
    if draws.shape != scores.shape or draws.device != scores.device or not torch.isfinite(draws).all():
        raise ValueError("Lazy attention draws must be finite tensors matching block energies and device.")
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


def selected_block_vjp_cuda(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    policy: LazySparseBackwardPolicy,
    attn_mask: torch.Tensor | None,
    selection: BlockSelection,
    replay_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Replay compact per-head queries with fused SDPA and reduce shared K/V heads."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    batch, length, heads, qdim = query.shape
    key_length, kv_heads, vdim = key.shape[1], key.shape[2], value.shape[-1]
    needs = tuple(t.requires_grad for t in (query, key, value))
    row_weights = selection.weights.repeat_interleave(policy.block_size, dim=-1)[..., :length]
    selected = row_weights != 0
    count = int(selected.sum(dim=-1).max().item())
    if count == 0:
        return tuple(torch.zeros_like(t) if need else None for t, need in zip((query, key, value), needs))

    positions = torch.arange(length, device=query.device).view(1, 1, length)
    packed = torch.where(selected, positions, length).sort(dim=-1).values[..., :count]
    chunk_size = count
    expanded_mask = None
    if attn_mask is not None:
        expanded_mask = torch.broadcast_to(attn_mask, (batch, heads, length, key_length))
        padded_keys = ((key_length + 15) // 16) * 16
        item_size = torch.empty((), dtype=replay_dtype).element_size()
        # Account for the additive bias and simultaneous selected-mask copies.
        # A single Q row is rejected if it cannot fit this scratch bound.
        per_row = batch * heads * (padded_keys * item_size + key_length * (attn_mask.element_size() + 4))
        scratch_limit = _CUDA_MASK_SCRATCH_BYTES
        if per_row > scratch_limit:
            raise ValueError("Lazy attention mask scratch exceeds 64 MiB for one compact query row.")
        chunk_size = min(count, max(1, scratch_limit // per_row))

    dq_result = torch.zeros_like(query) if needs[0] else None
    dk_acc = (torch.zeros((batch, kv_heads, key_length, qdim), device=query.device, dtype=torch.float32)
              if needs[1] else None)
    dv_acc = (torch.zeros((batch, kv_heads, key_length, vdim), device=query.device, dtype=torch.float32)
              if needs[2] else None)
    # Each compact query head has an independent K/V VJP. Shared K/V heads
    # are reduced in FP32, after the fused per-head VJPs' replay-dtype rounding.
    groups = heads // kv_heads
    compact_key = key.permute(0, 2, 1, 3)
    compact_value = value.permute(0, 2, 1, 3)
    if groups > 1:
        head_index = torch.arange(heads, device=query.device) // groups
        compact_key = compact_key.index_select(1, head_index)
        compact_value = compact_value.index_select(1, head_index)
    # Merging batch and heads may copy for some strides; do it once per replay.
    compact_key = compact_key.to(replay_dtype).reshape(batch * heads, 1, key_length, qdim)
    compact_value = compact_value.to(replay_dtype).reshape(batch * heads, 1, key_length, vdim)
    for start in range(0, count, chunk_size):
        indices = packed[..., start:start + chunk_size]
        width = indices.shape[-1]
        active = indices != length
        b, h, slot = active.nonzero(as_tuple=True)
        token = indices[b, h, slot]
        # Advanced indexing reads only selected original Q and dO. Padded
        # slots remain synthetic zero rows, including heads with no selection.
        compact_query = torch.zeros((batch, heads, width, qdim), device=query.device, dtype=replay_dtype)
        compact_query[b, h, slot] = query[b, token, h].to(replay_dtype)
        upstream = torch.zeros((batch, heads, width, vdim), device=query.device, dtype=torch.float32)
        upstream[b, h, slot] = (grad_output[b, token, h].float()
                                * row_weights[b, h, token].float().unsqueeze(-1))

        bias = None
        if expanded_mask is not None:
            compact_mask = torch.zeros((batch, heads, width, key_length), device=query.device, dtype=torch.bool)
            compact_mask[b, h, slot] = expanded_mask[b, h, token].to(torch.bool)
            usable = active & compact_mask.any(dim=-1)
            compact_query.masked_fill_(~usable.unsqueeze(-1), 0)
            upstream.masked_fill_(~usable.unsqueeze(-1), 0)
            # Give an otherwise all-masked row one safe key and zero upstream.
            compact_mask[..., 0] |= ~usable
            bias_storage = torch.full((batch * heads, 1, width, padded_keys), -torch.inf,
                                      dtype=replay_dtype, device=query.device)
            bias = bias_storage[..., :key_length]
            bias.masked_fill_(compact_mask.reshape(batch * heads, 1, width, key_length), 0)
        upstream = upstream.to(replay_dtype)
        if not torch.isfinite(upstream).all():
            raise ValueError("Lazy attention inverse-probability weighting overflowed replay dtype.")

        replay_query = compact_query.reshape(batch * heads, 1, width, qdim)
        pieces = tuple(t.detach().requires_grad_(need) for t, need in
                       zip((replay_query, compact_key, compact_value), needs))
        backends = ([SDPBackend.EFFICIENT_ATTENTION] if bias is not None else
                    [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        try:
            # Replay uses the captured forward dtype regardless of the
            # autocast setting surrounding backward.
            with torch.enable_grad(), torch.autocast("cuda", enabled=False), sdpa_kernel(backends):
                replay = scaled_dot_product_attention(*pieces, attn_mask=bias, dropout_p=0.0)
                required = tuple(t for t, need in zip(pieces, needs) if need)
                results = iter(torch.autograd.grad(
                    replay, required, upstream.reshape(batch * heads, 1, width, vdim), allow_unused=True))
            dq, dk, dv = (next(results) if need else None for need in needs)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            raise RuntimeError("Lazy attention fused CUDA replay is unavailable for this dtype, "
                               "shape, mask, or PyTorch build; use a supported fused SDPA setup "
                               "or disable sparse backward.") from exc
        if dq is not None:
            dq = dq.reshape(batch, heads, width, qdim)
            dq_result[b, token, h] = dq[b, h, slot].to(query.dtype)
        if dk is not None:
            dk_acc.add_(dk.reshape(batch, kv_heads, groups, key_length, qdim).sum(dim=2, dtype=torch.float32))
        if dv is not None:
            dv_acc.add_(dv.reshape(batch, kv_heads, groups, key_length, vdim).sum(dim=2, dtype=torch.float32))
        # Release this chunk's graph and mask before allocating the next one.
        del replay, pieces, required, results, compact_query, replay_query, upstream, dq, dk, dv
        if expanded_mask is not None:
            del bias, bias_storage, compact_mask
    dk_result = None if dk_acc is None else dk_acc.permute(0, 2, 1, 3).to(key.dtype)
    dv_result = None if dv_acc is None else dv_acc.permute(0, 2, 1, 3).to(value.dtype)
    return dq_result, dk_result, dv_result


class _SelectedQueryAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, attn_mask, backend, self_attention, policy):
        from mirai.core.models.attention_backends import dispatch_attention

        ctx.backend, ctx.self_attention, ctx.policy = backend, self_attention, policy
        ctx.has_mask = attn_mask is not None
        ctx.save_for_backward(query, key, value, *(() if attn_mask is None else (attn_mask,)))
        if query.device.type == "cuda":
            ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
            ctx.replay_dtype = (torch.get_autocast_dtype("cuda") if ctx.autocast_enabled else query.dtype)
        output = dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                    self_attention=self_attention)
        if query.device.type == "cuda" and output.dtype != ctx.replay_dtype:
            raise ValueError("Lazy attention forward autocast dtype differs from its CUDA replay dtype.")
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors[:3]
        mask = ctx.saved_tensors[3] if ctx.has_mask else None
        selection = select_backward_blocks(grad_output, ctx.policy)
        if query.device.type == "cuda":
            grads = selected_block_vjp_cuda(query, key, value, grad_output, policy=ctx.policy,
                                           attn_mask=mask, selection=selection,
                                           replay_dtype=ctx.replay_dtype)
        else:
            if torch.is_autocast_enabled("cpu"):
                raise ValueError("Lazy attention CPU reference does not support autocast.")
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
    """Apply selected-query replay or preserve the original dense full-budget path."""
    from mirai.core.models.attention_backends import dispatch_attention

    policy.validate()
    if not training or not torch.is_grad_enabled():
        raise ValueError("Lazy attention is available only in grad-enabled training mode.")
    if policy.energy_fraction == 1:
        return dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                  self_attention=self_attention)
    if not any(t.requires_grad for t in (query, key, value)):
        return dispatch_attention(query, key, value, attn_mask=attn_mask, backend=backend,
                                  self_attention=self_attention)
    if query.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        raise ValueError("Lazy attention CPU reference does not support autocast.")
    if backend not in {"auto", "flex"}:
        raise ValueError("Lazy attention supports auto or flex attention only.")
    if any(t.device != query.device or t.ndim != 4 for t in (query, key, value)):
        raise ValueError("Lazy attention requires BSHD query, key and value on the same device.")
    if query.device.type not in {"cpu", "cuda"}:
        raise ValueError("Lazy attention requires a CPU or CUDA device.")
    if (query.shape[0] != key.shape[0] or key.shape[:3] != value.shape[:3]
            or query.shape[-1] != key.shape[-1] or not key.shape[2]
            or query.shape[2] % key.shape[2]
            or any(size == 0 for tensor in (query, key, value) for size in tensor.shape)):
        raise ValueError("Lazy attention received incompatible query and K/V head shapes.")
    if backend == "auto" and query.shape[2] != key.shape[2]:
        raise ValueError("Automatic attention does not support GQA in this path.")
    if query.device.type == "cuda":
        if torch.cuda.get_device_capability(query.device) < (8, 0):
            raise ValueError("Lazy attention fused CUDA replay requires SM80 or newer.")
        if any(t.stride(-1) != 1 for t in (query, key, value)):
            raise ValueError("Lazy attention CUDA tensors require contiguous head dimensions.")
        if (len({t.dtype for t in (query, key, value)}) != 1
                or query.dtype not in {torch.float16, torch.bfloat16, torch.float32}):
            raise ValueError("Lazy attention CUDA tensors require matching float16, bfloat16, or float32 dtypes.")
        if query.shape[-1] != value.shape[-1] or query.shape[-1] > 256 or query.shape[-1] % 8:
            raise ValueError("Lazy attention CUDA head dimensions must match, be multiples of 8, and at most 256.")
    if attn_mask is not None:
        if attn_mask.device != query.device or attn_mask.requires_grad:
            raise ValueError("Lazy attention requires a non-differentiable attention mask on the input device.")
        if backend != "auto":
            raise ValueError("Lazy attention masks require the auto backend.")
        try:
            target = (query.shape[0], query.shape[2], query.shape[1], key.shape[1])
            if torch.broadcast_shapes(attn_mask.shape, target) != target:
                raise ValueError("Attention mask cannot broadcast to B,H,Q,K.")
        except RuntimeError as exc:
            raise ValueError("Attention mask cannot broadcast to B,H,Q,K.") from exc
    return _SelectedQueryAttention.apply(query, key, value, attn_mask, backend, self_attention, policy)
