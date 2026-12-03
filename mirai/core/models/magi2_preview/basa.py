"""MAGI-2 packed layout and native sink-aware sparse attention."""

from contextlib import contextmanager
import math

import torch

from mirai.core.models.basa_attention import basa_attention, coordinate_layout


def magi2_basa_layout(coordinates, modalities, cu_seqlens):
    return coordinate_layout(coordinates, modalities, cu_seqlens, video_modality=0)


def magi2_basa_attention(module, query, key, value, layout, cp_split_sizes):
    from mirai.vendors.magi2_preview.model.magi2_preview import VarlenHandler, flash_attn_with_sink

    def window_backend(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
        # The vendor torch softcap reference broadcasts a single KV head but
        # requires explicit replication for intermediate GQA group counts.
        if module.config.attn_softcap > 0 and 1 < k.shape[1] < q.shape[1]:
            factor = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(factor, dim=1), v.repeat_interleave(factor, dim=1)
        handler = VarlenHandler(cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        return flash_attn_with_sink(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), handler, cp_split_sizes,
            module.config.attn_softcap, module.sinks, module._mirai_attention_backend,
        )

    return basa_attention(
        query.squeeze(0), key.squeeze(0), value.squeeze(0), layout=layout,
        policy=module._mirai_basa_policy, layer=module._mirai_basa_layer,
        window_backend=window_backend,
    )


def bind_magi2_basa(transformer, policy):
    if getattr(transformer, "_mirai_block_sparse_policy", None) is not None:
        raise ValueError("MAGI-2 sparse attention cannot share another sparse binding.")
    transformer._mirai_basa_layout_factory = magi2_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index
        layer.attention._mirai_basa_execute = magi2_basa_attention


def magi2_block_sparse_attention(module, query, key, value, layout, cp_split_sizes):
    run = getattr(module, "_mirai_block_sparse_run", None)
    if run is None:
        raise ValueError("MAGI-2 block-sparse attention requires a clip-scoped inference run.")
    if (torch.is_grad_enabled() or query.ndim != 4 or key.ndim != 4 or value.ndim != 4
            or query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1
            or cp_split_sizes.numel() != 1 or int(cp_split_sizes.item()) != layout.tokens):
        raise ValueError("MAGI-2 block-sparse attention requires single-device packed inference.")
    softcap = float(module.config.attn_softcap)
    if not math.isfinite(softcap):
        raise ValueError("MAGI-2 attention softcap must be finite.")
    return run.attention(query.squeeze(0), key.squeeze(0), value.squeeze(0), layout=layout,
                         layer=module._mirai_block_sparse_layer, sink_logits=module.sinks,
                         softcap=max(softcap, 0.0))


def bind_magi2_block_sparse(transformer, policy):
    if policy.selector != "none":
        raise ValueError("MAGI-2 block-sparse attention supports only the built-in selectors.")
    layers = tuple(transformer.block.layers)
    if (not layers or getattr(transformer, "_mirai_basa_layout_factory", None) is not None
            or any(getattr(layer.attention, "_mirai_basa_execute", None) is not None
                   or getattr(layer.attention, "_mirai_attention_backend", None) is not None
                   for layer in layers)):
        raise ValueError("MAGI-2 block-sparse attention requires an unshared automatic backend.")
    transformer._mirai_basa_layout_factory = magi2_basa_layout
    transformer._mirai_block_sparse_policy = policy
    for index, layer in enumerate(layers):
        layer.attention._mirai_block_sparse_layer = index
        layer.attention._mirai_basa_execute = magi2_block_sparse_attention


@contextmanager
def bind_magi2_block_sparse_run(transformer, seed):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    policy = getattr(transformer, "_mirai_block_sparse_policy", None)
    layers = tuple(transformer.block.layers)
    if (policy is None or getattr(transformer, "_mirai_block_sparse_run", None) is not None
            or any(getattr(layer.attention, "_mirai_block_sparse_run", None) is not None
                   or getattr(layer.attention, "_mirai_basa_execute", None) is not magi2_block_sparse_attention
                   for layer in layers)):
        raise ValueError("MAGI-2 block-sparse attention requires an unshared configured inference run.")
    run = BlockSparseRun(policy, seed)
    transformer._mirai_block_sparse_run = run
    try:
        for layer in layers:
            layer.attention._mirai_block_sparse_run = run
        yield run
    finally:
        for layer in layers:
            if getattr(layer.attention, "_mirai_block_sparse_run", None) is run:
                del layer.attention._mirai_block_sparse_run
        if getattr(transformer, "_mirai_block_sparse_run", None) is run:
            del transformer._mirai_block_sparse_run
        run.clear()
