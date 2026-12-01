"""MAGI-2 packed layout and native sink-aware window execution."""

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
    transformer._mirai_basa_layout_factory = magi2_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index
        layer.attention._mirai_basa_execute = magi2_basa_attention
