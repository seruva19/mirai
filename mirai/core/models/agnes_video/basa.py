"""Agnes packed video/audio/text layout for sparse attention."""

from mirai.core.models.basa_attention import coordinate_layout


def agnes_basa_layout(coordinates, modalities, cu_seqlens):
    return coordinate_layout(coordinates, modalities, cu_seqlens, video_modality=0)


def bind_agnes_basa(transformer, policy):
    transformer._mirai_basa_layout_factory = agnes_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index
