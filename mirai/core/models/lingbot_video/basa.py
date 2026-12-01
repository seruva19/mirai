"""LingBot's joint video/text layout for sparse attention."""

from contextlib import contextmanager

import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample


def lingbot_basa_layout(grid, text_lengths, text_width, attention_mask, *, device):
    video_count = grid[0] * grid[1] * grid[2]
    packed = len(text_lengths) > 1
    samples = []
    start = 0
    for batch, text_length in enumerate(text_lengths):
        count = text_length if packed else text_width
        video = torch.arange(start, start + video_count, device=device)
        text = torch.arange(start + video_count, start + video_count + count, device=device)
        keys = text
        if not packed and attention_mask is not None:
            keys = text[attention_mask[batch].bool()]
        samples.append(BasaSample(video, text, keys, tuple(grid)))
        start += video_count + count
    return BasaLayout(tuple(samples), start)


def bind_lingbot_basa(transformer, policy):
    transformer._mirai_basa_layout_factory = lingbot_basa_layout
    for index, block in enumerate(transformer.blocks):
        block.attn._mirai_basa_policy = policy
        block.attn._mirai_basa_layer = index


@contextmanager
def bind_lingbot_sparse_cache(transformer, controller):
    """Bind one run to the existing joint-token layout without persisting it."""
    if getattr(transformer, "_mirai_sparse_cache_active", False):
        raise ValueError("Sparse-cache inference on a pipeline must be serialized.")
    if getattr(transformer, "_mirai_basa_layout_factory", None) is not None:
        raise ValueError("Sparse-cache coupling cannot share the BASA attention binding.")
    absent = object()
    originals = []

    def bind(target, name, value):
        originals.append((target, name, getattr(target, name, absent)))
        setattr(target, name, value)

    bind(transformer, "_mirai_sparse_cache_active", True)
    try:
        if not controller.exact_dense:
            bind(transformer, "_mirai_basa_layout_factory", lingbot_basa_layout)
            for index, block in enumerate(transformer.blocks):
                bind(block.attn, "_mirai_sparse_cache", controller)
                bind(block.attn, "_mirai_sparse_cache_layer", index)
                bind(block.attn, "_mirai_basa_layout", None)
        yield
    finally:
        for target, name, original in reversed(originals):
            if original is absent:
                delattr(target, name)
            else:
                setattr(target, name, original)
        controller.reset()
