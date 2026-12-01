"""LingBot's joint video/text layout for sparse attention."""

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
