"""MAGI-2 uses one split across the complete rotary width."""

import torch

from mirai.core.models.rotary import apply_rotary_emb_3d
from mirai.vendors.magi2_preview.model.magi2_preview import apply_rotary_emb_torch


def magi2_rotary(x, cos, sin):
    packed = x.ndim == 3
    states = x.unsqueeze(0) if packed else x
    if (states.ndim != 4 or cos.shape != sin.shape or cos.ndim not in (2, 3)
            or states.shape[-1] % 2 or not 0 < cos.shape[-1] * 2 <= states.shape[-1] or cos.dtype != sin.dtype
            or cos.dtype not in (torch.float32, states.dtype)
            or (cos.ndim == 3 and cos.shape[0] != states.shape[0])):
        result = apply_rotary_emb_torch(states, cos, sin)
    else:
        if cos.ndim == 3 and cos.shape[0] == 1:
            cos, sin = cos[0], sin[0]
        # Eager multiplication promotes BF16 activations with FP32 phases.
        dtype = torch.promote_types(states.dtype, cos.dtype)
        result = apply_rotary_emb_3d(states.to(dtype), cos, sin, widths=(2 * cos.shape[-1],), partial=True,
                                     low_precision=dtype != torch.float32)
    return result.squeeze(0) if packed else result
