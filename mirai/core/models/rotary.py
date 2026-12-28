"""Differentiable split-half rotary embeddings for flattened video grids."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


def _triton_enabled(x, use_triton):
    return (use_triton is not False and triton is not None and x.is_cuda
            and torch.cuda.get_device_capability(x.device)[0] >= 8)


def _video_widths(dim):
    if dim >= 16 and dim % 16 == 0:
        return dim // 4, 3 * dim // 8, 3 * dim // 8
    return (dim,)


if triton is not None:

    @triton.jit
    def _rope_kernel(
        X,
        C,
        S,
        Y,
        TOTAL: tl.constexpr,
        HEADS: tl.constexpr,
        SEQ: tl.constexpr,
        ROWS: tl.constexpr,
        HALF: tl.constexpr,
        PHASE: tl.constexpr,
        WIDTHS: tl.constexpr,
        LOW_PRECISION: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lane = pair % HALF
        token = pair // (HEADS * HALF) % SEQ if ROWS != 1 else 0
        start = 0
        first_lane = lane
        span = HALF
        for width in tl.static_range(len(WIDTHS)):
            size = WIDTHS[width] // 2
            active = (lane >= start) & (lane < start + size)
            first_lane = tl.where(active, lane + start, first_lane)
            span = tl.where(active, size, span)
            start += size
        # Pair the unrotated suffix independently of the rotary prefix.
        if PHASE < HALF:
            first_lane = tl.where(lane < PHASE, first_lane, lane + PHASE)
            span = tl.where(lane < PHASE, span, HALF - PHASE)
        first = (pair // HALF) * (2 * HALF) + first_lane
        valid = pair < TOTAL
        left = tl.load(X + first, valid, 0).to(tl.float32)
        right = tl.load(X + first + span, valid, 0).to(tl.float32)
        rotated = valid & (lane < PHASE)
        cos = tl.load(C + token * PHASE + lane, rotated, 1)
        sin = tl.load(S + token * PHASE + lane, rotated, 0)
        if INVERSE:
            sin = -sin
        lc, rs, rc, ls = left * cos, right * sin, right * cos, left * sin
        if LOW_PRECISION and X.dtype.element_ty != tl.float32:
            lc = lc.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            rs = rs.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            rc = rc.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
            ls = ls.to(X.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)
        tl.store(Y + first, tl.where(rotated, lc - rs, left), valid)
        tl.store(Y + first + span, tl.where(rotated, rc + ls, right), valid)


def _launch_rotary(x, cos, sin, widths, low_precision, inverse=False):
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    _rope_kernel[(triton.cdiv(x.numel() // 2, 256),)](
        x.contiguous(),
        cos.float().contiguous(),
        sin.float().contiguous(),
        result,
        x.numel() // 2,
        x.shape[2],
        x.shape[1],
        cos.shape[0],
        x.shape[-1] // 2,
        cos.shape[-1],
        widths,
        low_precision,
        inverse,
        256,
        enable_fp_fusion=False,
    )
    return result


class _TritonRotaryFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, widths, low_precision, round_backward):
        ctx.save_for_backward(cos, sin)
        ctx.widths = widths
        ctx.round_backward = round_backward
        return _launch_rotary(x, cos, sin, widths, low_precision)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            dx = apply_rotary_emb_3d(grad, cos, -sin, widths=ctx.widths, use_triton=False, partial=True,
                                     low_precision=ctx.round_backward)
        else:
            dx = _launch_rotary(grad, cos, sin, ctx.widths, ctx.round_backward, inverse=True)
        return dx, None, None, None, None, None


def apply_rotary_emb_3d(x, cos, sin=None, *, widths=None, low_precision=False, use_triton=None, partial=False):
    """Rotate BSHD activations. Partial mode preserves the suffix and uses native product precision."""
    if sin is None:
        if not isinstance(cos, tuple) or len(cos) not in {2, 3}:
            raise ValueError("Supply both RoPE frequencies or a tuple of rotary phases")
        phases = cos
        cos, sin = phases[:2]
        if widths is None and len(phases) == 3:
            widths = phases[2]
    dim = x.shape[-1]
    widths = _video_widths(dim) if widths is None else tuple(widths)
    prefix = sum(widths) if partial else dim
    if not 0 < prefix <= dim or dim % 2 or sum(widths) != prefix or any(w < 2 or w % 2 for w in widths):
        raise ValueError("RoPE widths must partition the head into even, positive slices")
    if (
        x.ndim != 4
        or cos.ndim not in {2, 3}
        or cos.shape != sin.shape
        or cos.shape[-1] != prefix // 2
        or cos.shape[-2] not in {1, x.shape[1]}
    ):
        raise ValueError("RoPE frequencies must match the sequence and half-head dimensions")
    if cos.ndim == 3 and cos.shape[0] != x.shape[0]:
        raise ValueError("Batched RoPE frequencies must match the activation batch size")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("RoPE frequencies must be on the activation device")
    if (
        x.numel()
        and cos.ndim == 2
        and x.dtype in {torch.float32, torch.float16, torch.bfloat16}
        and _triton_enabled(x, use_triton)
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        if torch.is_grad_enabled() and x.requires_grad:
            return _TritonRotaryFunction.apply(x, cos, sin, widths, low_precision, partial and low_precision)
        return _launch_rotary(x, cos, sin, widths, low_precision)
    if partial and low_precision:
        left, right = x[..., :prefix].chunk(2, -1)
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return torch.cat((left * c - right * s, right * c + left * s, x[..., prefix:]), dim=-1)
    half_widths = [w // 2 for w in widths]
    cos = cos.float().unsqueeze(-2).split(half_widths, dim=-1)
    sin = sin.float().unsqueeze(-2).split(half_widths, dim=-1)
    results = []
    for axis, c, s in zip(x[..., :prefix].float().split(widths, dim=-1), cos, sin):
        left, right = axis.chunk(2, dim=-1)
        lc, rs, rc, ls = left * c, right * s, right * c, left * s
        if low_precision:
            lc, rs, rc, ls = (term.to(x.dtype).float() for term in (lc, rs, rc, ls))
        results.extend((lc - rs, rc + ls))
    if prefix < dim:
        results.append(x[..., prefix:])
    return torch.cat(results, dim=-1).to(x.dtype)
