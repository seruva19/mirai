"""Matrix sign via Polar Express (LoRA-Muon, arXiv:2606.12921, Appendix B)."""

from __future__ import annotations

import math

import torch

_POLAR_EXPRESS_COEFFICIENTS = (
    (7.2086, -15.5131, 9.0178),
    (3.9623, -2.5813, 0.4542),
    (3.9466, -2.5765, 0.4544),
    (3.8991, -2.5671, 0.4566),
    (3.7186, -2.5308, 0.4653),
    (3.1390, -2.3073, 0.4733),
    (2.1715, -1.5246, 0.3885),
    (1.8648, -1.2224, 0.3577),
)

_FIXED_POINT_NS_COEFFICIENTS = (1.875, -1.25, 0.375)


def matrix_sign_reference(matrix: torch.Tensor) -> torch.Tensor:
    """Return the rectangular matrix sign ``U @ Vh`` using an SVD oracle."""

    value = matrix.float()
    if int(torch.count_nonzero(value).item()) == 0:
        return torch.zeros_like(value)
    u, _, vh = torch.linalg.svd(value, full_matrices=False)
    return u @ vh


def matrix_sign_newton_schulz(matrix: torch.Tensor) -> torch.Tensor:
    """Appendix B.3 Polar-Express matrix-sign realization."""

    value = matrix.float()
    transposed = int(value.shape[-2]) > int(value.shape[-1])
    if transposed:
        value = value.mT
    norm = torch.linalg.matrix_norm(
        value,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    value = value / (norm + 1e-20)
    for a, b, c in _POLAR_EXPRESS_COEFFICIENTS:
        gram = value @ value.mT
        value = float(a) * value + (
            float(b) * gram + float(c) * (gram @ gram)
        ) @ value
    return value.mT if transposed else value


def matrix_sign_newton_schulz_batched(
    matrix: torch.Tensor,
    *,
    ns_steps: int = 5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Vectorized batched ``bmm`` Polar-Express matrix sign on ``[B, M, N]`` tensors.

    Always executes all 8 stage-specific Polar-Express polynomials (truncating
    them below 8 breaks convergence) and runs ``max(0, ns_steps - 8)`` extra
    fixed-point cubic Newton-Schulz refinement steps when requested.
    """

    if int(ns_steps) < 1:
        raise ValueError("LoRA-Muon-Hybrid ns_steps must be >= 1.")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("LoRA-Muon-Hybrid eps must be finite and > 0.")
    squeezed = matrix.ndim == 2
    value = matrix.float().unsqueeze(0) if squeezed else matrix.float()
    if value.ndim != 3:
        raise ValueError(
            "matrix_sign_newton_schulz_batched requires 2D or 3D tensors."
        )
    if int(value.shape[0]) == 0:
        return value.squeeze(0) if squeezed else value
    transposed = int(value.shape[-2]) > int(value.shape[-1])
    if transposed:
        value = value.mT.contiguous()
    else:
        value = value.contiguous()
    norm = torch.linalg.matrix_norm(
        value,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    zero = norm <= torch.finfo(value.dtype).tiny
    safe_denom = torch.where(zero, torch.ones_like(norm), norm + float(eps))
    value = torch.where(zero, torch.zeros_like(value), value / safe_denom)
    for a, b, c in _POLAR_EXPRESS_COEFFICIENTS:
        gram = torch.bmm(value, value.mT)
        gram_sq = torch.bmm(gram, gram)
        value = float(a) * value + torch.bmm(
            float(b) * gram + float(c) * gram_sq,
            value,
        )
    extra_steps = max(0, int(ns_steps) - len(_POLAR_EXPRESS_COEFFICIENTS))
    if extra_steps > 0:
        a_fp, b_fp, c_fp = _FIXED_POINT_NS_COEFFICIENTS
        for _ in range(extra_steps):
            gram = torch.bmm(value, value.mT)
            gram_sq = torch.bmm(gram, gram)
            value = a_fp * value + torch.bmm(
                b_fp * gram + c_fp * gram_sq,
                value,
            )
    value = torch.where(zero, torch.zeros_like(value), value)
    if transposed:
        value = value.mT
    return value.squeeze(0) if squeezed else value
