"""LoRA-Muon spectral descent on standard LoRA factor pairs.

The optimizer implements Algorithm 1 and the numerical realization in
Appendix B of LoRA-Muon (arXiv:2606.12921). Mirai's factors represent
``scale * lora_b @ lora_a``; the factor directions therefore include the
corresponding inverse-scale coordinate transform.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Literal

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"LoRA-Muon requires torch: {exc}")

from mirai.core.training.optim.lora_pairs import LoRAFactorPair
from mirai.core.training.optim.stochastic_rounding import (
    stochastic_round_bfloat16,
)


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

_INVERSE_ROOT_COEFFICIENTS = (
    (7.424865680309214, -18.39581635618996, 12.896720413604342),
    (3.4877256051546017, -2.3300436563986993, 0.4404692168431095),
    (2.7766085124882527, -2.070643152532662, 0.46302261050004967),
    (1.9913142104341506, -1.373936700681269, 0.3875934979568538),
    (1.8754637749479246, -1.2505152090010534, 0.37505152463617264),
    (1.874999066623701, -1.2499981332141676, 0.37499906659046633),
    (1.875, -1.25, 0.375),
)

_INVERSE_ROOT_EPSILON = 1e-5
_INVERSE_ROOT_GAMMA = 1.001
_FIXED_POINT_NS_COEFFICIENTS = (1.875, -1.25, 0.375)
_DEFAULT_MUON_RMS_TARGET = 0.2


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


def psd_inverse_sqrt_reference(psd: torch.Tensor) -> torch.Tensor:
    """Appendix B.4 inverse-root oracle evaluated with eigendecomposition."""

    value = psd.float()
    norm = torch.linalg.matrix_norm(
        value,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    zero = norm <= torch.finfo(value.dtype).tiny
    safe_norm = torch.where(zero, torch.ones_like(norm), norm)
    identity = torch.eye(
        int(value.shape[-1]),
        dtype=value.dtype,
        device=value.device,
    )
    normalized = value / safe_norm + _INVERSE_ROOT_EPSILON * identity
    eigenvalues, eigenvectors = torch.linalg.eigh(normalized)
    inverse_root = eigenvectors @ torch.diag_embed(
        eigenvalues.clamp_min(torch.finfo(value.dtype).tiny).rsqrt()
    ) @ eigenvectors.mT
    result = safe_norm.rsqrt() * inverse_root
    return torch.where(zero, torch.zeros_like(result), result)


def psd_inverse_sqrt_newton_schulz(psd: torch.Tensor) -> torch.Tensor:
    """Appendix B.4 seven-step polynomial inverse square root."""

    value = psd.float()
    norm = torch.linalg.matrix_norm(
        value,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    zero = norm <= torch.finfo(value.dtype).tiny
    safe_norm = torch.where(zero, torch.ones_like(norm), norm)
    identity = torch.eye(
        int(value.shape[-1]),
        dtype=value.dtype,
        device=value.device,
    )
    current_psd = value / safe_norm + _INVERSE_ROOT_EPSILON * identity
    inverse_root = identity.expand_as(current_psd).clone()
    gamma = _INVERSE_ROOT_GAMMA
    for a, b, c in _INVERSE_ROOT_COEFFICIENTS:
        squared = current_psd @ current_psd
        polynomial = (
            (float(a) / gamma) * identity
            + (float(b) / gamma**3) * current_psd
            + (float(c) / gamma**5) * squared
        )
        inverse_root = inverse_root @ polynomial
        polynomial_sq = polynomial @ polynomial
        current_psd = current_psd @ polynomial_sq
        current_psd = 0.5 * (current_psd + current_psd.mT)
    result = safe_norm.rsqrt() * inverse_root
    return torch.where(zero, torch.zeros_like(result), result)


def lora_muon_factor_directions(
    *,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    moment_a: torch.Tensor,
    moment_b: torch.Tensor,
    scale: float,
    numerical: Literal["newton_schulz", "reference"] = "newton_schulz",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the negative unit-learning-rate factor directions.

    Mirai stores ``A`` as ``[rank, in]`` and ``B`` as ``[out, rank]``.
    The paper uses two column-major factors, so its second factor and moment
    are represented here by the transpose of Mirai's ``A`` tensors.
    """

    if float(scale) <= 0.0 or not math.isfinite(float(scale)):
        raise ValueError("LoRA-Muon requires a finite positive LoRA scale.")
    inverse_root = (
        psd_inverse_sqrt_reference
        if numerical == "reference"
        else psd_inverse_sqrt_newton_schulz
    )
    matrix_sign = (
        matrix_sign_reference
        if numerical == "reference"
        else matrix_sign_newton_schulz
    )

    a = lora_a.float()
    b = lora_b.float()
    ma = moment_a.float()
    mb = moment_b.float()
    # Paper S_A belongs to Mirai B; paper S_B belongs to Mirai A.T.
    root_for_a = inverse_root(b.mT @ b)
    root_for_b = inverse_root(a @ a.mT)
    inverse_scale = 1.0 / float(scale)

    direction_b = (
        -0.5
        * inverse_scale
        * (matrix_sign(mb @ root_for_b) @ root_for_b)
    )
    paper_direction_a = (
        -0.5
        * inverse_scale
        * (matrix_sign(ma.mT @ root_for_a) @ root_for_a)
    )
    return paper_direction_a.mT, direction_b


@torch.no_grad()
def rebalance_lora_muon_gauge(
    *,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    moment_a: torch.Tensor,
    moment_b: torch.Tensor,
    alpha: float,
) -> float:
    """Apply Appendix B.1 scalar gauge rebalancing in place."""

    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("LoRA-Muon gauge-rebalance alpha must be in (0, 1].")
    norm_a = torch.linalg.matrix_norm(lora_a.float(), ord=2)
    norm_b = torch.linalg.matrix_norm(lora_b.float(), ord=2)
    if float(norm_a.item()) == 0.0 or float(norm_b.item()) == 0.0:
        return 1.0
    # Paper A is Mirai B and paper B is Mirai A.T.
    factor = float((norm_a / norm_b).pow(float(alpha) / 2.0).item())
    lora_a.div_(factor)
    lora_b.mul_(factor)
    moment_a.mul_(factor)
    moment_b.div_(factor)
    return factor


def estimate_lora_muon_state_bytes(
    pairs: Iterable[LoRAFactorPair],
    *,
    moment_dtype: torch.dtype = torch.float32,
) -> int:
    """Return exact persistent first-moment storage."""

    element_size = torch.empty((), dtype=moment_dtype).element_size()
    return sum(
        (pair.lora_a.numel() + pair.lora_b.numel()) * element_size
        for pair in pairs
    )


class LoRAMuon(torch.optim.Optimizer):
    """Algorithm 1 LoRA-Muon with optional scalar gauge rebalancing."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        pairs: Iterable[LoRAFactorPair],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        gauge_rebalance_interval: int = 0,
        gauge_rebalance_alpha: float = 1.0,
        stochastic_rounding: bool = False,
    ) -> None:
        if float(lr) < 0.0 or not math.isfinite(float(lr)):
            raise ValueError("LoRA-Muon lr must be finite and >= 0.")
        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError("LoRA-Muon momentum must be in [0, 1).")
        if float(weight_decay) < 0.0 or not math.isfinite(float(weight_decay)):
            raise ValueError("LoRA-Muon weight decay must be finite and >= 0.")
        if int(gauge_rebalance_interval) < 0:
            raise ValueError("LoRA-Muon gauge-rebalance interval must be >= 0.")
        if not 0.0 < float(gauge_rebalance_alpha) <= 1.0:
            raise ValueError("LoRA-Muon gauge-rebalance alpha must be in (0, 1].")
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
        }
        super().__init__(params, defaults)
        self.pairs = tuple(pairs)
        self.gauge_rebalance_interval = int(gauge_rebalance_interval)
        self.gauge_rebalance_alpha = float(gauge_rebalance_alpha)
        self.stochastic_rounding = bool(stochastic_rounding)
        self._validate_pairs()

    def _validate_pairs(self) -> None:
        grouped = {
            id(parameter): group
            for group in self.param_groups
            for parameter in group["params"]
        }
        expected: set[int] = set()
        for pair in self.pairs:
            expected.update({id(pair.lora_a), id(pair.lora_b)})
            if id(pair.lora_a) not in grouped or id(pair.lora_b) not in grouped:
                raise ValueError(
                    f"LoRA-Muon pair {pair.name!r} is absent from optimizer params."
                )
            group_a = grouped[id(pair.lora_a)]
            group_b = grouped[id(pair.lora_b)]
            for key in ("lr", "momentum", "weight_decay"):
                if group_a[key] != group_b[key]:
                    raise ValueError(
                        f"LoRA-Muon pair {pair.name!r} requires identical A/B {key}."
                    )
        if set(grouped) != expected:
            raise ValueError(
                "LoRA-Muon accepts only complete standard LoRA A/B pairs."
            )
        if not self.pairs:
            raise ValueError("LoRA-Muon found no LoRA factor pairs.")

    @staticmethod
    def _matrix_views(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor

    @staticmethod
    def _group_for(
        parameter: nn.Parameter,
        groups: list[dict[str, Any]],
    ) -> dict[str, Any]:
        for group in groups:
            if any(candidate is parameter for candidate in group["params"]):
                return group
        raise RuntimeError("LoRA-Muon parameter group disappeared.")

    @staticmethod
    def _initialize_state(pair: LoRAFactorPair, state: dict[str, Any]) -> None:
        state["step"] = torch.tensor(
            0,
            dtype=torch.int64,
            device=pair.lora_a.device,
        )
        state["moment_a"] = torch.zeros_like(
            pair.lora_a,
            dtype=torch.float32,
            device=pair.lora_a.device,
        )
        state["moment_b"] = torch.zeros_like(
            pair.lora_b,
            dtype=torch.float32,
            device=pair.lora_b.device,
        )

    def _copy_value(
        self,
        parameter: nn.Parameter,
        value: torch.Tensor,
    ) -> None:
        if self.stochastic_rounding and parameter.dtype == torch.bfloat16:
            parameter.copy_(stochastic_round_bfloat16(value.float()))
        else:
            parameter.copy_(
                value.to(device=parameter.device, dtype=parameter.dtype)
            )

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for pair in self.pairs:
            grad_a = pair.lora_a.grad
            grad_b = pair.lora_b.grad
            if grad_a is None and grad_b is None:
                continue
            if grad_a is None or grad_b is None:
                raise RuntimeError(
                    f"LoRA-Muon pair {pair.name!r} has only one factor gradient."
                )
            if grad_a.is_sparse or grad_b.is_sparse:
                raise RuntimeError("LoRA-Muon does not support sparse gradients.")
            group = self._group_for(pair.lora_a, self.param_groups)
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            if lr * weight_decay >= 1.0:
                raise RuntimeError(
                    "LoRA-Muon split weight decay requires lr * weight_decay < 1."
                )
            state = self.state[pair.lora_a]
            if not state:
                self._initialize_state(pair, state)
            state["step"].add_(1)
            step = int(state["step"].item())
            state["moment_a"].mul_(momentum).add_(
                grad_a.float(),
                alpha=1.0 - momentum,
            )
            state["moment_b"].mul_(momentum).add_(
                grad_b.float(),
                alpha=1.0 - momentum,
            )

            a_views = self._matrix_views(pair.lora_a)
            b_views = self._matrix_views(pair.lora_b)
            moment_a_views = self._matrix_views(state["moment_a"])
            moment_b_views = self._matrix_views(state["moment_b"])
            if (
                self.gauge_rebalance_interval > 0
                and step % self.gauge_rebalance_interval == 0
            ):
                for index in range(pair.batch_size):
                    rebalance_lora_muon_gauge(
                        lora_a=a_views[index],
                        lora_b=b_views[index],
                        moment_a=moment_a_views[index],
                        moment_b=moment_b_views[index],
                        alpha=self.gauge_rebalance_alpha,
                    )

            next_a = torch.empty_like(a_views, dtype=torch.float32)
            next_b = torch.empty_like(b_views, dtype=torch.float32)
            decay_scale = math.sqrt(1.0 - lr * weight_decay)
            inverse_decay_scale = 1.0 / decay_scale
            for index in range(pair.batch_size):
                direction_a, direction_b = lora_muon_factor_directions(
                    lora_a=a_views[index],
                    lora_b=b_views[index],
                    moment_a=moment_a_views[index],
                    moment_b=moment_b_views[index],
                    scale=pair.scale,
                )
                next_a[index].copy_(
                    decay_scale * a_views[index].float()
                    + lr * inverse_decay_scale * direction_a
                )
                next_b[index].copy_(
                    decay_scale * b_views[index].float()
                    + lr * inverse_decay_scale * direction_b
                )
            self._copy_value(
                pair.lora_a,
                next_a.squeeze(0) if pair.lora_a.ndim == 2 else next_a,
            )
            self._copy_value(
                pair.lora_b,
                next_b.squeeze(0) if pair.lora_b.ndim == 2 else next_b,
            )
        return loss

    def state_dict(self) -> dict[str, Any]:
        payload = super().state_dict()
        payload["mirai_lora_muon"] = {
            "version": 1,
            "gauge_rebalance_interval": self.gauge_rebalance_interval,
            "gauge_rebalance_alpha": self.gauge_rebalance_alpha,
            "stochastic_rounding": self.stochastic_rounding,
            "pairs": [pair.signature() for pair in self.pairs],
        }
        return payload

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        payload = dict(state_dict)
        metadata = payload.pop("mirai_lora_muon", None)
        if not isinstance(metadata, dict) or int(metadata.get("version", -1)) != 1:
            raise ValueError(
                "LoRA-Muon optimizer state metadata is missing or invalid."
            )
        if metadata.get("pairs") != [pair.signature() for pair in self.pairs]:
            raise ValueError("LoRA-Muon optimizer factor topology does not match.")
        if (
            int(metadata.get("gauge_rebalance_interval", -1))
            != self.gauge_rebalance_interval
            or float(metadata.get("gauge_rebalance_alpha", -1.0))
            != self.gauge_rebalance_alpha
        ):
            raise ValueError(
                "LoRA-Muon gauge-rebalance policy does not match checkpoint."
            )
        if (
            bool(metadata.get("stochastic_rounding", False))
            != self.stochastic_rounding
        ):
            raise ValueError(
                "LoRA-Muon stochastic-rounding policy does not match checkpoint."
            )

        saved_parameter_ids = [
            parameter_id
            for group in payload.get("param_groups", [])
            for parameter_id in group.get("params", [])
        ]
        current_parameters = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
        ]
        if len(saved_parameter_ids) != len(current_parameters):
            raise ValueError(
                "LoRA-Muon optimizer state parameter count does not match."
            )
        saved_state = payload.get("state", {})
        exact_moments: dict[int, dict[str, torch.Tensor]] = {}
        for pair in self.pairs:
            position = next(
                (
                    index
                    for index, parameter in enumerate(current_parameters)
                    if parameter is pair.lora_a
                ),
                None,
            )
            if position is None:
                raise ValueError(
                    f"LoRA-Muon pair {pair.name!r} is absent during state load."
                )
            pair_state = saved_state.get(saved_parameter_ids[position], {})
            exact_moments[id(pair.lora_a)] = {
                key: value.detach().clone()
                for key in ("moment_a", "moment_b")
                if isinstance((value := pair_state.get(key)), torch.Tensor)
            }
        super().load_state_dict(payload)
        for pair in self.pairs:
            state = self.state.get(pair.lora_a)
            if not state:
                continue
            for key, shape in (
                ("moment_a", tuple(pair.lora_a.shape)),
                ("moment_b", tuple(pair.lora_b.shape)),
            ):
                value = exact_moments[id(pair.lora_a)].get(key)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                    raise ValueError(
                        f"LoRA-Muon state {key!r} for {pair.name!r} "
                        "has incompatible shape."
                    )
                state[key] = value.to(
                    device=pair.lora_a.device,
                    dtype=torch.float32,
                )

    @property
    def estimated_state_bytes(self) -> int:
        return estimate_lora_muon_state_bytes(self.pairs)


def _is_hybrid_router_name(name: str) -> bool:
    key = str(name).lower()
    if "router" in key:
        return True
    parts = key.split(".")
    return "gate" in parts and any("moe" in part for part in parts)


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


def psd_inverse_sqrt_newton_schulz_batched(
    psd: torch.Tensor,
    *,
    ns_steps: int = 5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Vectorized batched ``bmm`` seven-step polynomial inverse square root."""

    if int(ns_steps) < 1:
        raise ValueError("LoRA-Muon-Hybrid ns_steps must be >= 1.")
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("LoRA-Muon-Hybrid eps must be finite and > 0.")
    squeezed = psd.ndim == 2
    value = psd.float().unsqueeze(0) if squeezed else psd.float()
    if value.ndim != 3:
        raise ValueError(
            "psd_inverse_sqrt_newton_schulz_batched requires 2D or 3D tensors."
        )
    if int(value.shape[0]) == 0:
        return value.squeeze(0) if squeezed else value
    norm = torch.linalg.matrix_norm(
        value,
        ord="fro",
        dim=(-2, -1),
        keepdim=True,
    )
    zero = norm <= torch.finfo(value.dtype).tiny
    safe_norm = torch.where(zero, torch.ones_like(norm), norm)
    dim = int(value.shape[-1])
    identity = torch.eye(dim, dtype=value.dtype, device=value.device).unsqueeze(0)
    reg_eps = max(_INVERSE_ROOT_EPSILON, float(eps))
    current_psd = value / safe_norm + reg_eps * identity
    inverse_root = identity.expand_as(current_psd).clone()
    gamma = _INVERSE_ROOT_GAMMA
    for a, b, c in _INVERSE_ROOT_COEFFICIENTS:
        squared = torch.bmm(current_psd, current_psd)
        polynomial = (
            (float(a) / gamma) * identity
            + (float(b) / gamma**3) * current_psd
            + (float(c) / gamma**5) * squared
        )
        inverse_root = torch.bmm(inverse_root, polynomial)
        polynomial_sq = torch.bmm(polynomial, polynomial)
        current_psd = torch.bmm(current_psd, polynomial_sq)
        current_psd = 0.5 * (current_psd + current_psd.mT)
    extra_steps = max(0, int(ns_steps) - len(_INVERSE_ROOT_COEFFICIENTS))
    if extra_steps > 0:
        a_fp, b_fp, c_fp = _FIXED_POINT_NS_COEFFICIENTS
        for _ in range(extra_steps):
            squared = torch.bmm(current_psd, current_psd)
            polynomial = (
                a_fp * identity
                + b_fp * current_psd
                + c_fp * squared
            )
            inverse_root = torch.bmm(inverse_root, polynomial)
            polynomial_sq = torch.bmm(polynomial, polynomial)
            current_psd = torch.bmm(current_psd, polynomial_sq)
            current_psd = 0.5 * (current_psd + current_psd.mT)
    result = safe_norm.rsqrt() * inverse_root
    result = torch.where(zero, torch.zeros_like(result), result)
    return result.squeeze(0) if squeezed else result


def lora_muon_factor_directions_batched(
    *,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    moment_a: torch.Tensor,
    moment_b: torch.Tensor,
    scale: float,
    ns_steps: int = 5,
    eps: float = 1e-8,
    rms_target: float = _DEFAULT_MUON_RMS_TARGET,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched ``bmm`` LoRA-Muon factor directions on ``[B, r, in]`` / ``[B, out, r]``."""

    if float(scale) <= 0.0 or not math.isfinite(float(scale)):
        raise ValueError("LoRA-Muon-Hybrid requires a finite positive LoRA scale.")
    if float(rms_target) <= 0.0 or not math.isfinite(float(rms_target)):
        raise ValueError("LoRA-Muon-Hybrid rms_target must be finite and > 0.")
    squeezed = lora_a.ndim == 2
    a = lora_a.float().unsqueeze(0) if squeezed else lora_a.float()
    b = lora_b.float().unsqueeze(0) if squeezed else lora_b.float()
    ma = moment_a.float().unsqueeze(0) if squeezed else moment_a.float()
    mb = moment_b.float().unsqueeze(0) if squeezed else moment_b.float()
    if int(a.shape[0]) == 0:
        empty_a = torch.zeros_like(a)
        empty_b = torch.zeros_like(b)
        return (
            (empty_a.squeeze(0), empty_b.squeeze(0))
            if squeezed
            else (empty_a, empty_b)
        )

    root_for_a = psd_inverse_sqrt_newton_schulz_batched(
        torch.bmm(b.mT, b),
        ns_steps=ns_steps,
        eps=eps,
    )
    root_for_b = psd_inverse_sqrt_newton_schulz_batched(
        torch.bmm(a, a.mT),
        ns_steps=ns_steps,
        eps=eps,
    )
    rms_scale = float(rms_target) / _DEFAULT_MUON_RMS_TARGET
    coeff = -0.5 * rms_scale / float(scale)

    direction_b = coeff * torch.bmm(
        matrix_sign_newton_schulz_batched(
            torch.bmm(mb, root_for_b),
            ns_steps=ns_steps,
            eps=eps,
        ),
        root_for_b,
    )
    paper_direction_a = coeff * torch.bmm(
        matrix_sign_newton_schulz_batched(
            torch.bmm(ma.mT, root_for_a),
            ns_steps=ns_steps,
            eps=eps,
        ),
        root_for_a,
    )
    direction_a = paper_direction_a.mT
    if squeezed:
        return direction_a.squeeze(0), direction_b.squeeze(0)
    return direction_a, direction_b


@torch.no_grad()
def rebalance_lora_muon_gauge_batched(
    *,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    moment_a: torch.Tensor,
    moment_b: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Vectorized Appendix B.1 scalar gauge rebalancing on ``[B, ...]`` views."""

    if not 0.0 < float(alpha) <= 1.0:
        raise ValueError("LoRA-Muon gauge-rebalance alpha must be in (0, 1].")
    norm_a = torch.linalg.matrix_norm(lora_a.float(), ord=2, dim=(-2, -1))
    norm_b = torch.linalg.matrix_norm(lora_b.float(), ord=2, dim=(-2, -1))
    valid = (norm_a > 0.0) & (norm_b > 0.0)
    safe_a = torch.where(valid, norm_a, torch.ones_like(norm_a))
    safe_b = torch.where(valid, norm_b, torch.ones_like(norm_b))
    factor = torch.where(
        valid,
        (safe_a / safe_b).pow(float(alpha) / 2.0),
        torch.ones_like(norm_a),
    )
    factor_3d = factor.view(-1, 1, 1)
    if bool(valid.any().item()):
        lora_a.div_(factor_3d.to(dtype=lora_a.dtype))
        lora_b.mul_(factor_3d.to(dtype=lora_b.dtype))
        moment_a.mul_(factor_3d.to(dtype=moment_a.dtype))
        moment_b.div_(factor_3d.to(dtype=moment_b.dtype))
    return factor


def estimate_lora_muon_hybrid_state_bytes(
    pairs: Iterable[LoRAFactorPair],
    adamw_params: Iterable[nn.Parameter],
    *,
    moment_dtype: torch.dtype = torch.float32,
) -> int:
    """Return exact persistent FP32 state storage for hybrid Muon + AdamW."""

    element_size = torch.empty((), dtype=moment_dtype).element_size()
    muon_bytes = estimate_lora_muon_state_bytes(pairs, moment_dtype=moment_dtype)
    adamw_bytes = sum(2 * int(param.numel()) * element_size for param in adamw_params)
    return int(muon_bytes + adamw_bytes)


class LoRAMuonHybrid(torch.optim.Optimizer):
    """Hybrid vectorized batched LoRA-Muon (2D/3D pairs) + built-in AdamW (residual)."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        pairs: Iterable[LoRAFactorPair] = (),
        named_params: Iterable[tuple[str, nn.Parameter]] = (),
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        rms_target: float = _DEFAULT_MUON_RMS_TARGET,
        weight_decay: float = 0.0,
        router_lr_scale: float = 1.0,
        adam_betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        gauge_rebalance_interval: int = 0,
        gauge_rebalance_alpha: float = 1.0,
        stochastic_rounding: bool = False,
        router_lr_scale_applied: bool = False,
    ) -> None:
        if float(lr) < 0.0 or not math.isfinite(float(lr)):
            raise ValueError("LoRA-Muon-Hybrid lr must be finite and >= 0.")
        if not 0.0 <= float(momentum) < 1.0:
            raise ValueError("LoRA-Muon-Hybrid momentum must be in [0, 1).")
        if int(ns_steps) < 1:
            raise ValueError("LoRA-Muon-Hybrid ns_steps must be >= 1.")
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError("LoRA-Muon-Hybrid eps must be finite and > 0.")
        if not math.isfinite(float(rms_target)) or float(rms_target) <= 0.0:
            raise ValueError("LoRA-Muon-Hybrid rms_target must be finite and > 0.")
        if float(weight_decay) < 0.0 or not math.isfinite(float(weight_decay)):
            raise ValueError("LoRA-Muon-Hybrid weight decay must be finite and >= 0.")
        if not math.isfinite(float(router_lr_scale)) or float(router_lr_scale) <= 0.0:
            raise ValueError("LoRA-Muon-Hybrid router_lr_scale must be finite and > 0.")
        if (
            len(adam_betas) != 2
            or not (0.0 <= float(adam_betas[0]) < 1.0)
            or not (0.0 <= float(adam_betas[1]) < 1.0)
        ):
            raise ValueError("LoRA-Muon-Hybrid adam_betas must be in [0, 1).")
        if not math.isfinite(float(adam_eps)) or float(adam_eps) <= 0.0:
            raise ValueError("LoRA-Muon-Hybrid adam_eps must be finite and > 0.")
        if int(gauge_rebalance_interval) < 0:
            raise ValueError(
                "LoRA-Muon-Hybrid gauge-rebalance interval must be >= 0."
            )
        if not 0.0 < float(gauge_rebalance_alpha) <= 1.0:
            raise ValueError(
                "LoRA-Muon-Hybrid gauge-rebalance alpha must be in (0, 1]."
            )

        self.pairs = tuple(pairs)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.eps = float(eps)
        self.rms_target = float(rms_target)
        self.router_lr_scale = float(router_lr_scale)
        self.adam_betas = (float(adam_betas[0]), float(adam_betas[1]))
        self.adam_eps = float(adam_eps)
        self.gauge_rebalance_interval = int(gauge_rebalance_interval)
        self.gauge_rebalance_alpha = float(gauge_rebalance_alpha)
        self.stochastic_rounding = bool(stochastic_rounding)

        name_by_id: dict[int, str] = {
            id(param): str(name) for name, param in named_params
        }
        for pair in self.pairs:
            name_by_id.setdefault(id(pair.lora_a), f"{pair.name}.lora_a")
            name_by_id.setdefault(id(pair.lora_b), f"{pair.name}.lora_b")

        raw_items = list(params)
        router_ids = frozenset(
            pid for pid, pname in name_by_id.items() if _is_hybrid_router_name(pname)
        )
        if (
            raw_items
            and not isinstance(raw_items[0], dict)
            and not router_lr_scale_applied
            and float(router_lr_scale) != 1.0
            and router_ids
        ):
            router_group: list[nn.Parameter] = []
            regular_group: list[nn.Parameter] = []
            for param in raw_items:
                if id(param) in router_ids:
                    router_group.append(param)
                else:
                    regular_group.append(param)
            grouped_input: list[dict[str, Any]] = []
            if regular_group:
                grouped_input.append({"params": regular_group, "lr": float(lr)})
            if router_group:
                grouped_input.append(
                    {"params": router_group, "lr": float(lr) * float(router_lr_scale)}
                )
            opt_input: Any = grouped_input
        else:
            opt_input = raw_items

        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "adam_betas": self.adam_betas,
            "adam_eps": self.adam_eps,
        }
        super().__init__(opt_input, defaults)
        self._param_name_by_id: dict[int, str] = dict(name_by_id)
        self.router_param_ids: frozenset[int] = router_ids
        self.muon_param_ids: frozenset[int] = frozenset()
        self.adamw_param_ids: frozenset[int] = frozenset()
        self._adamw_params: tuple[nn.Parameter, ...] = ()
        self._adamw_group_indices: tuple[int, ...] = ()
        self._validate_and_partition()

    def _validate_and_partition(self) -> None:
        grouped: dict[int, dict[str, Any]] = {}
        group_index_by_id: dict[int, int] = {}
        ordered_params: list[nn.Parameter] = []
        for group_idx, group in enumerate(self.param_groups):
            for parameter in group["params"]:
                pid = id(parameter)
                if pid in grouped:
                    raise ValueError(
                        "LoRA-Muon-Hybrid received duplicate parameter across groups."
                    )
                grouped[pid] = group
                group_index_by_id[pid] = group_idx
                ordered_params.append(parameter)

        muon_ids: set[int] = set()
        for pair in self.pairs:
            id_a = id(pair.lora_a)
            id_b = id(pair.lora_b)
            if id_a == id_b:
                raise ValueError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} aliases lora_a and lora_b."
                )
            if id_a in muon_ids or id_b in muon_ids:
                raise ValueError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} overlaps another LoRA pair."
                )
            if id_a not in grouped or id_b not in grouped:
                raise ValueError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} is absent from optimizer params."
                )
            group_a = grouped[id_a]
            group_b = grouped[id_b]
            for key in ("lr", "momentum", "weight_decay"):
                if group_a[key] != group_b[key]:
                    raise ValueError(
                        f"LoRA-Muon-Hybrid pair {pair.name!r} requires identical A/B {key}."
                    )
            muon_ids.add(id_a)
            muon_ids.add(id_b)

        adamw_params = tuple(
            parameter for parameter in ordered_params if id(parameter) not in muon_ids
        )
        adamw_ids = frozenset(id(parameter) for parameter in adamw_params)
        if not muon_ids.isdisjoint(adamw_ids):
            raise RuntimeError("LoRA-Muon-Hybrid partition overlap detected.")
        if muon_ids.union(adamw_ids) != set(grouped):
            raise RuntimeError("LoRA-Muon-Hybrid partition missed optimizer parameters.")

        self.muon_param_ids = frozenset(muon_ids)
        self.adamw_param_ids = adamw_ids
        self._adamw_params = adamw_params
        self._adamw_group_indices = tuple(
            group_index_by_id[id(parameter)] for parameter in adamw_params
        )

    def _adamw_signatures(self) -> list[dict[str, Any]]:
        return [
            {
                "name": self._param_name_by_id.get(id(param)),
                "group": int(group_idx),
                "shape": list(param.shape),
            }
            for param, group_idx in zip(
                self._adamw_params, self._adamw_group_indices, strict=True
            )
        ]

    @staticmethod
    def _matrix_views(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.unsqueeze(0) if tensor.ndim == 2 else tensor

    @staticmethod
    def _initialize_pair_state(pair: LoRAFactorPair, state: dict[str, Any]) -> None:
        state["step"] = torch.tensor(
            0,
            dtype=torch.int64,
            device=pair.lora_a.device,
        )
        state["moment_a"] = torch.zeros_like(
            pair.lora_a,
            dtype=torch.float32,
            device=pair.lora_a.device,
        )
        state["moment_b"] = torch.zeros_like(
            pair.lora_b,
            dtype=torch.float32,
            device=pair.lora_b.device,
        )

    @staticmethod
    def _initialize_adamw_state(
        parameter: nn.Parameter,
        state: dict[str, Any],
    ) -> None:
        state["step"] = torch.tensor(
            0,
            dtype=torch.int64,
            device=parameter.device,
        )
        state["exp_avg"] = torch.zeros_like(
            parameter,
            dtype=torch.float32,
            device=parameter.device,
        )
        state["exp_avg_sq"] = torch.zeros_like(
            parameter,
            dtype=torch.float32,
            device=parameter.device,
        )

    def _copy_value(
        self,
        parameter: nn.Parameter,
        value: torch.Tensor,
    ) -> None:
        if self.stochastic_rounding and parameter.dtype == torch.bfloat16:
            parameter.copy_(stochastic_round_bfloat16(value.float()))
        else:
            parameter.copy_(
                value.to(device=parameter.device, dtype=parameter.dtype)
            )

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group_by_id = {
            id(parameter): group
            for group in self.param_groups
            for parameter in group["params"]
        }

        # 1) Batched Muon updates for all 2D/3D LoRA factor pairs.
        for pair in self.pairs:
            grad_a = pair.lora_a.grad
            grad_b = pair.lora_b.grad
            if grad_a is None and grad_b is None:
                continue
            if grad_a is None or grad_b is None:
                raise RuntimeError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} has only one factor gradient."
                )
            if grad_a.is_sparse or grad_b.is_sparse:
                raise RuntimeError(
                    "LoRA-Muon-Hybrid does not support sparse gradients."
                )

            scale = pair.effective_scale()
            if not math.isfinite(scale) or scale < 0.0:
                raise RuntimeError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} resolved invalid scale {scale}."
                )
            if scale == 0.0:
                # Zero dynamic runtime_scale: explicit no-op (prevents div-by-zero).
                continue

            group = group_by_id[id(pair.lora_a)]
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            if lr * weight_decay >= 1.0:
                raise RuntimeError(
                    "LoRA-Muon-Hybrid split weight decay requires lr * weight_decay < 1."
                )

            state = self.state[pair.lora_a]
            if not state:
                self._initialize_pair_state(pair, state)
            state["step"].add_(1)
            step = int(state["step"].item())

            grad_a_f32 = grad_a.float()
            grad_b_f32 = grad_b.float()
            moment_a = state["moment_a"]
            moment_b = state["moment_b"]
            moment_a.mul_(momentum).add_(grad_a_f32, alpha=1.0 - momentum)
            moment_b.mul_(momentum).add_(grad_b_f32, alpha=1.0 - momentum)

            if self.nesterov:
                eff_ma = moment_a * momentum + grad_a_f32 * (1.0 - momentum)
                eff_mb = moment_b * momentum + grad_b_f32 * (1.0 - momentum)
            else:
                eff_ma = moment_a
                eff_mb = moment_b

            a_views = self._matrix_views(pair.lora_a)
            b_views = self._matrix_views(pair.lora_b)
            moment_a_views = self._matrix_views(moment_a)
            moment_b_views = self._matrix_views(moment_b)
            eff_ma_views = self._matrix_views(eff_ma)
            eff_mb_views = self._matrix_views(eff_mb)

            if (
                self.gauge_rebalance_interval > 0
                and step % self.gauge_rebalance_interval == 0
            ):
                factor = rebalance_lora_muon_gauge_batched(
                    lora_a=a_views,
                    lora_b=b_views,
                    moment_a=moment_a_views,
                    moment_b=moment_b_views,
                    alpha=self.gauge_rebalance_alpha,
                )
                # Keep Nesterov lookahead consistent with rebalanced gauge.
                if self.nesterov:
                    factor_3d = factor.view(-1, 1, 1)
                    grad_a_views = self._matrix_views(grad_a_f32) * factor_3d
                    grad_b_views = self._matrix_views(grad_b_f32) / factor_3d
                    eff_ma_views = (
                        moment_a_views * momentum
                        + grad_a_views * (1.0 - momentum)
                    )
                    eff_mb_views = (
                        moment_b_views * momentum
                        + grad_b_views * (1.0 - momentum)
                    )
                else:
                    eff_ma_views = moment_a_views
                    eff_mb_views = moment_b_views

            active_mask = (
                eff_ma_views.abs().amax(dim=(-2, -1)) > 0.0
            ) | (eff_mb_views.abs().amax(dim=(-2, -1)) > 0.0)
            has_active = bool(active_mask.any().item())
            if not has_active and weight_decay == 0.0:
                continue

            decay_scale = math.sqrt(1.0 - lr * weight_decay)
            inverse_decay_scale = 1.0 / decay_scale

            if has_active and bool(active_mask.all().item()):
                direction_a, direction_b = lora_muon_factor_directions_batched(
                    lora_a=a_views,
                    lora_b=b_views,
                    moment_a=eff_ma_views,
                    moment_b=eff_mb_views,
                    scale=scale,
                    ns_steps=self.ns_steps,
                    eps=self.eps,
                    rms_target=self.rms_target,
                )
                next_a = (
                    decay_scale * a_views.float()
                    + lr * inverse_decay_scale * direction_a
                )
                next_b = (
                    decay_scale * b_views.float()
                    + lr * inverse_decay_scale * direction_b
                )
                self._copy_value(
                    pair.lora_a,
                    next_a.squeeze(0) if pair.lora_a.ndim == 2 else next_a,
                )
                self._copy_value(
                    pair.lora_b,
                    next_b.squeeze(0) if pair.lora_b.ndim == 2 else next_b,
                )
            elif has_active:
                active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                dir_a_active, dir_b_active = lora_muon_factor_directions_batched(
                    lora_a=a_views.index_select(0, active_idx),
                    lora_b=b_views.index_select(0, active_idx),
                    moment_a=eff_ma_views.index_select(0, active_idx),
                    moment_b=eff_mb_views.index_select(0, active_idx),
                    scale=scale,
                    ns_steps=self.ns_steps,
                    eps=self.eps,
                    rms_target=self.rms_target,
                )
                if weight_decay == 0.0:
                    updated_a_active = (
                        a_views.index_select(0, active_idx).float()
                        + lr * dir_a_active
                    )
                    updated_b_active = (
                        b_views.index_select(0, active_idx).float()
                        + lr * dir_b_active
                    )
                    if (
                        self.stochastic_rounding
                        and pair.lora_a.dtype == torch.bfloat16
                    ):
                        a_views.index_copy_(
                            0,
                            active_idx,
                            stochastic_round_bfloat16(updated_a_active),
                        )
                    else:
                        a_views.index_copy_(
                            0,
                            active_idx,
                            updated_a_active.to(
                                device=pair.lora_a.device,
                                dtype=pair.lora_a.dtype,
                            ),
                        )
                    if (
                        self.stochastic_rounding
                        and pair.lora_b.dtype == torch.bfloat16
                    ):
                        b_views.index_copy_(
                            0,
                            active_idx,
                            stochastic_round_bfloat16(updated_b_active),
                        )
                    else:
                        b_views.index_copy_(
                            0,
                            active_idx,
                            updated_b_active.to(
                                device=pair.lora_b.device,
                                dtype=pair.lora_b.dtype,
                            ),
                        )
                else:
                    next_a = decay_scale * a_views.float()
                    next_b = decay_scale * b_views.float()
                    next_a.index_add_(
                        0,
                        active_idx,
                        dir_a_active,
                        alpha=lr * inverse_decay_scale,
                    )
                    next_b.index_add_(
                        0,
                        active_idx,
                        dir_b_active,
                        alpha=lr * inverse_decay_scale,
                    )
                    self._copy_value(
                        pair.lora_a,
                        next_a.squeeze(0) if pair.lora_a.ndim == 2 else next_a,
                    )
                    self._copy_value(
                        pair.lora_b,
                        next_b.squeeze(0) if pair.lora_b.ndim == 2 else next_b,
                    )
            else:
                # No active experts, but nonzero weight_decay applies uniformly.
                next_a = decay_scale * a_views.float()
                next_b = decay_scale * b_views.float()
                self._copy_value(
                    pair.lora_a,
                    next_a.squeeze(0) if pair.lora_a.ndim == 2 else next_a,
                )
                self._copy_value(
                    pair.lora_b,
                    next_b.squeeze(0) if pair.lora_b.ndim == 2 else next_b,
                )

        # 2) Built-in decoupled AdamW updates for all remaining (router / 1D / bias) params.
        for parameter in self._adamw_params:
            grad = parameter.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError(
                    "LoRA-Muon-Hybrid does not support sparse gradients."
                )
            group = group_by_id[id(parameter)]
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            beta1, beta2 = group["adam_betas"]
            adam_eps = float(group["adam_eps"])
            state = self.state[parameter]
            if not state:
                self._initialize_adamw_state(parameter, state)
            state["step"].add_(1)
            step = int(state["step"].item())
            grad_f32 = grad.float()
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            exp_avg.mul_(beta1).add_(grad_f32, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad_f32, grad_f32, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1**step
            bias_correction2 = 1.0 - beta2**step
            step_size = lr / bias_correction1
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(adam_eps)
            updated = parameter.float()
            if weight_decay != 0.0:
                updated.mul_(1.0 - lr * weight_decay)
            updated.addcdiv_(exp_avg, denom, value=-step_size)
            self._copy_value(parameter, updated)

        return loss

    def state_dict(self) -> dict[str, Any]:
        payload = super().state_dict()
        payload["mirai_lora_muon_hybrid"] = {
            "version": 1,
            "ns_steps": self.ns_steps,
            "nesterov": self.nesterov,
            "eps": self.eps,
            "rms_target": self.rms_target,
            "router_lr_scale": self.router_lr_scale,
            "adam_betas": list(self.adam_betas),
            "adam_eps": self.adam_eps,
            "gauge_rebalance_interval": self.gauge_rebalance_interval,
            "gauge_rebalance_alpha": self.gauge_rebalance_alpha,
            "stochastic_rounding": self.stochastic_rounding,
            "pairs": [pair.signature() for pair in self.pairs],
            "adamw_shapes": [list(param.shape) for param in self._adamw_params],
            "adamw_params": self._adamw_signatures(),
        }
        return payload

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        payload = dict(state_dict)
        metadata = payload.pop("mirai_lora_muon_hybrid", None)
        if not isinstance(metadata, dict) or int(metadata.get("version", -1)) != 1:
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer state metadata is missing or invalid."
            )
        if metadata.get("pairs") != [pair.signature() for pair in self.pairs]:
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer factor topology does not match."
            )
        if metadata.get("adamw_shapes") != [
            list(param.shape) for param in self._adamw_params
        ]:
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer residual parameter topology does not match."
            )
        if metadata.get("adamw_params") != self._adamw_signatures():
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer residual parameter identity or group membership does not match."
            )
        if (
            int(metadata.get("ns_steps", -1)) != self.ns_steps
            or bool(metadata.get("nesterov", not self.nesterov)) != self.nesterov
            or float(metadata.get("eps", -1.0)) != self.eps
            or float(metadata.get("rms_target", -1.0)) != self.rms_target
            or float(metadata.get("router_lr_scale", -1.0)) != self.router_lr_scale
        ):
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer hyperparameters do not match checkpoint."
            )
        if (
            int(metadata.get("gauge_rebalance_interval", -1))
            != self.gauge_rebalance_interval
            or float(metadata.get("gauge_rebalance_alpha", -1.0))
            != self.gauge_rebalance_alpha
        ):
            raise ValueError(
                "LoRA-Muon-Hybrid gauge-rebalance policy does not match checkpoint."
            )
        if (
            bool(metadata.get("stochastic_rounding", False))
            != self.stochastic_rounding
        ):
            raise ValueError(
                "LoRA-Muon-Hybrid stochastic-rounding policy does not match checkpoint."
            )

        saved_parameter_ids = [
            parameter_id
            for group in payload.get("param_groups", [])
            for parameter_id in group.get("params", [])
        ]
        current_parameters = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
        ]
        if len(saved_parameter_ids) != len(current_parameters):
            raise ValueError(
                "LoRA-Muon-Hybrid optimizer state parameter count does not match."
            )
        saved_state = payload.get("state", {})
        pos_by_id = {
            id(parameter): index
            for index, parameter in enumerate(current_parameters)
        }
        exact_muon: dict[int, dict[str, torch.Tensor]] = {}
        for pair in self.pairs:
            position = pos_by_id.get(id(pair.lora_a))
            if position is None:
                raise ValueError(
                    f"LoRA-Muon-Hybrid pair {pair.name!r} is absent during state load."
                )
            pair_state = saved_state.get(saved_parameter_ids[position], {})
            exact_muon[id(pair.lora_a)] = {
                key: value.detach().clone()
                for key in ("moment_a", "moment_b")
                if isinstance((value := pair_state.get(key)), torch.Tensor)
            }
        exact_adamw: dict[int, dict[str, torch.Tensor]] = {}
        for parameter in self._adamw_params:
            position = pos_by_id[id(parameter)]
            param_state = saved_state.get(saved_parameter_ids[position], {})
            exact_adamw[id(parameter)] = {
                key: value.detach().clone()
                for key in ("exp_avg", "exp_avg_sq")
                if isinstance((value := param_state.get(key)), torch.Tensor)
            }

        super().load_state_dict(payload)

        for pair in self.pairs:
            state = self.state.get(pair.lora_a)
            if not state:
                continue
            for key, shape in (
                ("moment_a", tuple(pair.lora_a.shape)),
                ("moment_b", tuple(pair.lora_b.shape)),
            ):
                value = exact_muon[id(pair.lora_a)].get(key)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                    raise ValueError(
                        f"LoRA-Muon-Hybrid state {key!r} for {pair.name!r} "
                        "has incompatible shape."
                    )
                state[key] = value.to(
                    device=pair.lora_a.device,
                    dtype=torch.float32,
                )
        for parameter in self._adamw_params:
            state = self.state.get(parameter)
            if not state:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                value = exact_adamw[id(parameter)].get(key)
                if (
                    not isinstance(value, torch.Tensor)
                    or tuple(value.shape) != tuple(parameter.shape)
                ):
                    raise ValueError(
                        f"LoRA-Muon-Hybrid AdamW state {key!r} has incompatible shape."
                    )
                state[key] = value.to(
                    device=parameter.device,
                    dtype=torch.float32,
                )

    @property
    def estimated_state_bytes(self) -> int:
        return estimate_lora_muon_hybrid_state_bytes(
            self.pairs,
            self._adamw_params,
        )


__all__ = [
    "LoRAMuon",
    "LoRAMuonHybrid",
    "estimate_lora_muon_hybrid_state_bytes",
    "estimate_lora_muon_state_bytes",
    "lora_muon_factor_directions",
    "lora_muon_factor_directions_batched",
    "matrix_sign_newton_schulz",
    "matrix_sign_newton_schulz_batched",
    "matrix_sign_reference",
    "psd_inverse_sqrt_newton_schulz",
    "psd_inverse_sqrt_newton_schulz_batched",
    "psd_inverse_sqrt_reference",
    "rebalance_lora_muon_gauge",
    "rebalance_lora_muon_gauge_batched",
]
