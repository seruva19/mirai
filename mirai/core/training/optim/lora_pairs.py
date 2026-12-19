"""Model-agnostic discovery of LoRA factor pairs for optimizers."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
import math
from typing import Any

try:
    import torch.nn as nn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"LoRA optimizer pairing requires torch: {exc}")

from mirai.core.models.adapters.lora_allocation import lora_scale


@dataclass(frozen=True)
class LoRAFactorPair:
    """One dense or grouped LoRA factor pair with separated permanent/runtime scales."""

    name: str
    lora_a: nn.Parameter
    lora_b: nn.Parameter
    scale: float
    runtime_scale_resolver: Callable[[], float] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def batch_size(self) -> int:
        return 1 if self.lora_a.ndim == 2 else int(self.lora_a.shape[0])

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[-2])

    @property
    def in_features(self) -> int:
        return int(self.lora_a.shape[-1])

    @property
    def out_features(self) -> int:
        return int(self.lora_b.shape[-2])

    def current_runtime_scale(self) -> float:
        if self.runtime_scale_resolver is None:
            return 1.0
        return float(self.runtime_scale_resolver())

    def effective_scale(self) -> float:
        return float(self.scale) * self.current_runtime_scale()

    def signature(self) -> dict[str, Any]:
        # Permanent pair identity only: dynamic runtime_scale is intentionally excluded.
        return {
            "name": self.name,
            "a_shape": list(self.lora_a.shape),
            "b_shape": list(self.lora_b.shape),
            "scale": float(self.scale),
        }


def _as_float(value: Any) -> float:
    try:
        return float(value.detach().float().item())
    except AttributeError:
        return float(value)


def resolve_lora_pair_scale(
    module: nn.Module,
    *,
    module_name: str,
    consumer: str,
) -> tuple[float, Callable[[], float]]:
    """Resolve permanent base scale and dynamic runtime scale without family imports.

    Supports:
      1. Explicit neutral protocol ``module.resolve_lora_scale() -> (base, runtime)``
      2. Standard LoRA (``lora_alpha``, ``rank``, optional ``use_rslora``,
         ``_lora_scale``, ``_rank_schedule_scale``)
      3. Routed adapter modules exposing ``scaling`` + ``runtime_scale`` (e.g. PERFT-E)
      4. Packed low-rank parametrizations exposing ``scale`` + ``runtime_scale`` (e.g. MAGI-2)
    """

    resolver_method = getattr(module, "resolve_lora_scale", None)
    if callable(resolver_method):
        base_raw, _ = resolver_method()
        base_scale = _as_float(base_raw)

        def _protocol_runtime(mod: nn.Module = module) -> float:
            _, runtime_raw = mod.resolve_lora_scale()
            return _as_float(runtime_raw)

        return base_scale, _protocol_runtime

    if hasattr(module, "lora_alpha") and hasattr(module, "rank"):
        alpha = _as_float(getattr(module, "lora_alpha"))
        rank = int(getattr(module, "rank"))
        base_scale = float(
            lora_scale(
                alpha,
                rank,
                use_rslora=bool(getattr(module, "use_rslora", False)),
            )
        )

        def _standard_runtime(mod: nn.Module = module) -> float:
            return _as_float(getattr(mod, "_lora_scale", 1.0)) * _as_float(
                getattr(mod, "_rank_schedule_scale", 1.0)
            )

        return base_scale, _standard_runtime

    if hasattr(module, "scaling") and hasattr(module, "runtime_scale"):
        base_scale = _as_float(getattr(module, "scaling"))

        def _scaling_runtime(mod: nn.Module = module) -> float:
            return _as_float(getattr(mod, "runtime_scale", 1.0))

        return base_scale, _scaling_runtime

    if hasattr(module, "scale") and hasattr(module, "runtime_scale"):
        base_scale = _as_float(getattr(module, "scale"))

        def _direct_runtime(mod: nn.Module = module) -> float:
            return _as_float(getattr(mod, "runtime_scale", 1.0))

        return base_scale, _direct_runtime

    raise ValueError(
        f"{consumer} target {module_name!r} exposes no recognized LoRA scale attributes."
    )


def collect_lora_factor_pairs(
    root: nn.Module,
    *,
    consumer: str,
    include_only_trainable: bool = False,
    allow_zero_runtime_scale: bool = False,
    trainable_param_ids: Collection[int] | None = None,
) -> tuple[LoRAFactorPair, ...]:
    """Collect complete LoRA factor pairs without model-family knowledge."""

    allowed_ids = (
        frozenset(int(value) for value in trainable_param_ids)
        if trainable_param_ids is not None
        else None
    )
    pairs: list[LoRAFactorPair] = []
    seen: set[tuple[int, int]] = set()
    for module_name, module in root.named_modules():
        lora_a = getattr(module, "lora_a", None)
        lora_b = getattr(module, "lora_b", None)
        if not isinstance(lora_a, nn.Parameter) or not isinstance(
            lora_b, nn.Parameter
        ):
            continue
        if include_only_trainable and not (lora_a.requires_grad and lora_b.requires_grad):
            continue
        if allowed_ids is not None and (
            id(lora_a) not in allowed_ids or id(lora_b) not in allowed_ids
        ):
            continue
        identity = (id(lora_a), id(lora_b))
        if identity in seen:
            continue
        seen.add(identity)
        if bool(getattr(module, "use_dora", False)):
            raise ValueError(f"{consumer} cannot optimize a DoRA factor pair.")
        if lora_a.ndim not in {2, 3} or lora_b.ndim != lora_a.ndim:
            raise ValueError(
                f"{consumer} target {module_name!r} requires rank-2 or rank-3 "
                "standard LoRA factors."
            )
        if tuple(lora_a.shape[:-2]) != tuple(lora_b.shape[:-2]):
            raise ValueError(
                f"{consumer} target {module_name!r} has incompatible batch axes."
            )
        if int(lora_a.shape[-2]) != int(lora_b.shape[-1]):
            raise ValueError(
                f"{consumer} target {module_name!r} has incompatible rank axes."
            )
        if lora_a.device != lora_b.device:
            raise ValueError(
                f"{consumer} target {module_name!r} has factors on different devices."
            )
        base_scale, runtime_resolver = resolve_lora_pair_scale(
            module,
            module_name=str(module_name),
            consumer=consumer,
        )
        if not math.isfinite(base_scale) or base_scale <= 0.0:
            raise ValueError(
                f"{consumer} target {module_name!r} requires a finite positive base scale."
            )
        runtime_scale = float(runtime_resolver())
        if not math.isfinite(runtime_scale) or runtime_scale < 0.0:
            raise ValueError(
                f"{consumer} target {module_name!r} requires a finite non-negative runtime scale."
            )
        if not allow_zero_runtime_scale and runtime_scale <= 0.0:
            raise ValueError(
                f"{consumer} target {module_name!r} requires a finite positive scale."
            )
        # Preserve legacy baked-in scale for non-hybrid consumers when runtime != 1.0,
        # while keeping permanent base_scale separate for dynamic-scale consumers.
        if allow_zero_runtime_scale:
            pair_scale = float(base_scale)
            pair_resolver: Callable[[], float] | None = runtime_resolver
        else:
            pair_scale = float(base_scale * runtime_scale)
            pair_resolver = None
        pairs.append(
            LoRAFactorPair(
                name=str(module_name),
                lora_a=lora_a,
                lora_b=lora_b,
                scale=pair_scale,
                runtime_scale_resolver=pair_resolver,
            )
        )
    return tuple(pairs)


__all__ = ["LoRAFactorPair", "collect_lora_factor_pairs", "resolve_lora_pair_scale"]
