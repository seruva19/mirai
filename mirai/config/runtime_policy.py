"""Runtime policy guards for sparse-MoE diffusion training."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
from typing import Any

from mirai.config.schema import TrainingConfig
from mirai.core.models.providers import (
    get_model_family_provider,
    is_registered_native_model_type,
    is_registered_sparse_moe_model_type,
    load_configured_model_provider_module,
)


_INFERENCE_ONLY_ENTRYPOINTS = frozenset({"infer", "inference", "eval-generate"})
_SHARED_CONSTRUCTOR_ENTRYPOINT: ContextVar[str] = ContextVar(
    "mirai_shared_constructor_entrypoint",
    default="",
)


def _normalize_entrypoint(entrypoint: str) -> str:
    return str(entrypoint).strip().lower().replace("_", "-")


@contextmanager
def shared_inference_model_constructor(*, entrypoint: str) -> Iterator[None]:
    """Scope shared model construction to a declarative inference entrypoint."""
    normalized = _normalize_entrypoint(entrypoint)
    if normalized not in _INFERENCE_ONLY_ENTRYPOINTS:
        allowed = ", ".join(sorted(_INFERENCE_ONLY_ENTRYPOINTS))
        raise ValueError(
            f"Shared inference model construction requires one of: {allowed}."
        )
    token = _SHARED_CONSTRUCTOR_ENTRYPOINT.set(normalized)
    try:
        yield
    finally:
        _SHARED_CONSTRUCTOR_ENTRYPOINT.reset(token)


def is_supported_native_model_type(model_type: str) -> bool:
    return is_registered_native_model_type(model_type)


def is_supported_sparse_moe_model_type(model_type: str) -> bool:
    return is_registered_sparse_moe_model_type(model_type)


def has_available_sparse_moe_backend(model_type: str) -> bool:
    provider = get_model_family_provider(str(model_type))
    if provider is None or not provider.is_sparse_moe_model():
        return False
    return bool(provider.has_available_runtime_backend(None))


def _provider_for_config(cfg: TrainingConfig):
    load_configured_model_provider_module(cfg)
    return get_model_family_provider(str(cfg.model.type))



def _inference_decoupled_topk_enabled(cfg: TrainingConfig) -> bool:
    inference = cfg.inference
    return bool(
        int(getattr(inference, "moe_inference_topk", 0))
        or int(getattr(inference, "moe_inference_norm_topk", 0))
        or str(getattr(inference, "moe_inference_topk_schedule", "") or "").strip()
    )


def _validate_inference_decoupled_topk_policy(cfg: TrainingConfig, *, entrypoint: str, provider: Any) -> None:
    if not _inference_decoupled_topk_enabled(cfg):
        return
    normalized_entrypoint = str(entrypoint).strip().lower().replace("_", "-")
    training_entrypoint = (
        normalized_entrypoint in {"train", "trainer", "training", "dry-run", "dryrun"}
        or normalized_entrypoint.startswith("train-")
        or normalized_entrypoint.startswith("dry-run-")
    )
    if training_entrypoint:
        raise ValueError(
            f"[{entrypoint}] inference.moe_inference_topk, "
            "inference.moe_inference_norm_topk, and inference.moe_inference_topk_schedule "
            "are inference-only and cannot be used by training entrypoints."
        )
    if not bool(getattr(provider, "inference_decoupled_topk", False)):
        raise ValueError(
            f"[{entrypoint}] model.type='{cfg.model.type}' does not support "
            "inference decoupled MoE top-k."
        )

def validate_cli_model_contract(
    cfg: TrainingConfig,
    *,
    entrypoint: str,
) -> None:
    provider = _provider_for_config(cfg)
    if provider is not None and provider.is_sparse_moe_model():
        return
    if provider is not None and provider.is_native_model():
        raise ValueError(
            f"[{entrypoint}] model.type='{cfg.model.type}' is not a sparse-MoE "
            "diffusion model: its provider is registered as native but not sparse-MoE. "
            "Select a sparse-MoE native family; see agent/AGENTS.md."
        )
    raise ValueError(
        f"[{entrypoint}] model.type='{cfg.model.type}' is not a registered sparse-MoE "
        "native path: no ModelFamilyProvider is registered for it (unknown or removed "
        "family). Register a native provider + pipeline per "
        "agent/AGENTS.md, or set model.type to a registered sparse-MoE "
        "family."
    )


def apply_runtime_policy(
    cfg: TrainingConfig,
    *,
    entrypoint: str,
) -> list[str]:
    """Mutate config in-place to enforce provider-declared native policy."""
    provider = _provider_for_config(cfg)
    if provider is None:
        return []
    return list(provider.apply_runtime_policy(cfg, entrypoint=entrypoint))


def validate_runtime_compatibility(
    cfg: TrainingConfig,
    *,
    entrypoint: str,
) -> None:
    provider = _provider_for_config(cfg)
    if provider is None:
        raise ValueError(
            f"[{entrypoint}] model.type='{cfg.model.type}' is not a registered "
            "sparse-MoE native path."
        )
    normalized_entrypoint = _normalize_entrypoint(entrypoint)
    scoped_constructor_entrypoint = _SHARED_CONSTRUCTOR_ENTRYPOINT.get()
    scoped_inference_constructor = (
        normalized_entrypoint == "trainer"
        and scoped_constructor_entrypoint in _INFERENCE_ONLY_ENTRYPOINTS
    )
    if not provider.is_trainable_config(cfg):
        if (
            normalized_entrypoint not in _INFERENCE_ONLY_ENTRYPOINTS
            and not scoped_inference_constructor
        ):
            allowed = ", ".join(sorted(_INFERENCE_ONLY_ENTRYPOINTS))
            raise ValueError(
                f"[{entrypoint}] model.type='{cfg.model.type}' is inference-only "
                "and does not support training operations; unrecognized operations "
                f"also fail closed. Allowed entrypoints: {allowed}."
            )
    effective_entrypoint = (
        scoped_constructor_entrypoint if scoped_inference_constructor else normalized_entrypoint
    )
    _validate_inference_decoupled_topk_policy(cfg, entrypoint=effective_entrypoint, provider=provider)
    validator = provider.validate_runtime_compatibility
    params = inspect.signature(validator).parameters
    accepts_entrypoint = "entrypoint" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_entrypoint:
        errors = list(validator(cfg, entrypoint=effective_entrypoint))
    else:
        errors = list(validator(cfg))
    if errors:
        joined = "\n".join(f"- {message}" for message in errors)
        raise ValueError(
            f"[{entrypoint}] Runtime compatibility validation failed:\n{joined}"
        )


def validate_native_backend_availability(
    cfg: TrainingConfig,
    *,
    entrypoint: str,
) -> None:
    provider = _provider_for_config(cfg)
    if provider is None:
        raise ValueError(
            f"[{entrypoint}] model.type='{cfg.model.type}' is not a registered "
            "sparse-MoE native path."
        )
    errors = list(provider.validate_native_backend_availability(cfg))
    if errors:
        joined = "\n".join(f"- {message}" for message in errors)
        raise ValueError(
            f"[{entrypoint}] Native backend availability validation failed:\n{joined}"
        )


def runtime_policy_summary(cfg: TrainingConfig) -> dict[str, Any]:
    provider = _provider_for_config(cfg)
    return {
        "model_type": str(cfg.model.type).strip().lower(),
        "provider_module": str(getattr(cfg.model, "provider_module", "") or ""),
        "training_stack_profile": cfg.training.training_stack_profile,
        "registered_provider": bool(provider is not None),
        "native_model": bool(provider is not None and provider.is_native_model()),
        "sparse_moe_model": bool(
            provider is not None and provider.is_sparse_moe_model()
        ),
        "runtime_backend_available": bool(
            provider is not None and provider.has_available_runtime_backend(cfg)
        ),
        "strict_native_assets": bool(cfg.model.params.strict_native_assets),
        "model_variant": str(getattr(cfg.model.params, "variant", "") or ""),
        "denoiser_subfolder": str(
            getattr(cfg.model.params, "denoiser_subfolder", "transformer") or "transformer"
        ),
    }
