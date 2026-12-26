"""Shared CLI runtime-policy helpers."""

from __future__ import annotations

import sys
from typing import Any

from mirai.config.loader import load_config
from mirai.config.runtime_policy import (
    apply_runtime_policy,
    validate_native_backend_availability,
    validate_cli_model_contract,
    validate_runtime_compatibility,
)


def load_runtime_config(
    config_path: str, *, entrypoint: str, inference_overrides: dict[str, bool] | None = None,
) -> tuple[Any, list[str]]:
    cfg, notes = validate_runtime_config(config_path, entrypoint=entrypoint, inference_overrides=inference_overrides)
    validate_native_backend_availability(cfg, entrypoint=entrypoint)
    return cfg, notes


def validate_runtime_config(
    config_path: str,
    *,
    entrypoint: str,
    inference_overrides: dict[str, bool] | None = None,
) -> tuple[Any, list[str]]:
    cfg = load_config(config_path, inference_overrides=inference_overrides) if inference_overrides else load_config(config_path)
    validate_cli_model_contract(
        cfg,
        entrypoint=entrypoint,
    )
    runtime_policy_notes = apply_runtime_policy(
        cfg,
        entrypoint=entrypoint,
    )
    validate_runtime_compatibility(cfg, entrypoint=entrypoint)
    return cfg, runtime_policy_notes


def emit_runtime_policy_notes(notes: list[str]) -> None:
    for line in notes:
        print(f"[policy] {line}", file=sys.stderr)
