"""EMA utilities for adapter weights."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"Torch is required for EMA: {exc}")


_LINEAGE_KEYS = ("__mirai_adapter_lineage__", "__mirai_magi2_pruning_digest__")
_STRUCTURAL_META_SUFFIXES = (".schema_version", ".topology")


def _is_structural_meta_key(key: Any) -> bool:
    return isinstance(key, str) and key.endswith(_STRUCTURAL_META_SUFFIXES)


def init_ema_state(state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
            out[key] = value.detach().cpu().float().clone()
        elif key in _LINEAGE_KEYS and isinstance(value, torch.Tensor):
            out[key] = value.detach().cpu().clone()
        elif _is_structural_meta_key(key):
            out[key] = deepcopy(value)
    return out


def update_ema_state(
    ema_state: dict[str, Any],
    live_state: dict[str, Any],
    *,
    decay: float,
) -> dict[str, Any]:
    out: dict[str, Any] = dict(ema_state)
    for key in _LINEAGE_KEYS:
        previous = ema_state.get(key)
        current = live_state.get(key)
        if previous is None and current is None:
            continue
        if (not isinstance(previous, torch.Tensor)
                or not isinstance(current, torch.Tensor)
                or previous.dtype != current.dtype
                or previous.shape != current.shape
                or not torch.equal(previous.cpu(), current.detach().cpu())):
            raise ValueError("Adapter lineage changed during EMA tracking.")
    structural_keys = {
        key for key in (*ema_state.keys(), *live_state.keys()) if _is_structural_meta_key(key)
    }
    for key in structural_keys:
        if key not in ema_state or key not in live_state or ema_state[key] != live_state[key]:
            raise ValueError(f"Adapter structural metadata changed during EMA tracking: {key!r}.")
        out[key] = deepcopy(live_state[key])
    decay = float(decay)
    one_minus = 1.0 - decay
    for key, value in live_state.items():
        if not isinstance(value, torch.Tensor):
            continue
        if not torch.is_floating_point(value):
            continue
        live = value.detach().cpu().float()
        prev = out.get(key)
        if prev is None:
            out[key] = live.clone()
        else:
            out[key] = (prev * decay) + (live * one_minus)
    return out
