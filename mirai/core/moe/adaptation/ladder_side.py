"""Generic Ladder Side-Tuning (LST) network and backward-trace probes."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LADDER_SIDE_SCHEMA_VERSION = 1
LADDER_SIDE_PREFIX = "ladder_side."
LADDER_SIDE_SCHEMA_KEY = f"{LADDER_SIDE_PREFIX}schema_version"
LADDER_SIDE_TOPOLOGY_KEY = f"{LADDER_SIDE_PREFIX}topology"
LADDER_SIDE_MODULES_PREFIX = f"{LADDER_SIDE_PREFIX}modules."


@dataclass(frozen=True)
class LadderSideConfig:
    num_layers: int
    hidden_size: int
    side_dim: int = 256
    stride: int = 1
    dropout: float = 0.0
    layer_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.num_layers, bool) or int(self.num_layers) < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers!r}.")
        if isinstance(self.hidden_size, bool) or int(self.hidden_size) < 1:
            raise ValueError(f"hidden_size must be >= 1, got {self.hidden_size!r}.")
        if isinstance(self.side_dim, bool) or int(self.side_dim) < 1:
            raise ValueError(f"side_dim must be >= 1, got {self.side_dim!r}.")
        if isinstance(self.stride, bool) or int(self.stride) < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride!r}.")
        drop = float(self.dropout)
        if not math.isfinite(drop) or drop < 0.0 or drop >= 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}.")
        if self.layer_indices is not None:
            if int(self.stride) != 1:
                raise ValueError(
                    "Cannot specify both explicit layer_indices and stride != 1."
                )
            indices = tuple(int(i) for i in self.layer_indices)
            if not indices:
                raise ValueError("layer_indices must be non-empty when provided.")
            prev = -1
            for idx in indices:
                if idx < 0 or idx >= int(self.num_layers):
                    raise ValueError(
                        f"layer_index {idx} is out of bounds for num_layers={self.num_layers}."
                    )
                if idx <= prev:
                    raise ValueError(
                        f"layer_indices must be strictly ascending and unique, got {indices}."
                    )
                prev = idx
            object.__setattr__(self, "layer_indices", indices)
        object.__setattr__(self, "num_layers", int(self.num_layers))
        object.__setattr__(self, "hidden_size", int(self.hidden_size))
        object.__setattr__(self, "side_dim", int(self.side_dim))
        object.__setattr__(self, "stride", int(self.stride))
        object.__setattr__(self, "dropout", drop)

    def tapped_layer_indices(self) -> tuple[int, ...]:
        if self.layer_indices is not None:
            return self.layer_indices
        return tuple(range(0, self.num_layers, self.stride))


@dataclass
class LadderSideExecutionTrace:
    """Module-level backward hook trace proving zero backward through base layers."""

    forward_taps: int = 0
    detached_taps: int = 0
    base_backward_hook_calls: int = 0
    ladder_backward_hook_calls: int = 0
    covered_base_modules: int = 0
    _handles: list[Any] = field(default_factory=list, repr=False)

    def attach_base_backward_probes(self, modules: Iterable[nn.Module]) -> None:
        def _on_base_backward(_mod: nn.Module, _grad_in: Any, _grad_out: Any) -> None:
            self.base_backward_hook_calls += 1

        for mod in modules:
            handle = mod.register_full_backward_hook(_on_base_backward)
            self._handles.append(handle)
            self.covered_base_modules += 1

    def attach_ladder_backward_probes(self, module: nn.Module) -> None:
        def _on_ladder_backward(_mod: nn.Module, _grad_in: Any, _grad_out: Any) -> None:
            self.ladder_backward_hook_calls += 1

        if isinstance(module, LadderSideNetwork):
            targets: list[nn.Module] = [*module.blocks, module.up_proj]
        else:
            targets = [module]
        for target in targets:
            handle = target.register_full_backward_hook(_on_ladder_backward)
            self._handles.append(handle)

    def detach_probes(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def assert_zero_base_backward(self) -> None:
        if self.covered_base_modules <= 0:
            raise AssertionError(
                "LadderSideExecutionTrace has no covered base modules; cannot verify zero base backward."
            )
        if self.base_backward_hook_calls != 0:
            raise AssertionError(
                f"Expected 0 base backward hook calls in standalone LST mode, got {self.base_backward_hook_calls}."
            )


class LadderSideBlock(nn.Module):
    """Single residual ladder block with zero-initialized fc2 and no gate alpha_k."""

    def __init__(self, hidden_size: int, side_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.side_dim = int(side_dim)
        self.dropout = float(dropout)
        self.down_proj = nn.Linear(self.hidden_size, self.side_dim, bias=True)
        self.fc1 = nn.Linear(self.side_dim, self.side_dim, bias=True)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(self.dropout)
        self.fc2 = nn.Linear(self.side_dim, self.side_dim, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, hidden: torch.Tensor, side_state: torch.Tensor) -> torch.Tensor:
        h_det = hidden.detach()
        if h_det.dtype != self.down_proj.weight.dtype:
            w = self.down_proj.weight.to(dtype=h_det.dtype)
            b = self.down_proj.bias.to(dtype=h_det.dtype) if self.down_proj.bias is not None else None
            x_k = F.linear(h_det, w, b).to(dtype=side_state.dtype)
        else:
            x_k = self.down_proj(h_det)
        u_k = self.drop(self.act(self.fc1(x_k + side_state)))
        return side_state + self.fc2(u_k)


class LadderSideNetwork(nn.Module):
    """Incremental Ladder Side-Tuning network attached alongside a frozen trunk."""

    def __init__(self, config: LadderSideConfig) -> None:
        super().__init__()
        self.config = config
        self.tapped_indices = config.tapped_layer_indices()
        self.blocks = nn.ModuleList(
            [
                LadderSideBlock(config.hidden_size, config.side_dim, config.dropout)
                for _ in self.tapped_indices
            ]
        )
        self.up_proj = nn.Linear(config.side_dim, config.hidden_size, bias=False)
        self.runtime_scale: float = 1.0

    def _topology(self) -> dict[str, Any]:
        return {
            "num_layers": self.config.num_layers,
            "hidden_size": self.config.hidden_size,
            "side_dim": self.config.side_dim,
            "stride": self.config.stride,
            "dropout": self.config.dropout,
            "layer_indices": list(self.tapped_indices),
        }

    def init_state(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (*reference.shape[:-1], self.config.side_dim),
            device=reference.device,
            dtype=self.up_proj.weight.dtype,
        )

    def step(
        self,
        tap_idx: int,
        hidden: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        if tap_idx < 0 or tap_idx >= len(self.blocks):
            raise ValueError(
                f"tap_idx {tap_idx} out of range for {len(self.blocks)} ladder blocks."
            )
        block = self.blocks[tap_idx]
        target_device = block.down_proj.weight.device
        target_dtype = block.down_proj.weight.dtype
        hidden_detached = hidden.detach().to(device=target_device)
        state_aligned = state.to(device=target_device, dtype=target_dtype)
        return block(hidden_detached, state_aligned)

    def tap(self, index, hidden, state):
        indices = self.config.tapped_layer_indices()
        if index not in indices:
            return state
        if state is None:
            state = self.init_state(hidden)
        return self.step(indices.index(index), hidden, state)

    def finalize(self, state: torch.Tensor, *, target_dtype: torch.dtype) -> torch.Tensor:
        if self.runtime_scale == 0.0:
            return torch.zeros(
                (*state.shape[:-1], self.config.hidden_size),
                device=self.up_proj.weight.device,
                dtype=target_dtype,
            )
        aligned = state.to(
            device=self.up_proj.weight.device,
            dtype=self.up_proj.weight.dtype,
        )
        return (self.runtime_scale * self.up_proj(aligned)).to(dtype=target_dtype)

    def set_lora_scale(self, scale: float) -> None:
        value = float(scale)
        if not math.isfinite(value):
            raise ValueError(f"runtime_scale must be finite, got {scale!r}.")
        self.runtime_scale = value

    def export_structural_state(self) -> dict[str, Any]:
        exported: dict[str, Any] = {
            LADDER_SIDE_SCHEMA_KEY: LADDER_SIDE_SCHEMA_VERSION,
            LADDER_SIDE_TOPOLOGY_KEY: self._topology(),
        }
        for name, tensor in self.state_dict().items():
            exported[f"{LADDER_SIDE_MODULES_PREFIX}{name}"] = (
                tensor.detach().cpu().contiguous()
            )
        return exported

    def load_structural_state(
        self,
        state: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> None:
        if not isinstance(state, Mapping):
            raise ValueError("Ladder side state must be a mapping.")
        version = state.get(LADDER_SIDE_SCHEMA_KEY)
        if isinstance(version, bool) or version != LADDER_SIDE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported ladder_side schema version {version!r}; "
                f"expected {LADDER_SIDE_SCHEMA_VERSION}."
            )
        topology = state.get(LADDER_SIDE_TOPOLOGY_KEY)
        expected_topology = self._topology()
        if topology != expected_topology:
            raise ValueError(
                f"Ladder side topology mismatch: got {topology!r}, "
                f"expected {expected_topology!r}."
            )
        module_state = {
            str(key)[len(LADDER_SIDE_MODULES_PREFIX) :]: value
            for key, value in state.items()
            if str(key).startswith(LADDER_SIDE_MODULES_PREFIX)
        }
        expected_state = self.state_dict()
        expected_keys = set(expected_state)
        supplied_keys = set(module_state)
        if strict and supplied_keys != expected_keys:
            missing = sorted(expected_keys - supplied_keys)
            extra = sorted(supplied_keys - expected_keys)
            raise ValueError(
                f"Ladder side state key mismatch (missing={missing}, extra={extra})."
            )
        for key in expected_keys & supplied_keys:
            tensor = module_state[key]
            target = expected_state[key]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Ladder side state entry '{key}' must be a tensor.")
            if tuple(tensor.shape) != tuple(target.shape):
                raise ValueError(
                    f"Ladder side state shape mismatch for '{key}': "
                    f"got {tuple(tensor.shape)}, expected {tuple(target.shape)}."
                )
            if tensor.dtype != target.dtype:
                raise ValueError(
                    f"Ladder side state dtype mismatch for '{key}': "
                    f"got {tensor.dtype}, expected {target.dtype}."
                )
        self.load_state_dict(module_state, strict=strict)


def attach_ladder(model, config, layers, width):
    if config.ladder_side_mode == "standalone":
        model.requires_grad_(False)
    side = LadderSideNetwork(LadderSideConfig(
        num_layers=layers, hidden_size=width, side_dim=config.ladder_side_dim,
        stride=config.ladder_side_stride, dropout=config.ladder_side_dropout,
    ))
    model._mirai_ladder_side = side.to(device=next(model.parameters()).device)
    model._mirai_ladder_side_mode = config.ladder_side_mode
    return {"mode": config.ladder_side_mode, "stride": config.ladder_side_stride,
            "dim": config.ladder_side_dim, "dropout": config.ladder_side_dropout}
