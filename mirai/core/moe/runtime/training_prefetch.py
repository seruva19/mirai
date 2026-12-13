"""Model-agnostic expert-prefetch intelligence for packed streaming training.

The rolling timestep union and detached low-rank lookahead selector are derived
from MiniMax-AI/MFlashKV. The interfaces here intentionally refer only to typed
tensor keys and expert IDs so model families own their routing adapters.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _coactivation_order(rows, samples):
    """Two group-to-group walks through shared microbatches without a dense adjacency matrix."""
    last = 1 << (samples - 1)
    if samples == 1 or all(row[2].bit_count() == samples for row in rows.values()):
        return sorted(rows, key=lambda group: (-rows[group][1], group))
    memberships = {}
    degrees = [0] * samples
    for group, (_, _, mask) in rows.items():
        memberships[group] = links = []
        while mask:
            bit = mask & -mask
            index = bit.bit_length() - 1
            links.append(index)
            degrees[index] += 1
            mask ^= bit
    scores = {group: float(bool(row[2] & last)) for group, row in rows.items()}
    for _ in range(2):
        pooled = [0.0] * samples
        for group, links in memberships.items():
            share = scores[group] / len(links)
            for index in links:
                pooled[index] += share
        scores = {
            group: sum(pooled[i] / degrees[i] for i in links)
            for group, links in memberships.items()
        }
    return sorted(rows, key=lambda group: (-scores[group], -rows[group][1], group))


class WindowRouteHistory:
    """Forecast physical group demand from one previous accumulation window."""

    def __init__(self, policy="first_use", page_costs=()):
        self.policy = policy
        self.page_costs = tuple(page_costs)
        self._current = {}
        self._forecast = {}
        self._offered = {}
        self._prefix_tokens = {}
        self.offered = self.matched = self.first_hits = 0

    def observe(self, layer, fields, epoch, indices, width, aliases=None):
        """Consume the existing host routing record without keeping its token IDs."""
        counts = torch.zeros(indices.shape[0] * width, dtype=torch.int64, device="cpu")
        for head, source in enumerate(indices):
            for chunk in source.reshape(-1).split(65536):
                counts[head * width:(head + 1) * width].add_(torch.bincount(chunk.long(), minlength=width))
        if aliases is not None:
            counts = torch.zeros_like(counts).scatter_add_(0, aliases.long(), counts)
        key = (layer, fields, epoch)
        number, rows = self._current.get(key, (0, {}))
        offered = self._offered.get(key)
        for group, mass in enumerate(counts.tolist()):
            if not mass:
                continue
            first, total, mask = rows.get(group, (number, 0, 0))
            if self.policy in ("page_value", "coactivation"):
                mask |= 1 << number
            rows[group] = first, total + mass, mask
            if offered and group in offered:
                offered.remove(group)
                self.matched += 1
                self.first_hits += int(number == 0)
        self._current[key] = number + 1, rows

    def advance(self, has_next: bool):
        for layer in tuple(self._prefix_tokens):
            self.finish_layer(layer)
        self._forecast.clear()
        self._offered.clear()
        if has_next:
            for (layer, fields, epoch), (number, rows) in self._current.items():
                if self.policy == "page_value":
                    ranked = {group: (row[2], number) for group, row in rows.items()}
                elif self.policy == "coactivation":
                    ranked = _coactivation_order(rows, number)
                elif self.policy == "physical":
                    ranked = list(rows)
                elif self.policy == "mass":
                    ranked = sorted(rows, key=lambda group: (-rows[group][1], group))
                else:
                    ranked = sorted(rows, key=lambda group: (rows[group][0], -rows[group][1], group))
                if ranked:
                    self._forecast.setdefault(layer, {})[fields] = epoch, ranked
        self._current.clear()

    def offer(self, layer, reader, budget_bytes):
        forecast = self._forecast.pop(layer, None)
        if not forecast:
            return
        epoch = reader.prediction_epoch
        bundles = [(fields, ranked) for fields, (source, ranked) in forecast.items() if epoch == source]
        if not bundles:
            return
        if self.policy == "page_prefix":
            token = object()
            selected = reader.warm_page_prefixes(bundles, budget_bytes, epoch, token)
            if selected:
                self._prefix_tokens[layer] = reader, token
        else:
            selected = reader.warm_predicted_groups(
                bundles, budget_bytes=budget_bytes, epoch=epoch, policy=self.policy, page_costs=self.page_costs
            )
        for fields, groups in selected.items():
            self._offered[layer, fields, epoch] = set(groups)
            self.offered += len(groups)

    def finish_layer(self, layer):
        active = self._prefix_tokens.pop(layer, None)
        if active:
            reader, token = active
            reader.cancel_page_prefixes(token)

    def first_layer(self):
        # Forward capture inserts routed layers in execution order.
        return next(iter(self._forecast), None)

    def has_offer(self, layer):
        return any(key[0] == layer and groups for key, groups in self._offered.items())


class BackwardExpertOraclePrefetcher:
    """Prefetch exact experts recorded on forward when backward reaches a layer."""

    def __init__(
        self, reader: Any, *, depth: int = 2, max_experts_per_layer: int | None = None, budget_bytes: int = 0
    ) -> None:
        depth = int(depth)
        if not 0 <= depth <= 4:
            raise ValueError("Backward oracle prefetch depth must be between 0 and 4.")
        if max_experts_per_layer is not None and int(max_experts_per_layer) <= 0:
            raise ValueError("max_experts_per_layer must be positive or None.")
        self.reader = reader
        self.depth = depth
        self.max_experts_per_layer = max_experts_per_layer
        if type(budget_bytes) is not int or budget_bytes < 0 or (
            budget_bytes and (max_experts_per_layer is not None or not callable(getattr(reader, "warm_backward_layers", None)))
        ):
            raise ValueError("A byte budget requires a bundled backward reader and no count limit.")
        self.budget_bytes = budget_bytes
        self._records: dict[int, dict[str, tuple[int, ...]]] = {}
        self._handles: list[Any] = []
        self._prefetches = 0
        self._prefetch_experts = 0
        self._lock = threading.Lock()

    def record(self, layer_index: int, layer_experts: Mapping[str, Sequence[int]]) -> None:
        normalized = {
            str(key): tuple(sorted({int(value) for value in ids}))
            for key, ids in layer_experts.items()
        }
        with self._lock:
            self._records[int(layer_index)] = normalized

    record_layer = record

    def register_layer(self, layer_index: int, module: nn.Module) -> None:
        if self.depth <= 0:
            return
        index = int(layer_index)

        def hook(_module: nn.Module, _grad_output: tuple[torch.Tensor, ...]) -> None:
            device = next((t.device for t in _grad_output if t is not None), None) if self.budget_bytes else None
            self._prefetch_for_backward(index, consumer_device=device)

        self._handles.append(module.register_full_backward_pre_hook(hook))

    def _prefetch_for_backward(self, layer_index: int, *, consumer_device=None) -> None:
        if self.depth <= 0:
            return
        with self._lock:
            layers = range(layer_index - 1, max(-1, layer_index - self.depth - 1), -1)
            if self.budget_bytes:
                bundles = [self._records[i] for i in layers if i in self._records]
            requests: dict[str, set[int]] = {}
            for target in (() if self.budget_bytes else layers):
                for key, ids in self._records.get(target, {}).items():
                    ids_set = requests.setdefault(key, set())
                    ids_set.update(ids)
        if self.budget_bytes:
            if bundles:
                timing = ({"consumer_device": consumer_device}
                          if getattr(self.reader, "backward_gemm_observer", None) is not None else {})
                self.reader.warm_backward_layers(bundles, budget_bytes=self.budget_bytes, on_accept=self._accepted, **timing)
            return
        if not requests:
            return
        normalized: dict[str, tuple[int, ...]] = {}
        for key, ids in requests.items():
            selected = sorted(ids)
            if self.max_experts_per_layer is not None:
                selected = selected[: self.max_experts_per_layer]
            normalized[key] = tuple(selected)
        if self.reader.warm_expert_cache(normalized):
            self._accepted(normalized)

    def _accepted(self, requests):
        with self._lock:
            self._prefetches += 1
            self._prefetch_experts += sum(len(ids) for ids in requests.values())

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def detach(self) -> None:
        with self._lock:
            handles, self._handles = self._handles, []
            self._records.clear()
        for handle in handles:
            handle.remove()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "depth": int(self.depth),
                "registered_hooks": len(self._handles),
                "recorded_layers": len(self._records),
                "oracle_prefetches": int(self._prefetches),
                "oracle_prefetch_experts": int(self._prefetch_experts),
            }


class TimestepExpertWarmupPlanner:
    """Rolling top-frequency union of routed experts for each timestep bucket."""

    def __init__(
        self, num_bins: int = 16, window_steps: int = 4, max_experts_per_layer: int = 64
    ) -> None:
        self.num_bins = int(num_bins)
        self.window_steps = int(window_steps)
        self.max_experts_per_layer = int(max_experts_per_layer)
        if not 1 <= self.num_bins <= 64:
            raise ValueError("num_bins must be between 1 and 64.")
        if self.window_steps <= 0:
            raise ValueError("window_steps must be positive.")
        if self.max_experts_per_layer <= 0:
            raise ValueError("max_experts_per_layer must be positive.")
        self._windows: dict[int, deque[dict[str, tuple[int, ...]]]] = {}
        self._records = 0
        self._warm_offers = 0
        self._lock = threading.Lock()

    def bin_for_timestep(self, t: float, max_t: float) -> int:
        maximum = float(max_t)
        if maximum <= 0:
            raise ValueError("max_t must be positive.")
        fraction = min(max(float(t) / maximum, 0.0), 1.0)
        return min(int(fraction * self.num_bins), self.num_bins - 1)

    def record(self, bin_id: int, layer_experts: Mapping[str, Sequence[int]]) -> None:
        bucket = int(bin_id)
        if not 0 <= bucket < self.num_bins:
            raise ValueError("Timestep warmup bin is out of range.")
        normalized = {
            str(key): tuple(sorted({int(value) for value in ids}))
            for key, ids in layer_experts.items()
        }
        with self._lock:
            history = self._windows.get(bucket)
            if history is None:
                history = deque(maxlen=self.window_steps)
                self._windows[bucket] = history
            history.append(normalized)
            self._records += 1

    def plan(self, bin_id: int) -> dict[str, tuple[int, ...]]:
        bucket = int(bin_id)
        if not 0 <= bucket < self.num_bins:
            raise ValueError("Timestep warmup bin is out of range.")
        with self._lock:
            windows = list(self._windows.get(bucket, ()))
        counts: dict[str, Counter[int]] = {}
        for entries in windows:
            for key, ids in entries.items():
                counts.setdefault(key, Counter()).update(ids)
        planned: dict[str, tuple[int, ...]] = {}
        for key, counter in sorted(counts.items()):
            ranked = sorted(counter, key=lambda item: (-counter[item], item))
            planned[key] = tuple(ranked[: self.max_experts_per_layer])
        return planned

    def warm(self, reader: Any, bin_id: int) -> bool:
        planned = self.plan(bin_id)
        if not planned:
            return False
        accepted = bool(reader.warm_expert_cache(planned))
        if accepted:
            with self._lock:
                self._warm_offers += 1
        return accepted

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "num_bins": int(self.num_bins),
                "window_steps": int(self.window_steps),
                "populated_bins": len(self._windows),
                "window_entries": sum(len(history) for history in self._windows.values()),
                "timestep_records": int(self._records),
                "timestep_warm_offers": int(self._warm_offers),
                "max_experts_per_layer": int(self.max_experts_per_layer),
            }


class OnlineLookaheadRouterProbe(nn.Module):
    """Low-rank detached lookahead router trained only against detached targets."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        *,
        rank: int = 16,
        lr: float = 1e-2,
        temperature: float = 1.0,
        num_heads: int = 1,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.temperature = float(temperature)
        self.num_heads = int(num_heads)
        self._lr = float(lr)
        if self.d_model <= 0 or self.num_experts <= 0 or self.num_heads <= 0:
            raise ValueError("d_model, num_experts, and num_heads must be positive.")
        if not 4 <= self.rank <= 128:
            raise ValueError("rank must be between 4 and 128.")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")
        down_scale = float(self.d_model) ** -0.5
        up_scale = float(self.rank) ** -0.5
        self.down = nn.Parameter(torch.randn(self.d_model, self.rank, generator=generator) * down_scale)
        if self.num_heads == 1:
            self.up = nn.Parameter(torch.randn(self.rank, self.num_experts, generator=generator) * up_scale)
        else:
            self.up = nn.Parameter(torch.randn(self.rank, self.num_heads, self.num_experts, generator=generator) * up_scale)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self._lr)
        self._updates = 0
        self._last_loss = 0.0

    def _move_for(self, x_early: torch.Tensor) -> torch.Tensor:
        target_dtype = (
            x_early.dtype if x_early.dtype in (torch.float32, torch.float64) else torch.float32
        )
        x = x_early.detach().to(dtype=target_dtype)
        if self.down.device != x.device or self.down.dtype != target_dtype:
            self.to(device=x.device, dtype=target_dtype)
            # Rebuild SGD so param_groups always bind to the live Parameter objects after device/dtype moves.
            self.optimizer = torch.optim.SGD(self.parameters(), lr=self._lr)
        return x

    def forward(self, x_early: torch.Tensor) -> torch.Tensor:
        hidden = x_early @ self.down
        if self.num_heads == 1:
            return (hidden @ self.up) / self.temperature
        return torch.einsum("...r,rhe->...he", hidden, self.up) / self.temperature

    def predict_top_k(self, x_early: torch.Tensor, k: int) -> torch.Tensor:
        x = self._move_for(x_early)
        width = int(k)
        if not 1 <= width <= self.num_experts:
            raise ValueError("k must be between 1 and num_experts.")
        with torch.no_grad():
            return torch.topk(self.forward(x), width, dim=-1).indices

    @property
    def has_updates(self) -> bool:
        return self._updates > 0

    def observe_and_update(
        self, x_early: torch.Tensor, target_logits: torch.Tensor, *, defer_loss: bool = False,
    ) -> float | None:
        x = self._move_for(x_early)
        target = target_logits.detach().to(device=x.device, dtype=x.dtype)
        if target.shape[-1] != self.num_experts or x.shape[-1] != self.d_model:
            raise ValueError("Lookahead probe input shapes do not match its configured dimensions.")
        expected_target_shape = (
            (*x.shape[:-1], self.num_experts)
            if self.num_heads == 1
            else (*x.shape[:-1], self.num_heads, self.num_experts)
        )
        if tuple(target.shape) != expected_target_shape:
            raise ValueError("Lookahead probe leading dimensions must match target logits.")
        if x.numel() == 0 or target.numel() == 0:
            return 0.0
        with torch.enable_grad():
            logits = self.forward(x)
            flat_logits = logits.reshape(-1, self.num_experts)
            flat_target = target.reshape(-1, self.num_experts)
            loss = F.kl_div(
                F.log_softmax(flat_logits, dim=-1),
                F.softmax(flat_target, dim=-1),
                reduction="batchmean",
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        self._updates += 1
        self._last_loss = loss.detach()
        return None if defer_loss else float(self._last_loss)

    def snapshot(self) -> dict[str, int | float]:
        return {
            "d_model": int(self.d_model),
            "num_experts": int(self.num_experts),
            "rank": int(self.rank),
            "online_updates": int(self._updates),
            "online_last_kl": float(self._last_loss),
        }


__all__ = [
    "BackwardExpertOraclePrefetcher",
    "OnlineLookaheadRouterProbe",
    "TimestepExpertWarmupPlanner",
]
