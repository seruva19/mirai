"""Inference-only decoupled MAGI-2 top-k schedules and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

import torch


_RANGE_KEY = re.compile(r"^([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:\s*-\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?$")


def _strict_nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"inference.{name} must be a non-negative integer.")
    return value


@dataclass(frozen=True)
class Magi2InferenceTopKRule:
    """One ``(k1, k2)`` inference routing rule."""

    k1: int
    k2: int

    def __post_init__(self) -> None:
        if type(self.k1) is not int or type(self.k2) is not int:
            raise ValueError("MAGI-2 inference top-k schedule k1 and k2 must be integers.")
        if self.k1 < 1:
            raise ValueError("MAGI-2 inference top-k schedule requires k1 >= 1.")
        if self.k2 < self.k1:
            raise ValueError("MAGI-2 inference top-k schedule requires k2 >= k1.")

    def as_tuple(self) -> tuple[int, int]:
        return self.k1, self.k2


def _parse_rule(value: Any, *, where: str) -> Magi2InferenceTopKRule:
    if not isinstance(value, Mapping) or set(value) != {"k1", "k2"}:
        raise ValueError(f"MAGI-2 inference top-k schedule {where} must be an object with exactly k1 and k2.")
    try:
        return Magi2InferenceTopKRule(k1=value["k1"], k2=value["k2"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MAGI-2 inference top-k schedule {where}: {exc}") from exc


def _parse_bucket_key(key: Any, *, where: str) -> tuple[float, float]:
    if type(key) is int:
        return float(key), float(key)
    if not isinstance(key, str):
        raise ValueError(f"MAGI-2 inference top-k schedule {where} keys must be strings.")
    match = _RANGE_KEY.fullmatch(key.strip())
    if match is None:
        raise ValueError(
            f"MAGI-2 inference top-k schedule {where} key {key!r} must be a number or inclusive start-end range."
        )
    start = float(match.group(1))
    end = float(match.group(2) if match.group(2) is not None else match.group(1))
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError(f"MAGI-2 inference top-k schedule {where} key {key!r} is not a valid ordered range.")
    return start, end


def _parse_rule_table(value: Any, *, where: str) -> tuple[tuple[float, float, Magi2InferenceTopKRule], ...]:
    if value in (None, {}):
        return ()
    if not isinstance(value, Mapping):
        raise ValueError(f"MAGI-2 inference top-k schedule {where} must be an object keyed by index or range.")
    rules = []
    for key, item in value.items():
        start, end = _parse_bucket_key(key, where=where)
        rules.append((start, end, _parse_rule(item, where=f"{where}[{key!r}]")))
    rules.sort(key=lambda item: (item[0], item[1]))
    for (start, end, _), (next_start, next_end, _) in zip(rules, rules[1:]):
        if next_start <= end:
            raise ValueError(f"MAGI-2 inference top-k schedule {where} contains overlapping ranges.")
        _ = next_end
    return tuple(rules)


@dataclass(frozen=True)
class Magi2InferenceTopKSchedule:
    """Resolved global, layer, timestep, and layer/timestep top-k rules."""

    global_rule: Magi2InferenceTopKRule | None = None
    layer_rules: tuple[tuple[float, float, Magi2InferenceTopKRule], ...] = ()
    timestep_rules: tuple[tuple[float, float, Magi2InferenceTopKRule], ...] = ()
    layer_timestep_rules: tuple[tuple[float, float, tuple[tuple[float, float, Magi2InferenceTopKRule], ...]], ...] = ()

    @staticmethod
    def _select(rules: tuple[tuple[float, float, Magi2InferenceTopKRule], ...], bucket: float) -> Magi2InferenceTopKRule | None:
        for start, end, rule in rules:
            if start <= bucket <= end:
                return rule
        return None

    def resolve_inference_decoupled_topk(
        self,
        layer_index: int | float,
        timestep_bucket: int | float | None = None,
    ) -> tuple[int, int] | None:
        """Resolve one rule, with layer/timestep rules taking precedence."""

        layer = float(layer_index)
        timestep = None if timestep_bucket is None else float(timestep_bucket)
        if timestep is not None:
            for layer_start, layer_end, timestep_rules in self.layer_timestep_rules:
                if layer_start <= layer <= layer_end:
                    rule = self._select(timestep_rules, timestep)
                    if rule is not None:
                        return rule.as_tuple()
        rule = self._select(self.layer_rules, layer)
        if rule is not None:
            return rule.as_tuple()
        if timestep is not None:
            rule = self._select(self.timestep_rules, timestep)
            if rule is not None:
                return rule.as_tuple()
        return None if self.global_rule is None else self.global_rule.as_tuple()

    @property
    def enabled(self) -> bool:
        return bool(self.global_rule or self.layer_rules or self.timestep_rules or self.layer_timestep_rules)


def _parse_layer_timesteps(value: Any) -> tuple[tuple[float, float, tuple[tuple[float, float, Magi2InferenceTopKRule], ...]], ...]:
    if value in (None, {}):
        return ()
    if not isinstance(value, Mapping):
        raise ValueError("MAGI-2 inference top-k schedule layer_timesteps must be an object.")
    result = []
    for key, table in value.items():
        layer_start, layer_end = _parse_bucket_key(key, where="layer_timesteps")
        result.append((layer_start, layer_end, _parse_rule_table(table, where=f"layer_timesteps[{key!r}]")))
    result.sort(key=lambda item: (item[0], item[1]))
    return tuple(result)


def parse_moe_inference_topk_schedule(
    source: str = "",
    *,
    moe_inference_topk: int = 0,
    moe_inference_norm_topk: int = 0,
) -> Magi2InferenceTopKSchedule:
    """Parse the optional inline JSON or JSON-file schedule.

    Numeric keys are inclusive scalar buckets; ``start-end`` keys are inclusive
    ranges. ``layers`` and ``layer_timesteps`` use transformer block indexes,
    while ``timesteps`` uses the scalar timestep/sigma value supplied by the
    sampler. ``k1`` is the executed top-k and ``k2`` is the normalization top-k.
    """

    k1 = _strict_nonnegative_int(moe_inference_topk, "moe_inference_topk")
    k2 = _strict_nonnegative_int(moe_inference_norm_topk, "moe_inference_norm_topk")
    if type(source) is not str:
        raise ValueError("inference.moe_inference_topk_schedule must be a string.")
    source = source.strip()
    if k2 and k1 and k2 < k1:
        raise ValueError("inference.moe_inference_norm_topk must be >= inference.moe_inference_topk.")
    if k2 and not k1 and not source:
        raise ValueError(
            "inference.moe_inference_norm_topk requires inference.moe_inference_topk or inference.moe_inference_topk_schedule."
        )
    global_rule = None
    if k1:
        global_rule = Magi2InferenceTopKRule(k1=k1, k2=k2 or k1)
    if not source:
        return Magi2InferenceTopKSchedule(global_rule=global_rule)

    text = source
    if not source.startswith("{"):
        path = Path(source).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"Unable to read inference.moe_inference_topk_schedule: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"inference.moe_inference_topk_schedule is malformed JSON: {exc.msg}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("inference.moe_inference_topk_schedule must contain a JSON object.")
    allowed = {"global", "layers", "timesteps", "timestep_buckets", "layer_timesteps"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"inference.moe_inference_topk_schedule has unknown sections: {unknown}.")
    if "timesteps" in payload and "timestep_buckets" in payload:
        raise ValueError("Use only one of timesteps or timestep_buckets in the MAGI-2 inference top-k schedule.")
    schedule_global = payload.get("global")
    if schedule_global is not None:
        global_rule = _parse_rule(schedule_global, where="global")
    schedule = Magi2InferenceTopKSchedule(
        global_rule=global_rule,
        layer_rules=_parse_rule_table(payload.get("layers"), where="layers"),
        timestep_rules=_parse_rule_table(
            payload.get("timesteps", payload.get("timestep_buckets")), where="timesteps"
        ),
        layer_timestep_rules=_parse_layer_timesteps(payload.get("layer_timesteps")),
    )
    if not schedule.enabled:
        raise ValueError("inference.moe_inference_topk_schedule must define at least one rule.")
    return schedule


class Magi2InferenceTopKLayerTelemetry:
    """Device-resident union accumulator for one routed MAGI-2 layer."""

    def __init__(self, *, layer_index: int, module_name: str, total_experts: int, num_heads: int, head_experts: int) -> None:
        self.layer_index = int(layer_index)
        self.module_name = str(module_name)
        self.total_experts = int(total_experts)
        self.num_heads = int(num_heads)
        self.head_experts = int(head_experts)
        self._mask: torch.Tensor | None = None
        self._observations = 0
        self._effective: tuple[int, int, int] | None = None

    def observe(self, topk_indices: torch.Tensor, k1: int, k2: int, k_train: int) -> None:
        if self._mask is None:
            self._mask = torch.zeros(self.total_experts, dtype=torch.bool, device=topk_indices.device)
        if self._mask.device != topk_indices.device:
            raise ValueError("MAGI-2 inference top-k telemetry cannot change devices while active.")
        heads = torch.arange(topk_indices.shape[0], device=topk_indices.device, dtype=topk_indices.dtype)
        flattened = (topk_indices + heads[:, None, None] * self.head_experts).reshape(-1)
        self._mask.scatter_(0, flattened, True)
        self._observations += 1
        self._effective = (int(k1), int(k2), int(k_train))

    def report(self) -> dict[str, Any]:
        unique = 0 if self._mask is None else int(self._mask.sum().item())
        k1 = k2 = k_train = 0
        if self._effective is not None:
            k1, k2, k_train = self._effective
        return {
            "layer_index": self.layer_index,
            "module": self.module_name,
            "k1": k1,
            "k2": k2,
            "k_train": k_train,
            "observations": self._observations,
            "unique_experts": unique,
            "total_experts": self.total_experts,
            "unique_experts_union_fraction": (unique / self.total_experts) if self.total_experts else 0.0,
        }
