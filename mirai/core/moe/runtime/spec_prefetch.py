"""Bounded next-layer transfer prediction (https://arxiv.org/abs/2607.24787)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_MAX_FILE = 256 * 1024 * 1024
_MAX_COEFFICIENTS = 4_000_000
_TOKEN_CHUNK = 1024


@dataclass(frozen=True)
class TransferWindow:
    """Measured overlap and transfer costs for a single adjacent layer pair."""

    max_experts: int
    max_bytes: int
    window_us: float
    bytes_per_second: float
    transfer_overhead_us: float

    def __post_init__(self) -> None:
        if (type(self.max_experts) is not int or not 1 <= self.max_experts <= 4096
                or type(self.max_bytes) is not int or not 1 <= self.max_bytes <= 2**40
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in (self.window_us, self.bytes_per_second, self.transfer_overhead_us))
                or self.window_us <= 0 or self.bytes_per_second <= 0 or self.transfer_overhead_us < 0):
            raise ValueError("Invalid speculative prefetch transfer window.")

    def fits(self, *, size: int, transfers: int) -> bool:
        if type(size) is not int or size < 0 or type(transfers) is not int or transfers < 0:
            raise ValueError("Invalid speculative prefetch transfer cost.")
        elapsed_us = transfers * self.transfer_overhead_us + size * 1_000_000 / self.bytes_per_second
        return size <= self.max_bytes and elapsed_us <= self.window_us


@dataclass(frozen=True)
class TransferCandidate:
    expert: int
    sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        if (type(self.expert) is not int or self.expert < 0 or not isinstance(self.sizes, tuple)
                or not self.sizes or any(type(size) is not int or size < 0 for size in self.sizes)):
            raise ValueError("Invalid speculative transfer candidate.")


def plan_window(candidates: tuple[TransferCandidate, ...], window: TransferWindow,
                *, projection_limit: int) -> tuple[TransferCandidate, ...]:
    """Select ranked whole experts, counting only absent or non-pending projections."""
    if (not isinstance(candidates, tuple) or not isinstance(window, TransferWindow)
            or type(projection_limit) is not int or projection_limit < 1
            or len(candidates) > 4096 or any(not isinstance(x, TransferCandidate) for x in candidates)
            or len({x.expert for x in candidates}) != len(candidates)):
        raise ValueError("Invalid speculative prefetch candidates or bound.")
    result: list[TransferCandidate] = []
    size = transfers = 0
    for candidate in candidates:
        missing = sum(value > 0 for value in candidate.sizes)
        if not missing:
            continue
        next_size, next_transfers = size + sum(candidate.sizes), transfers + missing
        if (len(result) < window.max_experts and next_transfers <= projection_limit
                and window.fits(size=next_size, transfers=next_transfers)):
            result.append(candidate)
            size, transfers = next_size, next_transfers
    return tuple(result)


@dataclass(frozen=True)
class SpecPrefetchAdapter:
    source: str
    target: str
    down: torch.Tensor
    up: torch.Tensor
    window: TransferWindow

    def validate(self) -> None:
        if (not isinstance(self.source, str) or not self.source.strip()
                or not isinstance(self.target, str) or not self.target.strip() or self.source == self.target
                or not isinstance(self.down, torch.Tensor) or not isinstance(self.up, torch.Tensor)
                or self.down.device.type != "cpu" or self.up.device.type != "cpu"
                or self.down.ndim != 2 or self.up.ndim != 2
                or not 1 <= self.down.shape[0] <= 1024 or not 1 <= self.down.shape[1] <= 16384
                or not 1 <= self.up.shape[0] <= 4096 or self.up.shape[1] != self.down.shape[0]
                or not self.down.is_floating_point() or not self.up.is_floating_point()
                or not bool(torch.isfinite(self.down).all()) or not bool(torch.isfinite(self.up).all())
                or not isinstance(self.window, TransferWindow)):
            raise ValueError("Invalid speculative prefetch adapter.")


@dataclass(frozen=True)
class SpecPrefetchArtifact:
    lineage: dict[str, Any]
    training: dict[str, Any]
    adapters: tuple[SpecPrefetchAdapter, ...]

    @classmethod
    def from_payload(cls, payload: Any, *, expected_lineage: dict[str, Any]) -> "SpecPrefetchArtifact":
        if (not isinstance(payload, dict) or set(payload) != {"format", "version", "lineage", "training", "adapters"}
                or payload["format"] != "mirai.spec_prefetch" or payload["version"] != 1
                or not isinstance(payload["lineage"], dict) or not isinstance(expected_lineage, dict)):
            raise ValueError("Invalid speculative prefetch artifact schema.")
        try:
            actual = json.dumps(payload["lineage"], sort_keys=True, separators=(",", ":"), allow_nan=False)
            expected = json.dumps(expected_lineage, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid speculative prefetch lineage.") from exc
        if actual != expected:
            raise ValueError("Speculative prefetch model, adapter, layout, sampling or device lineage mismatch.")
        training = payload["training"]
        if (not isinstance(training, dict) or set(training) != {
                "trace_sha256", "profile_sha256", "train_rows", "held_out_rows"}
                or any(not isinstance(training[k], str) or len(training[k]) != 64
                       or any(c not in "0123456789abcdef" for c in training[k])
                       for k in ("trace_sha256", "profile_sha256"))
                or any(type(training[k]) is not int or training[k] < 1 for k in ("train_rows", "held_out_rows"))):
            raise ValueError("Invalid speculative prefetch training provenance.")
        rows = payload["adapters"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 1024:
            raise ValueError("Speculative prefetch requires bounded adjacent-layer adapters.")
        adapters = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"source", "target", "down", "up", "window"}:
                raise ValueError("Invalid speculative prefetch adapter schema.")
            window = row["window"]
            if not isinstance(window, dict) or set(window) != {
                "max_experts", "max_bytes", "window_us", "bytes_per_second", "transfer_overhead_us"
            }:
                raise ValueError("Invalid speculative prefetch window schema.")
            adapter = SpecPrefetchAdapter(row["source"], row["target"], row["down"], row["up"],
                                          TransferWindow(**window))
            adapter.validate()
            adapters.append(adapter)
        if sum(a.down.numel() + a.up.numel() for a in adapters) > _MAX_COEFFICIENTS:
            raise ValueError("Speculative prefetch adapter exceeds its coefficient bound.")
        return cls(payload["lineage"], training, tuple(adapters))

    @classmethod
    def load(cls, path: str | Path, *, expected_lineage: dict[str, Any]) -> "SpecPrefetchArtifact":
        with Path(path).open("rb") as stream:
            raw = stream.read(_MAX_FILE + 1)
        if len(raw) > _MAX_FILE:
            raise ValueError("Speculative prefetch artifact exceeds its file bound.")
        return cls.from_payload(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True),
                                expected_lineage=expected_lineage)


def export_spec_prefetch_artifact(path: str | Path, payload: dict[str, Any], *,
                                  expected_lineage: dict[str, Any]) -> None:
    """Validate and exclusively create an artifact from a trusted external trainer."""
    SpecPrefetchArtifact.from_payload(payload, expected_lineage=expected_lineage)
    output = io.BytesIO()
    torch.save(payload, output)
    if output.tell() > _MAX_FILE:
        raise ValueError("Speculative prefetch artifact exceeds its file bound.")
    with Path(path).open("xb") as stream:
        stream.write(output.getbuffer())


def predict_priorities(tokens: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
                       valid: torch.Tensor | None = None) -> tuple[int, ...]:
    """Rank aggregate next-layer probability without materializing token-wide scores."""
    if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or not tokens.is_floating_point()
            or down.ndim != 2 or up.ndim != 2 or tokens.shape[1] != down.shape[1]
            or up.shape[1] != down.shape[0] or down.device != tokens.device or up.device != tokens.device
            or (valid is not None and (valid.device != tokens.device or not valid.is_contiguous()
                                       or valid.numel() != tokens.shape[0]))):
        raise ValueError("Speculative prediction inputs do not match the adapter.")
    if valid is not None:
        valid = valid.view(-1)
    scores = torch.zeros(up.shape[0], dtype=torch.float32, device=tokens.device)
    observed = 0
    with torch.amp.autocast(tokens.device.type, enabled=False):
        for start in range(0, tokens.shape[0], _TOKEN_CHUNK):
            chunk = tokens[start:start + _TOKEN_CHUNK].float()
            if valid is not None:
                chunk = chunk[valid[start:start + _TOKEN_CHUNK].bool()]
            if chunk.numel():
                observed += chunk.shape[0]
                scores.add_(F.linear(F.linear(chunk, down), up).softmax(-1).sum(0))
    if not observed:
        return ()
    host = scores.cpu()
    if not bool(torch.isfinite(host).all()):
        raise ValueError("Speculative prediction produced non-finite priorities.")
    return tuple(int(value) for value in torch.argsort(host, descending=True, stable=True).tolist())
