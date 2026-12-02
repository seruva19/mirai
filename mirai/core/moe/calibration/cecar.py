"""Bounded native reuse traces and reproducible CECAR predictor fitting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from mirai.core.moe.adaptation.cache_aware_router import (
    ReuseDistanceScorer, ReusePredictorArtifact, validate_cecar_execution_signature,
)

_MAX_LINE = 1024 * 1024
_MAX_BYTES = 1024 * 1024 * 1024
_MAX_VISITS = 1_000_000


def _encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _sha(value: Any) -> str:
    return hashlib.sha256(_encoded(value)).hexdigest()


class ReuseTraceWriter:
    """Append complete visits; a missing or invalid footer marks an incomplete trace."""

    def __init__(self, path: str | Path, *, lineage: dict[str, Any],
                 trajectories: list[dict[str, Any]], transfer_accounting: str,
                 execution: dict[str, Any],
                 max_bytes: int, max_visits: int) -> None:
        if (type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_BYTES
                or type(max_visits) is not int or not 1 <= max_visits <= _MAX_VISITS):
            raise ValueError("Invalid CECAR trace size or visit bound.")
        validate_cecar_execution_signature(execution)
        self.path = Path(path)
        self._file = self.path.open("xb")
        self._digest = hashlib.sha256()
        self._bytes, self.visits = 0, 0
        self.max_bytes, self.max_visits = max_bytes, max_visits
        self.trajectories = trajectories
        self.totals = {split: {key: 0 for key in ("requests", "requested_rows", "hit_rows", "miss_rows",
                                                   "unique_rows", "bytes")}
                       for split in ("train", "held_out")}
        try:
            self._write({"type": "header", "format": "mirai.cecar.trace", "version": 1,
                         "lineage": lineage, "trajectories": trajectories,
                         "transfer_accounting": transfer_accounting, "execution": execution}, hashed=True)
        except BaseException:
            self._file.close()
            raise

    def _write(self, record: dict[str, Any], *, hashed: bool) -> None:
        data = _encoded(record)
        if len(data) > _MAX_LINE or self._bytes + len(data) > self.max_bytes:
            raise ValueError("CECAR trace byte or record bound exceeded.")
        self._file.write(data)
        self._bytes += len(data)
        if hashed:
            self._digest.update(data)

    def append(self, record: dict[str, Any]) -> None:
        if self.visits >= self.max_visits:
            raise ValueError("CECAR trace visit bound exceeded.")
        self._write({"type": "visit", **record}, hashed=True)
        split = self.trajectories[record["trajectory"]]["split"]
        for key, value in record["cache_loads"].items():
            self.totals[split][key] += value
        self.visits += 1

    def finish(self, *, expected_visits: int) -> None:
        if self.visits != expected_visits:
            raise ValueError("CECAR trace is missing native layer visits.")
        self._write({"type": "footer", "visits": self.visits,
                     "sha256": self._digest.hexdigest()}, hashed=False)
        self._file.flush()
        self._file.close()

    def close(self) -> None:
        self._file.close()


def _reverse_lines(path: Path) -> Iterator[bytes]:
    with path.open("rb") as stream:
        stream.seek(0, 2)
        position = stream.tell()
        pending = b""
        while position:
            size = min(position, 65536)
            position -= size
            stream.seek(position)
            parts = (stream.read(size) + pending).split(b"\n")
            pending = parts.pop(0)
            for line in reversed(parts):
                if line:
                    yield line + b"\n"
            if len(pending) > _MAX_LINE:
                raise ValueError("CECAR trace record exceeds its bound.")
        if pending:
            yield pending + b"\n"


@dataclass(frozen=True)
class ReuseTraceInfo:
    lineage: dict[str, Any]
    trajectories: list[dict[str, Any]]
    visits: int
    sha256: str
    transfer_accounting: str
    file_stamp: tuple[int, int, int, int, int]
    execution: dict[str, Any]


def _file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    state = path.stat()
    return (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns)


def inspect_reuse_trace(path: str | Path) -> ReuseTraceInfo:
    """Validate complete framing, split, route layout, ordering and content digest."""
    path = Path(path)
    stamp = _file_stamp(path)
    if not 0 < stamp[2] <= _MAX_BYTES:
        raise ValueError("CECAR trace size is invalid.")
    digest = hashlib.sha256()
    header = footer = None
    visits = 0
    with path.open("rb") as stream:
        while raw := stream.readline(_MAX_LINE + 1):
            if len(raw) > _MAX_LINE or not raw.endswith(b"\n"):
                raise ValueError("CECAR trace record is truncated or oversized.")
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid CECAR trace JSON.") from exc
            if not isinstance(row, dict) or footer is not None:
                raise ValueError("Invalid CECAR trace framing.")
            if header is None:
                if (set(row) != {"type", "format", "version", "lineage", "trajectories", "transfer_accounting", "execution"}
                        or row["type"] != "header" or row["format"] != "mirai.cecar.trace"
                        or row["version"] != 1 or not isinstance(row["lineage"], dict)
                        or not isinstance(row["trajectories"], list) or not 1 <= len(row["trajectories"]) <= 1024
                        or row["transfer_accounting"] not in {"cache_loads_only", "cpu_to_cuda_cache_load_subset"}):
                    raise ValueError("Invalid CECAR trace header.")
                header = row
                validate_cecar_execution_signature(row["execution"])
                trajectories = row["trajectories"]
                if any(not isinstance(item, dict) or set(item) != {"split", "prompt_sha256", "request_sha256", "seed"}
                       or item["split"] not in {"train", "held_out"}
                       or not isinstance(item["prompt_sha256"], str)
                       or len(item["prompt_sha256"]) != 64
                       or any(c not in "0123456789abcdef" for c in item["prompt_sha256"])
                       or not isinstance(item["request_sha256"], str) or len(item["request_sha256"]) != 64
                       or any(c not in "0123456789abcdef" for c in item["request_sha256"])
                       or type(item["seed"]) is not int or not 0 <= item["seed"] < 2**63 for item in trajectories):
                    raise ValueError("Invalid CECAR trace trajectory metadata.")
                train = {v["prompt_sha256"] for v in trajectories if v["split"] == "train"}
                held_out = {v["prompt_sha256"] for v in trajectories if v["split"] == "held_out"}
                if not train or not held_out or train & held_out:
                    raise ValueError("CECAR prompt splits must be nonempty and disjoint.")
                try:
                    scope = row["lineage"]["scope"]
                    layers = scope["layers"]
                    steps = scope["steps"]
                    cfg_scale = scope["cfg_scale"]
                    if (not isinstance(layers, list) or not layers or type(steps) is not int or steps < 1
                            or type(cfg_scale) not in (int, float) or not math.isfinite(cfg_scale)):
                        raise ValueError
                    names = [layer["name"] for layer in layers]
                    mappings = [layer["mapping"] for layer in layers]
                    if (len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names)
                            or set(names) != set(row["execution"]["layers"])
                            or any(not isinstance(mapping, list) or not mapping
                                   or any(type(x) is not int or x < 0 for x in mapping)
                                   for mapping in mappings)):
                        raise ValueError
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("Invalid CECAR trace topology.") from exc
                branches = ("cond", "uncond") if cfg_scale > 1 else ("cond",)
                expected = len(trajectories) * steps * len(branches) * len(layers)
                if expected > _MAX_VISITS:
                    raise ValueError("CECAR trace visit bound exceeded.")
            elif row.get("type") == "footer":
                footer = row
                if (set(row) != {"type", "visits", "sha256"} or row["visits"] != visits
                        or row["sha256"] != digest.hexdigest() or visits != expected):
                    raise ValueError("Incomplete or damaged CECAR trace.")
                continue
            else:
                if row.get("type") != "visit" or visits >= expected:
                    raise ValueError("Invalid CECAR visit framing.")
                per_step = len(branches) * len(layers)
                trajectory, within = divmod(visits, steps * per_step)
                step, within = divmod(within, per_step)
                branch_idx, layer_idx = divmod(within, len(layers))
                mapping = mappings[layer_idx]
                physical_count = max(mapping) + 1
                if (set(row) != {"type", "trajectory", "step", "branch", "layer", "features", "hot",
                                "selected_logical", "executed_physical", "cache_loads"}
                        or (row["trajectory"], row["step"], row["branch"], row["layer"])
                        != (trajectory, step, branches[branch_idx], names[layer_idx])
                        or not isinstance(row["features"], list) or len(row["features"]) != physical_count
                        or any(not isinstance(x, list) or len(x) != 2
                               or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                                      for v in x) for x in row["features"])
                        or not isinstance(row["hot"], list) or len(row["hot"]) != physical_count
                        or any(type(x) is not bool for x in row["hot"])
                        or not isinstance(row["selected_logical"], list)
                        or any(type(x) is not int or not 0 <= x < len(mapping) for x in row["selected_logical"])
                        or row["selected_logical"] != sorted(set(row["selected_logical"]))
                        or not isinstance(row["executed_physical"], list)
                        or any(type(x) is not int or x not in mapping for x in row["executed_physical"])
                        or row["executed_physical"] != sorted(set(row["executed_physical"]))
                        or not set(row["executed_physical"]).issubset({mapping[x] for x in row["selected_logical"]})
                        or not isinstance(row["cache_loads"], dict)
                        or set(row["cache_loads"]) != {"requests", "requested_rows", "hit_rows", "miss_rows",
                                                       "unique_rows", "bytes"}
                        or any(type(v) is not int or v < 0 for v in row["cache_loads"].values())):
                    raise ValueError("Invalid CECAR visit or physical cache observation.")
                visits += 1
            digest.update(raw)
    if _file_stamp(path) != stamp:
        raise ValueError("CECAR trace changed during validation.")
    if header is None or footer is None:
        raise ValueError("Incomplete CECAR trace: footer is missing.")
    return ReuseTraceInfo(header["lineage"], header["trajectories"], visits, footer["sha256"],
                          header["transfer_accounting"], stamp, header["execution"])


def labeled_reuse_samples(path: str | Path, info: ReuseTraceInfo) -> Iterator[tuple[str, list[float], bool, int | None]]:
    """Yield the next observed access in the same trajectory, layer and CFG branch.

    One means the access in this visit; ``None`` is right-censored at the end
    of the trajectory and must not be used as a regression target.
    """
    path = Path(path)
    if _file_stamp(path) != info.file_stamp:
        raise ValueError("CECAR trace changed after validation.")
    layers = {layer["name"]: layer for layer in info.lineage["scope"]["layers"]}
    future: dict[tuple[int, str, str], dict[int, int]] = {}
    for raw in _reverse_lines(path):
        row = json.loads(raw)
        if row.get("type") != "visit":
            continue
        key = (row["trajectory"], row["layer"], row["branch"])
        # Reverse traversal completes one trajectory before opening the previous one.
        future = {k: v for k, v in future.items() if k[0] == key[0]}
        next_access = future.setdefault(key, {})
        for physical in row["executed_physical"]:
            next_access[physical] = row["step"]
        for physical in sorted(set(layers[row["layer"]]["mapping"])):
            next_step = next_access.get(physical)
            distance = None if next_step is None else next_step - row["step"] + 1
            yield (info.trajectories[row["trajectory"]]["split"], row["features"][physical],
                   row["hot"][physical], distance)
    if _file_stamp(path) != info.file_stamp:
        raise ValueError("CECAR trace changed during fitting.")


def fit_reuse_trace(path: str | Path, *, seed: int, capacity: int, capacity_scale: int,
                    margin_index: int, strength: float, hidden_size: int = 32,
                    epochs: int = 10, batch_size: int = 256,
                    learning_rate: float = 0.001) -> tuple[ReusePredictorArtifact, dict[str, Any]]:
    """Fit each head only on its observed hot or cold samples, streaming bounded batches."""
    if (type(seed) is not int or not 0 <= seed < 2**63 or type(epochs) is not int or not 1 <= epochs <= 10000
            or type(batch_size) is not int or not 1 <= batch_size <= 65536
            or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Invalid CECAR fit seed or optimizer bounds.")
    info = inspect_reuse_trace(path)
    stats = {split: {"hot": 0, "cold": 0, "censored": 0} for split in ("train", "held_out")}
    training_digest = hashlib.sha256()
    for split, features, hot, target in labeled_reuse_samples(path, info):
        if target is None:
            stats[split]["censored"] += 1
        else:
            stats[split]["hot" if hot else "cold"] += 1
            if split == "train":
                training_digest.update(_encoded([features, hot, target]))
    if not stats["train"]["hot"] or not stats["train"]["cold"]:
        raise ValueError("CECAR fit requires observed training targets for both hot and cold states.")
    if not stats["held_out"]["hot"] + stats["held_out"]["cold"]:
        raise ValueError("CECAR held-out split has no observed targets.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        scorer = ReuseDistanceScorer(hidden_size)
    optimizer = torch.optim.Adam(scorer.parameters(), lr=float(learning_rate))
    updates = 0
    batch: list[tuple[list[float], bool, int]] = []

    def update() -> None:
        nonlocal updates
        if not batch:
            return
        features = torch.tensor([v[0] for v in batch], dtype=torch.float32)
        hot = torch.tensor([v[1] for v in batch], dtype=torch.bool)
        targets = torch.tensor([v[2] for v in batch], dtype=torch.float32)
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float32)
        for mask, network in ((hot, scorer.hot), (~hot, scorer.cold)):
            if bool(mask.any()):
                loss = loss + F.mse_loss(F.softplus(network(features[mask]).squeeze(-1)), targets[mask])
        if not bool(torch.isfinite(loss)):
            raise ValueError("CECAR fit produced a non-finite loss.")
        loss.backward()
        optimizer.step()
        updates += 1
        batch.clear()

    for _ in range(epochs):
        for split, features, hot, target in labeled_reuse_samples(path, info):
            if split == "train" and target is not None:
                batch.append((features, hot, target))
                if len(batch) == batch_size:
                    update()
        update()
    squared = {"hot": 0.0, "cold": 0.0}
    with torch.no_grad():
        for split, features, hot, target in labeled_reuse_samples(path, info):
            if split == "held_out" and target is not None:
                network = scorer.hot if hot else scorer.cold
                prediction = float(F.softplus(network(torch.tensor([features], dtype=torch.float32))).item())
                squared["hot" if hot else "cold"] += (prediction - target) ** 2
    stats["held_out"]["mse"] = {key: squared[key] / stats["held_out"][key] if stats["held_out"][key] else None
                                 for key in ("hot", "cold")}
    held_out = [v for v in info.trajectories if v["split"] == "held_out"]
    artifact = ReusePredictorArtifact(
        lineage=info.lineage, hidden_size=hidden_size, capacity=capacity, capacity_scale=capacity_scale,
        margin_index=margin_index, strength=float(strength),
        training={"examples": stats["train"]["hot"] + stats["train"]["cold"], "steps": updates,
                  "data_sha256": training_digest.hexdigest(), "seed": seed, "epochs": epochs,
                  "batch_size": batch_size, "learning_rate": float(learning_rate),
                  "censored": stats["train"]["censored"], "trace_sha256": info.sha256,
                  "held_out_sha256": _sha(held_out), "execution": info.execution},
        weights={key: value.detach().tolist() for key, value in scorer.state_dict().items()},
    )
    artifact.validate()
    return artifact, stats
