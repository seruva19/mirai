"""Bounded offline fitting for next-layer speculative expert transfers.

Trace rows cover every adjacent pair for one trajectory, step and CFG branch,
in lineage order. Probabilities are native router scores normalized across all
experts; expert indices retain the native router's actual selection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.spec_prefetch import TransferWindow, export_spec_prefetch_artifact

_MAX_TRACE_BYTES = 256 * 1024 * 1024
_MAX_PROFILE_BYTES = 4 * 1024 * 1024
_MAX_TENSOR_BYTES = 192 * 1024 * 1024
_MAX_ROWS = 8192
_MAX_COEFFICIENTS = 4_000_000
_METRIC_CHUNK = 1024


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Speculative prefetch identity must be finite JSON data.") from exc


def identity_sha256(value: Any) -> str:
    """Hash canonical request or positive/negative prompt identity JSON."""
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def split_for_prompt(prompt_sha256: str) -> str:
    """Assign complete prompts, including all their seeds, to one fixed split."""
    if not _sha(prompt_sha256):
        raise ValueError("Speculative prefetch prompt identity must be a SHA-256 digest.")
    digest = hashlib.sha256(("mirai.spec_prefetch.split.v1:" + prompt_sha256).encode("ascii")).digest()
    return "held_out" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def _read_bounded(path: str | Path, limit: int) -> tuple[bytes, str]:
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Speculative prefetch input exceeds its file bound.")
    return raw, hashlib.sha256(raw).hexdigest()


def _topology(lineage: Any) -> tuple[dict[str, Any], ...]:
    required = {"model_sha256", "adapter_sha256", "scope", "cache", "layers", "execution", "device", "prediction"}
    if (not isinstance(lineage, dict) or set(lineage) != required
            or not _sha(lineage["model_sha256"]) or not _sha(lineage["adapter_sha256"])
            or any(not isinstance(lineage[k], dict) or not lineage[k]
                   for k in ("scope", "cache", "execution", "device"))
            or type(lineage["scope"].get("steps")) is not int or lineage["scope"]["steps"] < 1
            or lineage["prediction"] != "same-branch-adjacent-router-input-low-rank/v1"):
        raise ValueError("Invalid speculative prefetch lineage.")
    if len(_canonical(lineage)) > _MAX_PROFILE_BYTES:
        raise ValueError("Speculative prefetch lineage exceeds its size bound.")
    layers = lineage["layers"]
    if not isinstance(layers, list) or not 2 <= len(layers) <= 1025:
        raise ValueError("Speculative prefetch lineage needs bounded adjacent layers.")
    names = set()
    for layer in layers:
        if (not isinstance(layer, dict) or not isinstance(layer.get("layer"), str)
                or not layer["layer"].strip() or len(layer["layer"]) > 1024
                or layer["layer"] in names
                or type(layer.get("input_dim")) is not int or not 1 <= layer["input_dim"] <= 16384
                or type(layer.get("num_experts")) is not int or not 1 <= layer["num_experts"] <= 4096
                or type(layer.get("top_k")) is not int or not 1 <= layer["top_k"] <= layer["num_experts"]):
            raise ValueError("Invalid speculative prefetch layer topology.")
        names.add(layer["layer"])
    return tuple(layers)


def _tensor(value: Any, dtype: tuple[torch.dtype, ...], shape: tuple[int | None, ...]) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
            or value.dtype not in dtype or value.requires_grad or value.ndim != len(shape)
            or any(expected is not None and value.shape[i] != expected for i, expected in enumerate(shape))
            or not value.is_contiguous() or value.storage_offset() != 0
            or value.untyped_storage().nbytes() != value.numel() * value.element_size()):
        raise ValueError("Invalid speculative prefetch trace tensor.")
    return value


@dataclass(frozen=True)
class SpecPrefetchTraceRow:
    trajectory_id: str
    prompt_sha256: str
    step: int
    branch: str
    source: str
    target: str
    inputs: torch.Tensor
    target_probabilities: torch.Tensor
    target_experts: torch.Tensor

    @property
    def split(self) -> str:
        return split_for_prompt(self.prompt_sha256)


@dataclass(frozen=True)
class SpecPrefetchTrace:
    lineage: dict[str, Any]
    rows: tuple[SpecPrefetchTraceRow, ...]
    sha256: str


@dataclass(frozen=True)
class SpecPrefetchProfilePair:
    source: str
    target: str
    window: TransferWindow


@dataclass(frozen=True)
class SpecPrefetchProfile:
    lineage: dict[str, Any]
    windows: tuple[SpecPrefetchProfilePair, ...]
    sha256: str
    predictor_rank: int | None = None


def load_spec_prefetch_trace(path: str | Path) -> SpecPrefetchTrace:
    """Load a bounded weights-only CPU trace, preserving a digest of its bytes."""
    raw, digest = _read_bounded(path, _MAX_TRACE_BYTES)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if (not 1 <= len(entries) <= _MAX_ROWS * 3 + 32
                    or sum(item.file_size for item in entries) > _MAX_TRACE_BYTES):
                raise ValueError("Speculative prefetch trace exceeds its archive bound.")
    except zipfile.BadZipFile as exc:
        raise ValueError("Speculative prefetch trace must be a torch ZIP archive.") from exc
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or set(payload) != {"format", "version", "lineage", "rows"}
            or payload["format"] != "mirai.spec_prefetch.trace" or payload["version"] != 1):
        raise ValueError("Invalid speculative prefetch trace schema.")
    layers = _topology(payload["lineage"])
    raw_rows = payload["rows"]
    pair_count = len(layers) - 1
    if (not isinstance(raw_rows, list) or not 2 * pair_count <= len(raw_rows) <= _MAX_ROWS
            or len(raw_rows) % pair_count):
        raise ValueError("Speculative prefetch trace needs complete bounded pair observations.")
    rows = []
    groups: set[tuple[str, int, str]] = set()
    trajectory_prompts: dict[str, str] = {}
    tensor_bytes = 0
    fields = {"trajectory_id", "prompt_sha256", "step", "branch", "source", "target",
              "inputs", "target_probabilities", "target_experts"}
    for start in range(0, len(raw_rows), pair_count):
        identity = None
        for index in range(pair_count):
            row = raw_rows[start + index]
            source, target = layers[index], layers[index + 1]
            if (not isinstance(row, dict) or set(row) != fields
                    or not _sha(row["trajectory_id"]) or not _sha(row["prompt_sha256"])
                    or type(row["step"]) is not int or not 0 <= row["step"] < payload["lineage"]["scope"]["steps"]
                    or row["branch"] not in ("cond", "uncond")
                    or row["source"] != source["layer"] or row["target"] != target["layer"]):
                raise ValueError("Invalid speculative prefetch trace pair identity or order.")
            current = (row["trajectory_id"], row["prompt_sha256"], row["step"], row["branch"])
            if identity is not None and current != identity:
                raise ValueError("Adjacent trace pairs must share trajectory, prompt, step and branch.")
            identity = current
            previous = trajectory_prompts.setdefault(row["trajectory_id"], row["prompt_sha256"])
            if previous != row["prompt_sha256"]:
                raise ValueError("A trajectory cannot belong to multiple prompt identities.")
            inputs = _tensor(row["inputs"], (torch.float16, torch.bfloat16, torch.float32),
                             (None, source["input_dim"]))
            count = inputs.shape[0]
            if not 1 <= count <= 1_000_000:
                raise ValueError("Speculative prefetch token count is outside its bound.")
            probabilities = _tensor(row["target_probabilities"], (torch.float32,), (count, target["num_experts"]))
            experts = _tensor(row["target_experts"], (torch.int64,), (count, target["top_k"]))
            tensor_bytes += sum(t.numel() * t.element_size() for t in (inputs, probabilities, experts))
            if tensor_bytes > _MAX_TENSOR_BYTES:
                raise ValueError("Speculative prefetch trace exceeds its tensor bound.")
            if (not bool(torch.isfinite(inputs).all()) or not bool(torch.isfinite(probabilities).all())
                    or bool((probabilities < 0).any())
                    or not bool(torch.allclose(probabilities.sum(-1), torch.ones(count), atol=1e-4, rtol=0))
                    or bool((experts < 0).any()) or bool((experts >= target["num_experts"]).any())):
                raise ValueError("Invalid speculative prefetch features, probabilities or expert selections.")
            if target["top_k"] > 1:
                ordered = experts.sort(dim=-1).values
                if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
                    raise ValueError("Native router selections must be unique per token.")
            rows.append(SpecPrefetchTraceRow(**row))
        assert identity is not None
        group = (identity[0], identity[2], identity[3])
        if group in groups:
            raise ValueError("Duplicate speculative prefetch observation.")
        groups.add(group)
    if {row.split for row in rows} != {"train", "held_out"}:
        raise ValueError("Speculative prefetch requires observed training and held-out prompts.")
    return SpecPrefetchTrace(payload["lineage"], tuple(rows), digest)


def load_spec_prefetch_profile(path: str | Path, *, expected_lineage: dict[str, Any]) -> SpecPrefetchProfile:
    """Load measured transfer windows for exactly the trace's lineage and pairs."""
    raw, digest = _read_bounded(path, _MAX_PROFILE_BYTES)
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid speculative prefetch profile JSON.") from exc
    if (not isinstance(payload, dict)
            or set(payload) not in ({"format", "version", "lineage", "windows"},
                                    {"format", "version", "lineage", "windows", "predictor_rank"})
            or payload["format"] != "mirai.spec_prefetch.profile" or payload["version"] != 1):
        raise ValueError("Invalid speculative prefetch profile schema.")
    predictor_rank = payload.get("predictor_rank")
    if "predictor_rank" in payload and (type(predictor_rank) is not int or not 1 <= predictor_rank <= 1024):
        raise ValueError("Invalid speculative prefetch profile predictor rank.")
    layers = _topology(payload["lineage"])
    if _canonical(payload["lineage"]) != _canonical(expected_lineage):
        raise ValueError("Speculative prefetch trace and profile lineage mismatch.")
    windows = payload["windows"]
    if not isinstance(windows, list) or len(windows) != len(layers) - 1:
        raise ValueError("Speculative prefetch profile must cover each adjacent pair.")
    pairs = []
    for index, row in enumerate(windows):
        if (not isinstance(row, dict) or set(row) != {"source", "target", "window"}
                or row["source"] != layers[index]["layer"] or row["target"] != layers[index + 1]["layer"]
                or not isinstance(row["window"], dict) or set(row["window"]) != {
                    "max_experts", "max_bytes", "window_us", "bytes_per_second", "transfer_overhead_us"}):
            raise ValueError("Invalid speculative prefetch profile pair or window.")
        window = TransferWindow(**row["window"])
        if window.max_experts > layers[index + 1]["num_experts"]:
            raise ValueError("Speculative prefetch window exceeds the target expert count.")
        pairs.append(SpecPrefetchProfilePair(row["source"], row["target"], window))
    return SpecPrefetchProfile(payload["lineage"], tuple(pairs), digest, predictor_rank)


def _fit_pair(rows: list[SpecPrefetchTraceRow], *, rank: int, steps: int, learning_rate: float,
              batch_size: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    input_dim = rows[0].inputs.shape[1]
    experts = rows[0].target_probabilities.shape[1]
    down = torch.nn.Parameter(torch.randn((rank, input_dim), generator=generator) / math.sqrt(input_dim))
    up = torch.nn.Parameter(torch.zeros((experts, rank)))
    optimizer = torch.optim.Adam((down, up), lr=learning_rate)
    for _ in range(steps):
        row = rows[int(torch.randint(len(rows), (), generator=generator))]
        indices = torch.randint(row.inputs.shape[0], (batch_size,), generator=generator)
        features = row.inputs.index_select(0, indices).float()
        target = row.target_probabilities.index_select(0, indices)
        logits = F.linear(F.linear(features, down), up)
        loss = -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Speculative prefetch fitting produced a non-finite loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    down, up = down.detach(), up.detach()
    if not bool(torch.isfinite(down).all()) or not bool(torch.isfinite(up).all()):
        raise ValueError("Speculative prefetch fitting produced non-finite coefficients.")
    return down, up


def _metrics(rows: list[SpecPrefetchTraceRow], down: torch.Tensor, up: torch.Tensor,
             max_experts: int) -> dict[str, Any]:
    tokens = selections = token_hits = unique_total = unique_hits = 0
    probability_error = cross_entropy = probability_mass = 0.0
    with torch.no_grad():
        for row in rows:
            predicted_sum = torch.zeros(up.shape[0])
            target_sum = torch.zeros(up.shape[0])
            actual_counts = torch.zeros(up.shape[0], dtype=torch.int64)
            for start in range(0, row.inputs.shape[0], _METRIC_CHUNK):
                stop = start + _METRIC_CHUNK
                features = row.inputs[start:stop].float()
                target = row.target_probabilities[start:stop]
                actual = row.target_experts[start:stop]
                log_probs = F.log_softmax(F.linear(F.linear(features, down), up), dim=-1)
                if not bool(torch.isfinite(log_probs).all()):
                    raise ValueError("Speculative prefetch held-out prediction is non-finite.")
                predicted = log_probs.exp()
                tokens += features.shape[0]
                selections += actual.numel()
                probability_error += float((predicted - target).abs().sum())
                cross_entropy -= float((target * log_probs).sum())
                choices = predicted.topk(actual.shape[1], dim=-1).indices
                chosen = torch.zeros_like(predicted, dtype=torch.bool).scatter_(1, choices, True)
                token_hits += int(chosen.gather(1, actual).sum())
                predicted_sum += predicted.sum(0)
                target_sum += target.sum(0)
                actual_counts += torch.bincount(actual.reshape(-1), minlength=up.shape[0])
            window = torch.argsort(predicted_sum, descending=True, stable=True)[:max_experts]
            unique_total += int((actual_counts > 0).sum())
            unique_hits += int((actual_counts[window] > 0).sum())
            probability_mass += float(target_sum[window].sum())
    return {"rows": len(rows), "tokens": tokens, "token_top_k_recall": token_hits / selections,
            "expert_recall_at_max_experts": unique_hits / unique_total,
            "target_probability_mass_at_max_experts": probability_mass / tokens,
            "mean_probability_absolute_error": probability_error / (tokens * up.shape[0]),
            "mean_target_cross_entropy": cross_entropy / tokens}


def fit_spec_prefetch(trace_path: str | Path, profile_path: str | Path, output_path: str | Path, *,
                      rank: int = 16, steps: int = 100, learning_rate: float = 0.01,
                      batch_size: int = 256, seed: int = 0) -> dict[str, Any]:
    """Fit each adjacent pair on CPU and exclusively export a runtime artifact."""
    if (type(rank) is not int or not 1 <= rank <= 1024 or type(steps) is not int or not 1 <= steps <= 10000
            or type(batch_size) is not int or not 1 <= batch_size <= 1024
            or type(seed) is not int or not 0 <= seed < 2**63
            or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate)
            or not 0 < learning_rate <= 1):
        raise ValueError("Invalid speculative prefetch fit settings.")
    output = Path(output_path)
    if output.resolve() in {Path(trace_path).resolve(), Path(profile_path).resolve()}:
        raise ValueError("Speculative prefetch output cannot replace an input.")
    if output.exists():
        raise FileExistsError(f"Speculative prefetch output already exists: {output}.")
    trace = load_spec_prefetch_trace(trace_path)
    profile = load_spec_prefetch_profile(profile_path, expected_lineage=trace.lineage)
    if profile.predictor_rank is not None and profile.predictor_rank != rank:
        raise ValueError("Speculative profile predictor rank does not match the requested fit rank.")
    layers = _topology(trace.lineage)
    if (any(rank > min(layer["input_dim"], target["num_experts"])
            for layer, target in zip(layers, layers[1:]))
            or sum(rank * (layer["input_dim"] + target["num_experts"])
                   for layer, target in zip(layers, layers[1:])) > _MAX_COEFFICIENTS):
        raise ValueError("Speculative prefetch rank or total coefficient bound exceeded.")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    adapters = []
    reports = []
    pair_count = len(profile.windows)
    for index, pair in enumerate(profile.windows):
        pair_rows = list(trace.rows[index::pair_count])
        train = [row for row in pair_rows if row.split == "train"]
        held_out = [row for row in pair_rows if row.split == "held_out"]
        with torch.enable_grad():
            down, up = _fit_pair(train, rank=rank, steps=steps, learning_rate=float(learning_rate),
                                 batch_size=batch_size, generator=generator)
        reports.append({"source": pair.source, "target": pair.target,
                        "held_out": _metrics(held_out, down, up, pair.window.max_experts)})
        adapters.append({"source": pair.source, "target": pair.target, "down": down, "up": up,
                         "window": asdict(pair.window)})
    training = {"trace_sha256": trace.sha256, "profile_sha256": profile.sha256,
                "train_rows": sum(row.split == "train" for row in trace.rows),
                "held_out_rows": sum(row.split == "held_out" for row in trace.rows)}
    payload = {"format": "mirai.spec_prefetch", "version": 1, "lineage": trace.lineage,
               "training": training, "adapters": adapters}
    export_spec_prefetch_artifact(output, payload, expected_lineage=trace.lineage)
    return {"status": "ok", "output": str(output), **training, "rank": rank, "steps": steps,
            "learning_rate": float(learning_rate), "batch_size": batch_size, "seed": seed,
            "pairs": reports}
