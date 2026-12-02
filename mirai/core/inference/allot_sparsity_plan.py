"""Output-guided discrete attention allocation for a measured latency budget.

Cell probing and whole-trajectory correction are inspired by ALLOT:
https://arxiv.org/abs/2610.29441. The evaluator owns final-video comparison and
device-synchronized timing; no density is treated as a latency surrogate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, ContextManager, Protocol, Sequence


FORMAT = "mirai.inference.allot_sparsity_plan"
VERSION = 1
JOINT_VERSION = 2


def _number(value: object, *, positive: bool = False) -> bool:
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate ALLOT field: {key}.")
        result[key] = value
    return result


@dataclass(frozen=True)
class AllotESEAPolicy:
    """Exact expert schedule and effective runtime routing policy."""

    schedule_sha256: str
    layers: tuple[str, ...]
    widths: tuple[tuple[int, ...], ...]
    threshold: float
    selector: str = "esea.co_routed_similarity.v1"

    def validate(self, steps: int) -> "AllotESEAPolicy":
        if (not isinstance(self.schedule_sha256, str) or len(self.schedule_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.schedule_sha256)
                or not self.layers or any(not isinstance(name, str) or not name for name in self.layers)
                or len(set(self.layers)) != len(self.layers)
                or len(self.widths) != steps or any(len(row) != len(self.layers) for row in self.widths)
                or any(type(width) is not int or width < 1 for row in self.widths for width in row)
                or not _number(self.threshold) or self.threshold > 1
                or self.selector != "esea.co_routed_similarity.v1"):
            raise ValueError("Invalid ALLOT ESEA schedule or effective policy lineage.")
        return self


@dataclass(frozen=True)
class AllotLineage:
    model_sha256: str
    calibration_split_sha256: str
    model_type: str
    sampler: str
    timesteps: tuple[float, ...]
    geometry: tuple[int, int, int]
    visual_grid: tuple[int, int, int]
    layers: tuple[str, ...]
    mapping: str
    backend: str
    dtype: str
    device_profile: str
    cfg_scale: float
    esea_policy: AllotESEAPolicy | None = None

    def validate(self) -> "AllotLineage":
        for value in (self.model_sha256, self.calibration_split_sha256):
            if (not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError("ALLOT requires lowercase SHA-256 lineage fingerprints.")
        if (any(not isinstance(v, str) or not v.strip() for v in
                (self.model_type, self.sampler, self.mapping, self.backend, self.dtype, self.device_profile))
                or self.sampler not in {"euler", "unipc"} or not self.timesteps
                or any(not _number(t) or t > 1 for t in self.timesteps)
                or any(a <= b for a, b in zip(self.timesteps, self.timesteps[1:]))
                or len(self.geometry) != 3 or len(self.visual_grid) != 3
                or any(type(v) is not int or v < 1 for v in (*self.geometry, *self.visual_grid))
                or not self.layers or any(not isinstance(v, str) or not v for v in self.layers)
                or len(set(self.layers)) != len(self.layers) or not _number(self.cfg_scale, positive=True)):
            raise ValueError("Invalid ALLOT sampling, model, layer or measurement lineage.")
        if self.esea_policy is not None:
            if not isinstance(self.esea_policy, AllotESEAPolicy):
                raise ValueError("Invalid ALLOT ESEA policy lineage.")
            self.esea_policy.validate(len(self.timesteps))
        return self


@dataclass(frozen=True)
class AllotPlan:
    lineage: AllotLineage
    densities: tuple[tuple[float, ...], ...]  # [step][layer]
    budget_kind: str
    budget_value_ms: float
    fixed_latency_ms: float
    predicted_latency_ms: float
    measured_latency_ms: float
    measured_output_error: float
    probe_runs: int
    trajectory_runs: int

    @property
    def budget_ms(self) -> float:
        return self.budget_value_ms * (self.lineage.geometry[0] if self.budget_kind == "frame" else 1)

    def validate(self) -> "AllotPlan":
        self.lineage.validate()
        if (self.budget_kind not in {"trajectory", "frame"}
                or not _number(self.budget_value_ms, positive=True)
                or any(not _number(v) for v in (self.fixed_latency_ms, self.predicted_latency_ms,
                                                  self.measured_latency_ms, self.measured_output_error))
                or self.predicted_latency_ms > self.budget_ms or self.measured_latency_ms > self.budget_ms
                or self.fixed_latency_ms > self.predicted_latency_ms
                or type(self.probe_runs) is not int or self.probe_runs < 1
                or type(self.trajectory_runs) is not int or self.trajectory_runs < 1
                or len(self.densities) != len(self.lineage.timesteps)
                or any(len(row) != len(self.lineage.layers) for row in self.densities)
                or any(not _number(d, positive=True) or d > 1 for row in self.densities for d in row)):
            raise ValueError("Invalid ALLOT density matrix, budget or measurements.")
        return self

    def save(self, path: str | Path, *, overwrite: bool = False) -> None:
        data = asdict(self.validate())
        version = JOINT_VERSION if self.lineage.esea_policy is not None else VERSION
        if version == VERSION:
            del data["lineage"]["esea_policy"]
        envelope = {"format": FORMAT, "version": version, "plan": data, "sha256": _digest(data)}
        with Path(path).open("w" if overwrite else "x", encoding="utf-8", newline="\n") as handle:
            json.dump(envelope, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")

    @classmethod
    def load(cls, path: str | Path) -> "AllotPlan":
        def reject_constant(value: str) -> None:
            raise ValueError(f"Non-finite ALLOT JSON value: {value}.")

        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs,
                             parse_constant=reject_constant)
            if (not isinstance(raw, dict) or set(raw) != {"format", "version", "plan", "sha256"}
                    or raw["format"] != FORMAT or type(raw["version"]) is not int
                    or raw["version"] not in {VERSION, JOINT_VERSION}
                    or _digest(raw["plan"]) != raw["sha256"]):
                raise ValueError("ALLOT artifact envelope, version or fingerprint mismatch.")
            if not isinstance(raw["plan"], dict) or set(raw["plan"]) != set(cls.__dataclass_fields__):
                raise ValueError("Malformed ALLOT plan fields.")
            data = dict(raw["plan"])
            expected_lineage = set(AllotLineage.__dataclass_fields__)
            if raw["version"] == VERSION:
                expected_lineage.remove("esea_policy")
            if not isinstance(data["lineage"], dict) or set(data["lineage"]) != expected_lineage:
                raise ValueError("Malformed ALLOT lineage fields.")
            line = dict(data.pop("lineage"))
            if raw["version"] == JOINT_VERSION:
                policy = line["esea_policy"]
                if (not isinstance(policy, dict) or set(policy) != set(AllotESEAPolicy.__dataclass_fields__)
                        or not isinstance(policy["layers"], list) or not isinstance(policy["widths"], list)
                        or any(not isinstance(row, list) for row in policy["widths"])):
                    raise ValueError("Malformed ALLOT ESEA policy lineage.")
                policy = dict(policy)
                policy["layers"] = tuple(policy["layers"])
                policy["widths"] = tuple(tuple(row) for row in policy["widths"])
                line["esea_policy"] = AllotESEAPolicy(**policy)
            for key in ("timesteps", "geometry", "visual_grid", "layers"):
                if not isinstance(line[key], list):
                    raise ValueError("Malformed ALLOT lineage array.")
                line[key] = tuple(line[key])
            if not isinstance(data["densities"], list) or any(not isinstance(row, list) for row in data["densities"]):
                raise ValueError("Malformed ALLOT density matrix.")
            data["densities"] = tuple(tuple(row) for row in data["densities"])
            return cls(lineage=AllotLineage(**line), **data).validate()
        except (KeyError, TypeError, IndexError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed ALLOT artifact.") from exc


class AttentionDensityConsumer(Protocol):
    """Provider-owned mapping from candidates to executable attention policies."""

    def bind(self, lineage: AllotLineage, densities: tuple[tuple[float, ...], ...],
             **sampling: object) -> ContextManager[object]: ...

    def calibration_lineage(self, *, split_sha256: str, sampler: str, timesteps: tuple[float, ...],
                            geometry: tuple[int, int, int], cfg_scale: float) -> AllotLineage: ...

    def candidates(self, lineage: AllotLineage, *, window_sizes: Sequence[int] | None = None,
                   densities: Sequence[float] | None = None) -> tuple[float, ...]: ...

    def source_fingerprint(self, mapping: str) -> str: ...

    def timer(self, steps: int) -> "AttentionTiming": ...


class AttentionTiming(Protocol):
    latency_ms: float
    cell_latency_ms: tuple[tuple[float, ...], ...]

    def __enter__(self) -> "AttentionTiming": ...
    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None: ...


@dataclass(frozen=True)
class TrajectoryMeasurement:
    """Mean final-video error and synchronized per-trajectory milliseconds.

    Cell timings include all CFG branches and correspond to the same runs as
    the full latency. Timings are measured, not inferred from candidate density.
    """

    output_error: float
    latency_ms: float
    cell_latency_ms: tuple[tuple[float, ...], ...]

    def validate(self, steps: int, layers: int) -> "TrajectoryMeasurement":
        if (not _number(self.output_error) or not _number(self.latency_ms, positive=True)
                or len(self.cell_latency_ms) != steps
                or any(len(row) != layers for row in self.cell_latency_ms)
                or any(not _number(v, positive=True) for row in self.cell_latency_ms for v in row)):
            raise ValueError("ALLOT evaluator returned invalid output or measured latency.")
        return self


def solve_budget(options: Sequence[Sequence[tuple[float, float, float]]], budget_ms: float,
                 *, max_states: int = 20000) -> tuple[tuple[float, ...], float, float]:
    """Find the minimum-error discrete allocation under measured additive cost.

    Each tuple is (density, measured cell milliseconds, estimated error).
    Pareto pruning is exact; overflowing its bound fails instead of approximating.
    Equal errors prefer lower latency, then lexicographically smaller densities.
    """
    if not options or not _number(budget_ms, positive=True) or type(max_states) is not int or max_states < 1:
        raise ValueError("ALLOT optimizer needs a positive budget and bounded states.")
    states: list[tuple[float, float, tuple[float, ...]]] = [(0.0, 0.0, ())]
    for cell_index, row in enumerate(options):
        choices = tuple(row)
        if (not choices or len(choices) > 256 or any(len(v) != 3 or
                not _number(v[0], positive=True) or v[0] > 1 or
                not _number(v[1], positive=True) or not _number(v[2]) for v in choices)):
            raise ValueError("Invalid ALLOT optimizer candidate.")
        # Bound both objects and copied path elements before allocating expanded
        # states. Long trajectories otherwise make even a small frontier costly.
        expansion = len(states) * len(choices)
        if expansion > 100000 or expansion * (cell_index + 1) > 2000000:
            raise ValueError("ALLOT optimizer exceeded its bounded expansion.")
        expanded = [(cost + latency, error + loss, picked + (density,))
                    for cost, error, picked in states for density, latency, loss in choices
                    if cost + latency <= budget_ms]
        expanded.sort(key=lambda v: (v[0], v[1], v[2]))
        states, best = [], math.inf
        for item in expanded:
            if item[1] < best:
                states.append(item)
                best = item[1]
        if not states:
            raise ValueError("No ALLOT allocation fits the measured budget.")
        if len(states) > max_states:
            raise ValueError("ALLOT optimizer exceeded its exact state bound.")
    cost, error, picked = min(states, key=lambda v: (v[1], v[0], v[2]))
    return picked, cost, error


def calibrate_allot(
    lineage: AllotLineage, candidates: Sequence[float],
    evaluate: Callable[[tuple[tuple[float, ...], ...]], TrajectoryMeasurement], *,
    budget_kind: str, budget_value_ms: float, max_runs: int,
    correction_rounds: int = 3, max_states: int = 20000,
) -> AllotPlan:
    """Probe one cell at a time, then measure and correct full trajectories.

    ``evaluate`` renders the same bounded calibration split for every matrix,
    compares final decoded videos with the all-1.0 reference, and measures
    wall and per-cell attention latency on the target device. The result is
    empirical for that split and device; held-out evaluation remains necessary.
    """
    lineage.validate()
    choices = tuple(sorted(candidates))
    if (not choices or len(choices) > 256 or len(set(choices)) != len(choices)
            or any(not _number(d, positive=True) or d > 1 for d in choices)
            or choices[-1] != 1.0 or budget_kind not in {"trajectory", "frame"}
            or not _number(budget_value_ms, positive=True) or type(max_runs) is not int
            or type(correction_rounds) is not int or correction_rounds < 0):
        raise ValueError("Invalid ALLOT candidates, run bound or budget.")
    steps, layers = len(lineage.timesteps), len(lineage.layers)
    cells = steps * layers
    required = 1 + cells * (len(choices) - 1) + 1 + correction_rounds
    if max_runs < required or max_runs > 100000:
        raise ValueError(f"ALLOT calibration requires a bounded allowance of at least {required} runs.")
    budget = budget_value_ms * (lineage.geometry[0] if budget_kind == "frame" else 1)
    dense = tuple(tuple(1.0 for _ in range(layers)) for _ in range(steps))
    baseline = evaluate(dense).validate(steps, layers)
    if baseline.output_error != 0:
        raise ValueError("ALLOT all-dense reference must have zero final-video error.")
    fixed = baseline.latency_ms - sum(sum(row) for row in baseline.cell_latency_ms)
    if fixed < 0:
        raise ValueError("ALLOT cell timing exceeds measured trajectory latency.")
    curves: list[list[tuple[float, float, float]]] = []
    for cell in range(cells):
        step, layer = divmod(cell, layers)
        row = []
        for density in choices:
            if density == 1.0:
                measurement = baseline
            else:
                matrix = [list(r) for r in dense]
                matrix[step][layer] = density
                measurement = evaluate(tuple(tuple(r) for r in matrix)).validate(steps, layers)
            row.append((density, measurement.cell_latency_ms[step][layer], measurement.output_error))
        curves.append(row)
    corrections: dict[tuple[int, float], float] = {}
    seen: set[tuple[float, ...]] = set()
    best: tuple[float, float, tuple[float, ...], float, float] | None = None
    trajectory_runs = 0
    for _ in range(correction_rounds + 1):
        adjusted = [[(d, latency, max(0.0, error + corrections.get((i, d), 0.0)))
                     for d, latency, error in row] for i, row in enumerate(curves)]
        if budget <= fixed:
            break
        try:
            picked, cost, estimated_error = solve_budget(adjusted, budget - fixed, max_states=max_states)
        except ValueError as exc:
            if best is not None and str(exc) == "No ALLOT allocation fits the measured budget.":
                break
            raise
        if picked in seen:
            break
        seen.add(picked)
        matrix = tuple(tuple(picked[s * layers:(s + 1) * layers]) for s in range(steps))
        measurement = evaluate(matrix).validate(steps, layers)
        trajectory_runs += 1
        if measurement.latency_ms <= budget:
            result = (measurement.output_error, measurement.latency_ms, picked, fixed + cost, fixed)
            if best is None or result < best:
                best = result
        else:
            # A whole-run overrun invalidates the previous fixed-overhead
            # estimate. Raising it by the observed excess excludes this same
            # predicted allocation and asks the optimizer for a faster one.
            excess = measurement.latency_ms - (fixed + cost)
            if excess > 0:
                fixed = math.nextafter(fixed + excess, math.inf)
        delta = (measurement.output_error - estimated_error) / cells
        for i, density in enumerate(picked):
            corrections[(i, density)] = corrections.get((i, density), 0.0) + delta
    if best is None:
        raise ValueError("No measured ALLOT trajectory met the requested latency budget.")
    error, measured, picked, predicted, measured_fixed = best
    matrix = tuple(tuple(picked[s * layers:(s + 1) * layers]) for s in range(steps))
    return AllotPlan(lineage, matrix, budget_kind, budget_value_ms, measured_fixed, predicted, measured,
                     error, 1 + cells * (len(choices) - 1), trajectory_runs).validate()
