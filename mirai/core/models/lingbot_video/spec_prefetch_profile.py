"""Measure conservative adjacent-layer speculative transfer windows in native inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import torch

from mirai.core.models.lingbot_video.spec_prefetch import spec_prefetch_lineage
from mirai.core.models.lingbot_video.spec_prefetch_calibration import SpecPrefetchTraceCapture, _TraceBuffer
from mirai.core.moe.runtime.dynamic_expert_folding import module_version_signature
from mirai.core.moe.runtime.spec_prefetch import TransferWindow, predict_priorities
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.core.training.calibration.spec_prefetch import (
    identity_sha256, load_spec_prefetch_profile, load_spec_prefetch_trace,
)
from mirai.core.training.calibration.west import WestCalibrationRequest
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

_MAX_ROWS = 8192
_MAX_PROBE_BYTES = 256 * 1024 * 1024
_MAX_PROBE_EXPERTS = 64
_MAX_REPORT_BYTES = 16 * 1024 * 1024


def _window_from_measurements(
    projection_bytes: tuple[int, ...], trials: tuple[dict[str, Any], ...],
    samples: tuple[dict[str, Any], ...], *, capacity: int, prefetch_limit: int,
    measured_experts: int = 1,
) -> tuple[dict[str, Any] | None, str]:
    """Fit only the complete expert batch measured during generation."""
    if (not projection_bytes or any(type(n) is not int or n <= 0 for n in projection_bytes)
            or not samples or not trials or type(capacity) is not int or type(prefetch_limit) is not int
            or type(measured_experts) is not int or not 1 <= measured_experts <= _MAX_PROBE_EXPERTS):
        raise ValueError("Invalid speculative transfer measurements.")
    group_bytes = measured_experts * sum(projection_bytes)
    transfers = measured_experts * len(projection_bytes)
    if group_bytes > capacity or transfers > prefetch_limit:
        return None, "measured expert batch exceeds the cache capacity or prefetch limit"
    for row in samples:
        if not isinstance(row, dict):
            raise ValueError("Invalid speculative generation timing.")
        # Legacy single-expert measurements did not record batch metadata.
        expected = {"probe_experts": measured_experts, "probe_pairs": transfers, "probe_bytes": group_bytes}
        has_metadata = any(key in row for key in expected)
        if (has_metadata or measured_experts != 1) and any(
                type(row.get(key)) is not int or row[key] != value for key, value in expected.items()):
            raise ValueError("Speculative generation timing does not match the measured expert batch.")
        for key in ("deadline_us", "probe_us"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid speculative generation timing.")
            if value <= 0:
                return None, "a generation timing is below the event timer resolution"
        if row["probe_us"] > row["deadline_us"]:
            return None, "an in-generation expert batch missed the earlier router deadline"
    pair_counts: dict[tuple[int, int], int] = {}
    projection_names: dict[int, str] = {}
    if any(not isinstance(row, dict) for row in trials):
        raise ValueError("Invalid speculative transfer trial.")
    identified = any("expert" in row or "projection_index" in row for row in trials)
    if measured_experts > 1 and not identified:
        raise ValueError("Speculative transfer trials must identify each measured expert projection pair.")
    for row in trials:
        if (type(row.get("bytes")) is not int or row["bytes"] not in projection_bytes
                or any(type(row.get(key)) not in (int, float) or not math.isfinite(row[key])
                       for key in ("copy_us", "submit_us"))):
            raise ValueError("Invalid speculative transfer trial.")
        if identified:
            expert, projection, name = row.get("expert"), row.get("projection_index"), row.get("projection")
            if (type(expert) is not int or not 0 <= expert < measured_experts
                    or type(projection) is not int or not 0 <= projection < len(projection_bytes)
                    or not isinstance(name, str) or not name
                    or projection_names.get(projection, name) != name
                    or row["bytes"] != projection_bytes[projection]):
                raise ValueError("Invalid speculative expert projection trial identity.")
            projection_names[projection] = name
            key = (expert, projection)
            pair_counts[key] = pair_counts.get(key, 0) + 1
        if row["copy_us"] <= 0 or row["submit_us"] <= 0:
            return None, "a transfer timing is below the timer resolution"
    if identified:
        expected_pairs = {(expert, projection) for expert in range(measured_experts)
                          for projection in range(len(projection_bytes))}
        if (set(pair_counts) != expected_pairs or len(set(pair_counts.values())) != 1
                or len(set(projection_names.values())) != len(projection_bytes)
                or min(pair_counts.values(), default=0) < 3):
            raise ValueError("Speculative transfer trials do not cover every projection pair equally.")
    elif {row["bytes"] for row in trials} != set(projection_bytes):
        raise ValueError("Speculative transfer trials do not cover every projection size.")
    # The per-pair estimate dominates every isolated sample, with extra room for
    # host submission and for contention measured during real generation.
    rate = 0.9 * min(row["bytes"] * 1_000_000.0 / row["copy_us"] for row in trials)
    overhead = max(row["submit_us"] for row in trials)
    base = transfers * overhead + group_bytes * 1_000_000.0 / rate
    worst_probe = max(row["probe_us"] for row in samples)
    overhead += max(0.0, worst_probe - base) / transfers
    cost = transfers * overhead + group_bytes * 1_000_000.0 / rate
    window_us = cost * 1.1
    if not math.isfinite(window_us) or window_us > min(row["deadline_us"] for row in samples):
        return None, "conservative measured transfer cost exceeds the earliest router deadline"
    window = TransferWindow(max_experts=measured_experts, max_bytes=group_bytes, window_us=window_us,
                            bytes_per_second=rate, transfer_overhead_us=overhead)
    if not window.fits(size=group_bytes, transfers=transfers):
        raise ValueError("Speculative transfer estimate is internally inconsistent.")
    return asdict(window), ""


def _write_exclusive(path: Path, payload: dict[str, Any], limit: int) -> None:
    data = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > limit:
        raise ValueError("Speculative profile output exceeds its byte bound.")
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class _ProjectionProbe:
    expert: int
    projection_index: int
    name: str
    pair: tuple[torch.Tensor, torch.Tensor]
    size: int


def _projection_sources(residency: Any, layers: tuple[Any, ...], max_probe_bytes: int,
                        max_probe_experts: int, capacity: int) -> tuple[tuple[_ProjectionProbe, ...], ...]:
    if (len(layers) < 2 or len({layer.name for layer in layers}) != len(layers)
            or type(max_probe_experts) is not int or not 1 <= max_probe_experts <= _MAX_PROBE_EXPERTS
            or type(max_probe_bytes) is not int or not 1 <= max_probe_bytes <= _MAX_PROBE_BYTES
            or type(capacity) is not int or capacity < 1
            or type(residency.prefetch_limit) is not int or residency.prefetch_limit < 1):
        raise ValueError("Invalid speculative profile topology or probe bounds.")
    groups = []
    for layer in layers[1:]:
        owner = layer.owner
        names = tuple(owner.expert_mlp_spec.tensor_names)
        if (not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names) or max_probe_experts > int(owner.num_experts)
                or len(names) * max_probe_experts > residency.prefetch_limit):
            raise ValueError("Speculative profiling needs a complete expert batch within the prefetch limit.")
        group = []
        sources = []
        for name in names:
            source = residency._physical_sources[(layer.name, name)]
            if source.representation != "int8_row_scale.v1":
                raise ValueError("Speculative profiling requires OLED pinned row-wise INT8 projections.")
            full = source.physical_tensors(name)
            if (len(full) != 2 or any(not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                                     or not value.is_pinned() or not value.is_contiguous()
                                     or value.ndim < 1 or value.shape[0] != int(owner.num_experts)
                                     for value in full)):
                raise ValueError("Speculative profiling needs uniform pinned expert projection tensors.")
            sources.append((source, full))
        seen_pairs = set()
        sizes = []
        for expert in range(max_probe_experts):
            expert_sizes = []
            for projection_index, (name, (source, full)) in enumerate(zip(names, sources)):
                pair = source.physical_pair(name, expert)
                if (len(pair) != 2 or any(
                        not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                        or not value.is_contiguous() or not value.is_pinned() or value.numel() < 1
                        or value.dtype != parent.dtype or value.shape != parent.shape[1:]
                        or value.data_ptr() != parent[expert].data_ptr()
                        for value, parent in zip(pair, full))):
                    raise ValueError("Speculative profiling encountered an invalid expert projection pair.")
                identity = tuple(value.data_ptr() for value in pair)
                if identity in seen_pairs:
                    raise ValueError("Speculative profiling requires distinct physical expert projection pairs.")
                seen_pairs.add(identity)
                size = sum(value.numel() * value.element_size() for value in pair)
                expert_sizes.append(size)
                group.append(_ProjectionProbe(expert, projection_index, name, pair, size))
            if sizes and expert_sizes != sizes:
                raise ValueError("Speculative profiling requires uniform expert projection sizes.")
            sizes = expert_sizes
        if sum(item.size for item in group) > capacity:
            raise ValueError("Speculative profile expert batch exceeds cache capacity.")
        groups.append(tuple(group))
    if sum(item.size for group in groups for item in group) > max_probe_bytes:
        raise ValueError("Speculative profiling exceeds its in-flight device byte bound.")
    return tuple(groups)


def _transfer_trials(residency: Any, groups: tuple[Any, ...], count: int) -> tuple[tuple[dict[str, Any], ...], ...]:
    trials = []
    stream, device = residency._prefetch_stream, residency.device
    if stream is None:
        raise ValueError("Speculative profiling requires the OLED prefetch stream.")
    for group in groups:
        rows = []
        for item in group:
            for trial in range(count + 1):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(stream):
                    start.record(stream)
                    before = time.perf_counter_ns()
                    copied = tuple(value.detach().to(device=device, non_blocking=True) for value in item.pair)
                    end.record(stream)
                    submit_us = (time.perf_counter_ns() - before) / 1000.0
                end.synchronize()
                elapsed = float(start.elapsed_time(end)) * 1000.0
                if trial:
                    rows.append({"expert": item.expert, "projection_index": item.projection_index,
                                 "projection": item.name, "bytes": item.size, "copy_us": elapsed,
                                 "submit_us": submit_us})
                del copied
        trials.append(tuple(rows))
    return tuple(trials)


class SpecPrefetchProfileCapture:
    """Insert read-only prediction and transfer probes between adjacent routers."""

    def __init__(self, transformer: torch.nn.Module, residency: Any, *, trajectory_id: str,
                 prompt_sha256: str, steps: int, branches: tuple[str, ...], rank: int,
                 groups: tuple[Any, ...], measurements: list[dict[str, Any]]) -> None:
        self.transformer, self.residency, self.layers = transformer, residency, tuple(residency.layers)
        # Reuse the trace capture's native-router compatibility checks without attaching its hooks.
        validator = SpecPrefetchTraceCapture(
            transformer, residency, trajectory_id=trajectory_id, prompt_sha256=prompt_sha256,
            steps=steps, branches=branches, samples=1, buffer=_TraceBuffer(max_rows=1, max_bytes=1),
        )
        self.routers = tuple(validator._routers)
        self.trajectory_id, self.prompt_sha256 = trajectory_id, prompt_sha256
        self.steps, self.branches, self.groups = steps, branches, groups
        self.measurements, self._handles = measurements, []
        self._signature = module_version_signature(transformer)
        self._generation = residency.prediction_generation()
        self._branch, self._step, self._next, self._visits = "", -1, 0, 0
        self._pending, self._events = None, []
        self._weights = []
        for source, target in zip(self.routers, self.routers[1:]):
            if rank > min(int(source.weight.shape[1]), int(target.num_experts)):
                raise ValueError("Speculative profile rank exceeds a layer's supported predictor rank.")
            self._weights.append((
                torch.zeros((rank, int(source.weight.shape[1])), device=residency.device, dtype=torch.float32),
                torch.zeros((int(target.num_experts), rank), device=residency.device, dtype=torch.float32),
            ))

    def attach(self) -> None:
        if self._handles:
            raise RuntimeError("Speculative profile hooks are already attached.")
        try:
            for index, router in enumerate(self.routers):
                def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], *, index: int = index):
                    self._observe(index, args, kwargs)
                self._handles.append(router.register_forward_pre_hook(hook, with_kwargs=True))
        except BaseException:
            self.close()
            raise

    def _check(self) -> None:
        if (module_version_signature(self.transformer) != self._signature
                or self.residency.prediction_generation() != self._generation):
            raise RuntimeError("Speculative profile model or cache generation changed.")

    def begin_branch(self, step: int, branch: str) -> None:
        expected_step, branch_index = divmod(self._visits, len(self.branches))
        if (self._branch or type(step) is not int or expected_step >= self.steps
                or step != expected_step or branch != self.branches[branch_index]):
            raise ValueError("Speculative profile branch or step order changed.")
        self._check()
        self.residency.begin_branch(step, branch)
        self._step, self._branch, self._next = step, branch, 0

    def _observe(self, index: int, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if (not self._branch or index != self._next or torch.is_grad_enabled()
                or len(args) != 1 or not isinstance(args[0], torch.Tensor)
                or args[0].ndim != 2 or args[0].device != self.residency.device
                or args[0].dtype != torch.bfloat16 or not 1 <= args[0].shape[0] <= 1_000_000
                or set(kwargs) - {"valid_token_mask", "route_scope_mask", "logit_delta"}
                or kwargs.get("route_scope_mask") is not None or kwargs.get("logit_delta") is not None
                or torch.cuda.current_stream(self.residency.device) != self.residency._compute_stream):
            raise RuntimeError("Speculative profiling requires ordered dense native router inputs.")
        mask = kwargs.get("valid_token_mask")
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.ndim != 1
                                 or mask.numel() != args[0].shape[0] or mask.device != args[0].device
                                 or not mask.is_contiguous()):
            raise ValueError("Speculative profiling received an invalid token mask.")
        stream = self.residency._compute_stream
        if index:
            if self._pending is None or self._pending["index"] != index - 1:
                raise RuntimeError("Speculative profile lost its adjacent-layer timing.")
            deadline = torch.cuda.Event(enable_timing=True)
            deadline.record(stream)
            self._pending["deadline"] = deadline
            self._events.append(self._pending)
            self._pending = None
        self._next += 1
        if index == len(self._weights):
            return
        before = torch.cuda.Event(enable_timing=True)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        before.record(stream)
        host_start = time.perf_counter_ns()
        predict_priorities(args[0], *self._weights[index], mask)
        predict_host_us = (time.perf_counter_ns() - host_start) / 1000.0
        start.record(stream)
        transfer_stream = self.residency._prefetch_stream
        with torch.cuda.stream(transfer_stream):
            transfer_stream.wait_event(start)
            queue_start = time.perf_counter_ns()
            copied = tuple(value.detach().to(device=self.residency.device, non_blocking=True)
                           for item in self.groups[index] for value in item.pair)
            end.record(transfer_stream)
            queue_us = (time.perf_counter_ns() - queue_start) / 1000.0
        self._pending = {"index": index, "before": before, "start": start, "end": end,
                         "copied": copied, "tokens": int(args[0].shape[0]),
                         "probe_experts": len({item.expert for item in self.groups[index]}),
                         "probe_pairs": len(self.groups[index]),
                         "probe_bytes": sum(item.size for item in self.groups[index]),
                         "predict_host_us": predict_host_us, "queue_us": queue_us}

    def end_branch(self) -> None:
        if not self._branch or self._next != len(self.routers) or self._pending is not None:
            raise RuntimeError("Speculative profile did not visit every router in order.")
        self._check()
        self.residency.end_branch()
        for event in self._events:
            event["deadline"].synchronize()
            event["end"].synchronize()
            start = event["start"]
            self.measurements.append({
                "trajectory_id": self.trajectory_id, "prompt_sha256": self.prompt_sha256,
                "step": self._step, "branch": self._branch,
                "source": self.layers[event["index"]].name, "target": self.layers[event["index"] + 1].name,
                "tokens": event["tokens"], "predict_host_us": event["predict_host_us"],
                "probe_experts": event["probe_experts"], "probe_pairs": event["probe_pairs"],
                "probe_bytes": event["probe_bytes"],
                "probe_queue_us": event["queue_us"],
                "predict_elapsed_us": float(event["before"].elapsed_time(start)) * 1000.0,
                "deadline_us": float(start.elapsed_time(event["deadline"])) * 1000.0,
                "probe_us": float(start.elapsed_time(event["end"])) * 1000.0,
            })
        self._events.clear()
        self._visits += 1
        self._branch = ""

    def finish(self) -> None:
        if self._branch or self._visits != self.steps * len(self.branches):
            raise RuntimeError("Speculative profile trajectory is incomplete.")

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        # Ensure asynchronous probe buffers outlive their transfers on errors.
        for event in self._events + ([self._pending] if self._pending is not None else []):
            event["end"].synchronize()
        self._events.clear()
        self._pending = None
        self._weights.clear()
        self._branch = ""


def _check_session(session: Any) -> None:
    cfg, pipeline = session.cfg, session.pipeline
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or session._compute_dtype != torch.bfloat16
            or getattr(cfg.memory, "expert_device_cache_policy", "") != "oled_temporal"
            or getattr(pipeline._moe_optimization_policy, "expert_device_cache_policy", "") != "oled_temporal"
            or getattr(pipeline, "_cache_aware_routing_mode", "off") != "off"
            or getattr(inference, "spec_prefetch_artifact_path", "")
            or getattr(inference, "learned_expert_prefetch", False)
            or getattr(inference, "learned_expert_prefetch_predictor_path", "")
            or getattr(inference, "sparse_attention_mode", "dense") != "dense"
            or getattr(inference, "allot_plan_path", "") or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "cecar_predictor_path", "")
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(session, "_expert_feature_cache", None) is not None
            or getattr(inference, "temporal_expert_feature_cache", False)
            or getattr(inference, "temporal_expert_cpu_max_misses", 0)
            or getattr(inference, "expert_miss_surrogate_path", "")
            or getattr(inference, "expert_folding_mode", "off") != "off"
            or getattr(inference, "diffusion_cache_threshold", 0.0)
            or getattr(inference, "moe_token_chunk_size", 0)
            or getattr(inference, "rhymeflow_keyframe_density", 1.0) != 1.0
            or getattr(inference, "cfg_mode", "sequential") != "sequential"
            or tuple(getattr(inference, "cfg_interval", (0.0, 1.0))) != (0.0, 1.0)
            or getattr(inference, "uncond_reuse_stride", 1) != 1
            or getattr(pipeline, "high_noise_model", None) is not None
            or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()):
        raise ValueError("Speculative profile requires clean OLED native BF16 sequential dense inference.")


def profile_spec_prefetch(
    session: Any, *, requests: Sequence[WestCalibrationRequest], trace_path: str | Path,
    output_path: str | Path, measurements_path: str | Path, rank: int = 16,
    transfer_trials: int = 8, max_rows: int = _MAX_ROWS, max_probe_bytes: int = _MAX_PROBE_BYTES,
    max_probe_experts: int = 1,
) -> dict[str, Any]:
    """Profile the exact trace trajectories; leave raw timings if a window cannot be justified."""
    requests = tuple(requests)
    if (not requests or len(requests) > 1024 or type(rank) is not int or not 1 <= rank <= 1024
            or type(transfer_trials) is not int or not 3 <= transfer_trials <= 32
            or type(max_rows) is not int or not 1 <= max_rows <= _MAX_ROWS
            or type(max_probe_bytes) is not int or not 1 <= max_probe_bytes <= _MAX_PROBE_BYTES
            or type(max_probe_experts) is not int or not 1 <= max_probe_experts <= _MAX_PROBE_EXPERTS):
        raise ValueError("Speculative profile bounds are invalid.")
    for request in requests:
        request.validate()
    trace = load_spec_prefetch_trace(trace_path)
    identities = [(identity_sha256(asdict(r)), identity_sha256({
        "prompt": r.prompt, "negative_prompt": r.negative_prompt})) for r in requests]
    if (len(set(identities)) != len(identities)
            or set(identities) != {(row.trajectory_id, row.prompt_sha256) for row in trace.rows}):
        raise ValueError("Speculative profile requests must exactly match the selected trace trajectories.")
    first = requests[0]
    scope_of = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if any(scope_of(request) != scope_of(first) for request in requests):
        raise ValueError("Speculative profile requests must have one sampling scope.")
    _check_session(session)
    pipeline, cfg = session.pipeline, session.cfg
    device = torch.device(session._compute_device)
    if device.type != "cuda":
        raise ValueError("Speculative native profiling requires CUDA.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    outputs = (Path(output_path).resolve(), Path(measurements_path).resolve())
    if len(set(outputs + (Path(trace_path).resolve(),))) != 3:
        raise ValueError("Speculative profile outputs and trace must be distinct.")
    if any(path.exists() for path in outputs):
        raise FileExistsError("Speculative profile outputs must not already exist.")
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", ""),
                   getattr(session, "checkpoint", ""), getattr(session, "adapter", "")):
        if source:
            source_path = Path(source).resolve()
            if any(path == source_path or (source_path.is_dir() and source_path in path.parents) for path in outputs):
                raise ValueError("Speculative profile cannot overwrite a model source artifact.")
    layers = tuple(TemporalExpertLayer(f"blocks.{index}.ffn.experts", block.ffn.experts)
                   for index, block in enumerate(pipeline.transformer.blocks)
                   if isinstance(block.ffn, LingBotVideoSparseMoeBlock))
    if len(layers) < 2 or any(getattr(layer.owner, "_packed_source", None) is not None for layer in layers):
        raise ValueError("Speculative profiling requires adjacent materialized expert layers.")
    branches = ("cond", "uncond") if first.cfg_scale > 1 else ("cond",)
    expected = len(requests) * first.steps * len(branches) * (len(layers) - 1)
    if expected > max_rows or expected != len(trace.rows):
        raise ValueError("Speculative profile must cover each bounded trace observation.")
    scope = {"task": "text_to_video", "frames": first.frames, "height": first.height,
             "width": first.width, "steps": first.steps, "scheduler": first.scheduler,
             "cfg_scale": float(first.cfg_scale), "dtype": str(session._compute_dtype)}
    lineage = spec_prefetch_lineage(pipeline, layers, device, scope)
    if lineage != trace.lineage:
        raise ValueError("Speculative profile model, device, scope or trace lineage differs.")
    topology = lineage["layers"]
    if (any(rank > min(source["input_dim"], target["num_experts"])
            for source, target in zip(topology, topology[1:]))
            or sum(rank * (source["input_dim"] + target["num_experts"])
                   for source, target in zip(topology, topology[1:])) > 4_000_000):
        raise ValueError("Speculative profile rank or coefficient bound exceeded.")
    weights_bytes = 4 * sum(rank * (source["input_dim"] + target["num_experts"])
                            for source, target in zip(topology, topology[1:]))
    scratch_bytes = max(4 * 1024 * (2 * source["input_dim"] + rank + 3 * target["num_experts"] + 1)
                        + 4 * target["num_experts"] for source, target in zip(topology, topology[1:]))
    from mirai.core.training.preview.preview import run_native_denoise_loop

    observations: list[dict[str, Any]] = []
    trials = None
    group_sizes = None
    group_layout = None
    prefetch_limit = 0
    for request, (trajectory_id, prompt_hash) in zip(requests, identities):
        with pipeline.temporal_expert_execution(cfg.inference, device, scope=scope) as residency:
            if (len(residency.layers) != len(layers)
                    or any(a.name != b.name or a.owner is not b.owner for a, b in zip(residency.layers, layers))):
                raise ValueError("Speculative profile temporal layer topology changed.")
            groups = _projection_sources(residency, layers, max_probe_bytes, max_probe_experts,
                                         int(lineage["cache"]["capacity_bytes"]))
            current_sizes = tuple(tuple(item.size for item in group if item.expert == 0) for group in groups)
            current_layout = tuple(tuple((item.expert, item.projection_index, item.name, item.size)
                                         for item in group) for group in groups)
            if sum(len(group) for group in groups) * transfer_trials > _MAX_ROWS:
                raise ValueError("Speculative profile exceeds its transfer trial count bound.")
            reservation = f"spec_prefetch_profile:{id(residency)}"
            residency._planner.reserve_new(reservation, weights_bytes + scratch_bytes
                                           + sum(item.size for group in groups for item in group))
            try:
                if trials is None:
                    trials = _transfer_trials(residency, groups, transfer_trials)
                    group_sizes, group_layout, prefetch_limit = current_sizes, current_layout, residency.prefetch_limit
                elif (current_sizes != group_sizes or current_layout != group_layout
                      or residency.prefetch_limit != prefetch_limit):
                    raise ValueError("Speculative profile projection layout changed between trajectories.")
                capture = SpecPrefetchProfileCapture(
                    pipeline.transformer, residency, trajectory_id=trajectory_id, prompt_sha256=prompt_hash,
                    steps=first.steps, branches=branches, rank=rank, groups=groups, measurements=observations,
                )
                try:
                    capture.attach()
                    run_native_denoise_loop(
                        pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                        cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
                        scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
                        height=request.height, width=request.width, cfg_mode="sequential", temporal_expert_run=capture,
                    )
                    capture.finish()
                finally:
                    capture.close()
            finally:
                residency._planner.release(reservation)
        if spec_prefetch_lineage(pipeline, layers, device, scope) != lineage:
            raise ValueError("Speculative profile model or execution lineage changed.")
    observed_keys = {(r["trajectory_id"], r["prompt_sha256"], r["step"], r["branch"], r["source"], r["target"])
                     for r in observations}
    trace_keys = {(r.trajectory_id, r.prompt_sha256, r.step, r.branch, r.source, r.target) for r in trace.rows}
    if len(observations) != expected or observed_keys != trace_keys:
        raise ValueError("Speculative profile observations do not cover the trace in adjacent order.")
    assert group_sizes is not None and trials is not None
    windows, diagnostics = [], []
    for index, (source, target) in enumerate(zip(layers, layers[1:])):
        samples = tuple(row for row in observations if row["source"] == source.name and row["target"] == target.name)
        window, reason = _window_from_measurements(group_sizes[index], trials[index], samples,
                                                   capacity=int(lineage["cache"]["capacity_bytes"]),
                                                   prefetch_limit=prefetch_limit,
                                                   measured_experts=max_probe_experts)
        diagnostics.append({"source": source.name, "target": target.name, "reason": reason})
        if window is not None:
            windows.append({"source": source.name, "target": target.name, "window": window})
    report = {"format": "mirai.spec_prefetch.profile_measurements", "version": 2,
              "trace_sha256": trace.sha256, "lineage": lineage, "rank": rank,
              "max_probe_experts": max_probe_experts,
              "deadline": "before-next-router", "transfer_trials": [list(rows) for rows in trials],
              "projection_bytes": [list(sizes) for sizes in group_sizes],
              "observations": observations, "diagnostics": diagnostics}
    _write_exclusive(outputs[1], report, _MAX_REPORT_BYTES)
    if len(windows) != len(layers) - 1:
        return {"status": "insufficient", "measurements": str(outputs[1]), "diagnostics": diagnostics}
    payload = {"format": "mirai.spec_prefetch.profile", "version": 1,
               "lineage": lineage, "windows": windows, "predictor_rank": rank}
    _write_exclusive(outputs[0], payload, 4 * 1024 * 1024)
    load_spec_prefetch_profile(outputs[0], expected_lineage=trace.lineage)
    return {"status": "ok", "profile": str(outputs[0]), "measurements": str(outputs[1]),
            "observations": len(observations), "rank": rank}
