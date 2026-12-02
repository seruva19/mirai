"""Capture bounded baseline CECAR observations from native LingBot sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from mirai.core.models.lingbot_video.cecar import (
    CecarTraceRun, _layers, cecar_execution_signature, cecar_lineage, trace_transfer_accounting,
)
from mirai.core.moe.calibration.cecar import ReuseTraceWriter
from mirai.core.training.calibration.west import WestCalibrationRequest


@dataclass(frozen=True)
class CecarTraceResult:
    trajectories: int
    visits: int
    transfer_accounting: str
    cache_loads_by_split: dict[str, dict[str, int]]
    execution: dict[str, Any]


def capture_cecar_trace(session: Any, *, train: Sequence[WestCalibrationRequest],
                        held_out: Sequence[WestCalibrationRequest], output_path: str | Path,
                        max_trajectories: int = 64, max_visits: int = 1_000_000,
                        max_bytes: int = 256 * 1024 * 1024) -> CecarTraceResult:
    """Record native routes, pre-visit cache state and accounted cache transfers."""
    train, held_out = tuple(train), tuple(held_out)
    requests = train + held_out
    if (type(max_trajectories) is not int or not 1 <= max_trajectories <= 1024
            or not train or not held_out or len(requests) > max_trajectories):
        raise ValueError("CECAR trace requires bounded nonempty train and held-out splits.")
    for request in requests:
        request.validate()
        if request.seed >= 2**63:
            raise ValueError("CECAR trace seeds must fit in a signed 64-bit integer.")
    first = requests[0]
    signature = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if any(signature(request) != signature(first) for request in requests):
        raise ValueError("CECAR trace requests must share sampler, geometry and CFG scale.")
    prompt_hash = lambda r: hashlib.sha256(r.prompt.strip().encode("utf-8")).hexdigest()
    if (any(not request.prompt.strip() for request in requests)
            or {prompt_hash(r) for r in train} & {prompt_hash(r) for r in held_out}):
        raise ValueError("CECAR train and held-out prompts must be nonempty and disjoint.")

    cfg, pipeline = session.cfg, session.pipeline
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or getattr(inference, "sparse_attention_mode", "dense") != "dense"
            or getattr(inference, "allot_plan_path", "") or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "cecar_predictor_path", "")
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(session, "_expert_feature_cache", None) is not None
            or getattr(inference, "temporal_expert_feature_cache", False)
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
        raise ValueError("CECAR trace requires dense native baseline inference and sequential CFG.")
    device = torch.device(session._compute_device)
    if device.type != "cuda":
        raise ValueError("CECAR native trace capture requires CUDA.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    policy = pipeline._moe_optimization_policy
    if (policy.moe_dispatch_preprocess != "host" or policy.moe_dispatch not in {"vectorized", "legacy"}):
        raise ValueError("CECAR trace requires host vectorized or legacy expert dispatch.")
    layers = _layers(pipeline, device)
    execution = cecar_execution_signature(pipeline, layers)
    if any(getattr(ffn, "_mirai_scalar_folding", None) is not None
           or getattr(owner, "_microbatch_weight_cache", None) is not None
           or getattr(owner, "_whitening_calibration_observer", None) is not None
           or getattr(owner, "_prototype_calibration_observer", None) is not None
           for _, ffn, owner in layers):
        raise ValueError("CECAR trace requires unmodified native expert execution.")
    scope = {"task": "text_to_video", "frames": first.frames, "height": first.height,
             "width": first.width, "steps": first.steps, "scheduler": first.scheduler,
             "cfg_scale": float(first.cfg_scale), "dtype": str(session._compute_dtype)}
    lineage = cecar_lineage(pipeline, device=device, scope=scope)
    branches = ("cond", "uncond") if first.cfg_scale > 1 else ("cond",)
    expected = len(requests) * first.steps * len(branches) * len(layers)
    if type(max_visits) is not int or not 1 <= expected <= max_visits <= 1_000_000:
        raise ValueError("CECAR trace visit bound is too small for the requested trajectories.")
    output = Path(output_path).resolve()
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", ""),
                   getattr(session, "checkpoint", ""), getattr(session, "adapter", "")):
        if source:
            source_path = Path(source).resolve()
            if output == source_path or (source_path.is_dir() and source_path in output.parents):
                raise ValueError("CECAR trace cannot overwrite a model source artifact.")
    metadata = [{"split": "train" if index < len(train) else "held_out",
                 "prompt_sha256": prompt_hash(request), "seed": request.seed,
                 "request_sha256": hashlib.sha256(json.dumps(
                     asdict(request), sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()).hexdigest()}
                for index, request in enumerate(requests)]
    accounting = trace_transfer_accounting(layers, device)
    from mirai.core.training.preview.preview import run_native_denoise_loop

    writer = ReuseTraceWriter(output, lineage=lineage, trajectories=metadata,
                              transfer_accounting=accounting, execution=execution,
                              max_bytes=max_bytes, max_visits=max_visits)
    try:
        for index, request in enumerate(requests):
            pipeline._expert_device_cache.clear()
            run = CecarTraceRun(layers, writer=writer, trajectory=index, device=device,
                                cache=pipeline._expert_device_cache, steps=first.steps, branches=branches)
            try:
                run.attach()
                run_native_denoise_loop(
                    pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                    cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
                    scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
                    height=request.height, width=request.width, cfg_mode="sequential", cecar_run=run,
                )
                run.finish()
            finally:
                run.close()
        if (cecar_lineage(pipeline, device=device, scope=scope) != lineage
                or cecar_execution_signature(pipeline, layers) != execution):
            raise ValueError("CECAR model or adapter changed during trace capture.")
        writer.finish(expected_visits=expected)
    finally:
        writer.close()
    return CecarTraceResult(len(requests), writer.visits, accounting, writer.totals, execution)
