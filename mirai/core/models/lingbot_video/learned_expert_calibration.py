"""Capture same-branch denoising pairs for learned expert prefetch."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from mirai.core.models.lingbot_video.learned_expert_predictor import predictor_lineage, save_exclusive, validate_trace
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.core.training.calibration.west import WestCalibrationRequest
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock


def _layout_sha(layout: tuple[Any, ...]) -> str:
    count, previous, following = layout
    digest = hashlib.sha256(str(count).encode())
    for offsets in (previous, following):
        value = offsets.detach().to(device="cpu", dtype=torch.int64).contiguous()
        digest.update(str(value.numel()).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def capture_predictor_trace(session: Any, *, train: Sequence[WestCalibrationRequest],
                            held_out: Sequence[WestCalibrationRequest], output_path: str | Path,
                            max_trajectories: int = 64, max_pairs: int = 8192,
                            max_bytes: int = 128 * 1024 * 1024) -> dict[str, int]:
    """Capture complete, bounded pairs from real sequential native inference."""
    train, held_out = tuple(train), tuple(held_out)
    requests = train + held_out
    if (type(max_trajectories) is not int or not 2 <= max_trajectories <= 1024
            or not train or not held_out or len(requests) > max_trajectories
            or type(max_pairs) is not int or not 2 <= max_pairs <= 8192
            or type(max_bytes) is not int or not 1024 <= max_bytes <= 128 * 1024 * 1024):
        raise ValueError("Cross-step calibration bounds or splits are invalid.")
    for request in requests:
        request.validate()
    first = requests[0]
    scope_of = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if first.steps < 2 or any(scope_of(request) != scope_of(first) for request in requests):
        raise ValueError("Cross-step calibration requires matching sampling scope and at least two steps.")
    prompt_hash = lambda r: hashlib.sha256(r.prompt.strip().encode("utf-8")).hexdigest()
    if (any(not request.prompt.strip() for request in requests)
            or {prompt_hash(r) for r in train} & {prompt_hash(r) for r in held_out}):
        raise ValueError("Cross-step calibration prompts must be nonempty and disjoint across splits.")
    branches = ("cond", "uncond") if first.cfg_scale > 1 else ("cond",)
    expected = len(requests) * (first.steps - 1) * len(branches)
    if expected > max_pairs:
        raise ValueError("Cross-step calibration pair bound is too small.")
    cfg, pipeline = session.cfg, session.pipeline
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or session._compute_dtype != torch.bfloat16
            or not getattr(inference, "learned_expert_prefetch", False)
            or getattr(inference, "learned_expert_prefetch_predictor_path", "")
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
        raise ValueError("Cross-step calibration requires native learned prefetch with sequential dense CFG.")
    device = torch.device(session._compute_device)
    if device.type != "cuda":
        raise ValueError("Cross-step native calibration requires CUDA.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(f"Cross-step trace already exists: {output}.")
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", ""),
                   getattr(session, "checkpoint", ""), getattr(session, "adapter", "")):
        if source:
            source_path = Path(source).resolve()
            if output == source_path or (source_path.is_dir() and source_path in output.parents):
                raise ValueError("Cross-step trace cannot overwrite a model source artifact.")
    layers = tuple(TemporalExpertLayer(f"blocks.{index}.ffn.experts", block.ffn.experts)
                   for index, block in enumerate(pipeline.transformer.blocks)
                   if isinstance(block.ffn, LingBotVideoSparseMoeBlock))
    scope = {"task": "text_to_video", "frames": first.frames, "height": first.height,
             "width": first.width, "steps": first.steps, "scheduler": first.scheduler,
             "cfg_scale": float(first.cfg_scale), "dtype": str(session._compute_dtype)}
    lineage = predictor_lineage(pipeline, layers, device, scope)
    metadata = [{"split": "train" if index < len(train) else "held_out",
                 "prompt_sha256": prompt_hash(request),
                 "request_sha256": hashlib.sha256(json.dumps(
                     asdict(request), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()}
                for index, request in enumerate(requests)]
    features, targets, ids, steps, observed_branches, layouts = [], [], [], [], [], []
    used = 0
    from mirai.core.training.preview.preview import run_native_denoise_loop

    for index, request in enumerate(requests):
        def observe(branch, step, feature, target, layout, *, index=index):
            nonlocal used
            size = (feature.numel() + target.numel()) * 4
            if len(features) >= max_pairs or used + size > max_bytes:
                raise ValueError("Cross-step calibration exceeded its in-memory bound.")
            features.append(feature.detach().to(device="cpu", dtype=torch.float32).clone())
            targets.append(target.detach().to(device="cpu", dtype=torch.float32).clone())
            ids.append(index)
            steps.append(step)
            observed_branches.append(branch)
            layouts.append(_layout_sha(layout))
            used += size

        with pipeline.temporal_expert_execution(inference, device, scope=scope, pair_observer=observe) as run:
            run_native_denoise_loop(
                pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
                scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
                height=request.height, width=request.width, cfg_mode="sequential", temporal_expert_run=run,
            )
    if len(features) != expected or predictor_lineage(pipeline, layers, device, scope) != lineage:
        raise ValueError("Cross-step calibration trajectory, model or cache lineage changed.")
    trace = {"format": "mirai.learned_expert_prefetch.trace", "version": 1,
             "lineage": lineage, "trajectories": metadata, "features": torch.stack(features),
             "targets": torch.stack(targets), "trajectory": ids, "step": steps,
             "branch": observed_branches, "layout_sha256": layouts}
    validate_trace(trace)
    save_exclusive(output_path, trace)
    return {"trajectories": len(requests), "pairs": len(features), "tensor_bytes": used}
