"""Capture real provider expert outputs for an offline ESEA schedule."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from mirai.core.models.providers import get_model_family_provider
from mirai.core.moe.routing.esea_schedule import ESEACalibrator, ESEASchedule, fingerprint_model


@dataclass(frozen=True)
class ESEARequest:
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg_scale: float
    frames: int
    height: int
    width: int
    scheduler: str = "euler"

    def validate(self) -> "ESEARequest":
        if (not self.prompt or type(self.seed) is not int or self.seed < 0
                or any(type(v) is not int or v < 1 for v in (self.steps, self.frames, self.height, self.width))
                or not math.isfinite(self.cfg_scale) or self.cfg_scale <= 0
                or self.scheduler not in {"euler", "unipc"}):
            raise ValueError("Invalid ESEA calibration request.")
        return self


def calibrate_esea_schedule(
    session: Any, *, requests: Sequence[ESEARequest], output_path: str | Path,
    budget: int, tokens_per_call: int = 16, max_capture_bytes: int = 268435456,
    alpha: float = 1.0, threshold: float = 0.9, overwrite: bool = False,
) -> ESEASchedule:
    """Capture the supplied calibration split, solve its budget, and save it.

    ``budget`` is the exact sum of top-k values over all step/layer slots.
    Captures contain calibration data only; quality evaluation must use a
    separately held-out split.
    """
    if not requests:
        raise ValueError("ESEA calibration requires a non-empty prompt split.")
    for request in requests:
        request.validate()
    cfg = session.cfg
    inference = cfg.inference
    output = Path(output_path).resolve()
    for source in (getattr(cfg.model, "path", ""),
                   getattr(cfg.memory, "frozen_weight_packed_state_path", "")):
        if not source:
            continue
        source_path = Path(source).resolve()
        if output == source_path or (source_path.is_dir() and source_path in output.parents):
            raise ValueError("ESEA schedule output cannot replace a model source artifact.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"ESEA schedule already exists: {output}.")
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "sparse_attention_mode", "dense") != "dense"
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(inference, "diffusion_cache_threshold", 0.0)
            or getattr(inference, "moe_token_chunk_size", 0)
            or getattr(inference, "cfg_mode", "sequential") != "sequential"
            or tuple(getattr(inference, "cfg_interval", (0.0, 1.0))) != (0.0, 1.0)
            or getattr(inference, "uncond_reuse_stride", 1) != 1):
        raise ValueError("ESEA calibration requires eager resident native inference, dense attention, sequential CFG and caches off.")
    provider = get_model_family_provider(str(cfg.model.type))
    if provider is None or not provider.esea_schedule:
        raise ValueError("This provider does not implement ESEA calibration.")
    pipeline = session.pipeline
    model = pipeline.get_training_model()
    if model is None:
        raise ValueError("ESEA requires a loaded denoiser.")
    targets = tuple(provider.build_esea_calibration_targets(pipeline).values())
    collector = ESEACalibrator(targets, tokens_per_call=tokens_per_call, max_capture_bytes=max_capture_bytes)
    source_hash = fingerprint_model(model)
    split = json.dumps([asdict(request) for request in requests], sort_keys=True, separators=(",", ":"), allow_nan=False)
    split_hash = hashlib.sha256(split.encode("utf-8")).hexdigest()
    modes = [(module, module.training) for module in model.modules()]
    from mirai.core.training.preview.preview import run_native_denoise_loop

    try:
        model.eval()
        with collector:
            for request in requests:
                run_native_denoise_loop(
                    pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                    cfg_scale=request.cfg_scale, seed=request.seed, step=0,
                    denoise_steps=request.steps, scheduler=request.scheduler,
                    frame_count=request.frames, height=request.height, width=request.width,
                    solver_name=request.scheduler, cfg_mode="sequential", esea_calibration=collector,
                )
    finally:
        for module, training in modes:
            module.training = training
    if fingerprint_model(model) != source_hash:
        raise RuntimeError("ESEA source model changed while calibrating.")
    result = collector.finish(model_sha256=source_hash, split_sha256=split_hash,
                              model_type=provider.model_type, budget=budget, alpha=alpha,
                              threshold=threshold)
    result.save(output_path, overwrite=overwrite)
    return result
