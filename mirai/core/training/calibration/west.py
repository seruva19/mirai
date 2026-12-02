"""Native, bounded calibration of WEST block-attention threshold maps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from mirai.core.models.bsa_selectors import WestCalibrationAccumulator, WestPrior
from mirai.core.models.providers import get_model_family_provider


@dataclass(frozen=True)
class WestCalibrationRequest:
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg_scale: float
    frames: int
    height: int
    width: int
    scheduler: str = "euler"

    def validate(self) -> WestCalibrationRequest:
        if (not isinstance(self.prompt, str) or not self.prompt or not isinstance(self.negative_prompt, str)
                or type(self.seed) is not int or self.seed < 0
                or any(type(v) is not int or v < 1 for v in (self.steps, self.frames, self.height, self.width))
                or type(self.cfg_scale) not in (int, float) or not math.isfinite(self.cfg_scale)
                or self.cfg_scale <= 0 or self.scheduler not in {"euler", "unipc"}):
            raise ValueError("Invalid WEST calibration request.")
        return self


@dataclass(frozen=True)
class WestCalibrationResult:
    prior: WestPrior
    trajectories: int
    observations: int
    retained_map_bytes: int
    estimated_map_working_bytes: int


def calibrate_native_west(
    session: Any, *, requests: Sequence[WestCalibrationRequest], output_path: str | Path,
    block_size: int = 16, max_trajectories: int = 64, max_observations: int = 1_000_000,
    max_map_bytes: int = 256 * 1024 * 1024, overwrite: bool = False,
) -> WestCalibrationResult:
    """Capture dense native trajectories and publish only a complete prior.

    Requests must be a disjoint calibration split with identical sampling and
    geometry. Threshold tensors are retained on CPU; Q/K inputs are consumed
    immediately. The map budget estimates tensor, list and JSON working space.
    """
    requests = tuple(requests)
    if (type(max_trajectories) is not int or not 1 <= max_trajectories <= 1024
            or not requests or len(requests) > max_trajectories):
        raise ValueError("WEST calibration trajectory bound exceeded.")
    for request in requests:
        request.validate()
    first = requests[0]
    signature = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if any(signature(request) != signature(first) for request in requests):
        raise ValueError("WEST calibration requests must share sampler, geometry and CFG scale.")
    cfg, pipeline = session.cfg, session.pipeline
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or getattr(inference, "sparse_attention_mode", "dense") != "dense"
            or getattr(inference, "allot_plan_path", "") or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(inference, "temporal_expert_feature_cache", False)
            or getattr(inference, "expert_folding_mode", "off") != "off"
            or getattr(cfg.memory, "expert_device_cache_policy", "lru") in {"oled_temporal", "mira_hot_stage"}
            or getattr(inference, "diffusion_cache_threshold", 0.0)
            or getattr(inference, "moe_token_chunk_size", 0)
            or getattr(inference, "rhymeflow_keyframe_density", 1.0) != 1.0
            or getattr(inference, "cfg_mode", "sequential") != "sequential"
            or tuple(getattr(inference, "cfg_interval", (0.0, 1.0))) != (0.0, 1.0)
            or getattr(inference, "uncond_reuse_stride", 1) != 1
            or getattr(pipeline, "high_noise_model", None) is not None
            or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()):
        raise ValueError("WEST calibration requires resident dense native inference, sequential CFG and caches off.")
    provider = get_model_family_provider(str(cfg.model.type))
    consumer = provider.west_capture_consumer(pipeline) if provider is not None else None
    if consumer is None:
        raise ValueError("This provider has no native WEST capture consumer.")
    model = pipeline.get_training_model()
    parameter = next(model.parameters(), None) if model is not None else None
    if parameter is None:
        raise ValueError("WEST calibration requires a loaded denoiser.")
    output = Path(output_path).resolve()
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", ""),
                   getattr(session, "checkpoint", ""), getattr(session, "adapter", "")):
        if source:
            source_path = Path(source).resolve()
            if output == source_path or (source_path.is_dir() and source_path in output.parents):
                raise ValueError("WEST output cannot replace a model source artifact.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"WEST prior already exists: {output}.")

    from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver
    from mirai.core.training.preview.preview import run_native_denoise_loop
    from mirai.core.training.preview.preview_solvers import PreviewSolverSpec, resolve_preview_solver

    geometry = (first.frames, first.height, first.width)
    target = pipeline.preview_latent_geometry(frame_count=first.frames, height=first.height, width=first.width)
    shift = float(pipeline.resolve_flow_shift_for_latent_shape((1, *target)))
    solver = resolve_preview_solver(first.scheduler, PreviewSolverSpec(
        num_inference_steps=first.steps, flow_shift=shift, device=str(parameter.device), num_train_timesteps=1000))
    if type(solver) is not {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}[first.scheduler]:
        raise ValueError("WEST calibration requires the built-in Euler or UniPC sampler.")
    sigmas = tuple(float(v) for v in solver.timesteps.detach().cpu().tolist())
    branches = ("cond", "uncond") if first.cfg_scale > 1 else ("cond",)
    expected = len(requests) * len(sigmas) * len(branches) * consumer.layer_count()
    if type(max_observations) is not int or max_observations < expected:
        raise ValueError("WEST calibration observation bound is too small for the requested trajectories.")
    split = json.dumps([asdict(r) for r in requests], sort_keys=True, separators=(",", ":"), allow_nan=False)
    source, adapter = consumer.source_fingerprint(), consumer.adapter_signature()
    accumulator = WestCalibrationAccumulator(
        model_sha256=source, calibration_sha256=hashlib.sha256(split.encode()).hexdigest(),
        sigmas=sigmas, block_size=block_size, branches=branches, sampler=first.scheduler,
        geometry=geometry, cfg_scale=float(first.cfg_scale), adapter_sha256=adapter,
        max_map_bytes=max_map_bytes, max_observations=max_observations,
    )
    grid, heads = consumer.capture_shape(geometry)
    accumulator.preflight(grid, heads)
    for request in requests:
        with consumer.bind(accumulator, request.seed) as run:
            run_native_denoise_loop(
                pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
                scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
                height=request.height, width=request.width, cfg_mode="sequential", block_sparse_run=run,
            )
            run.finish()
    if accumulator.observations != expected:
        raise ValueError("WEST calibration trajectory observations are incomplete.")
    if consumer.source_fingerprint() != source or consumer.adapter_signature() != adapter:
        raise ValueError("WEST model or adapter changed during calibration.")
    prior = accumulator.finish()
    prior.save(output)
    return WestCalibrationResult(prior, len(requests), accumulator.observations,
                                 accumulator.map_bytes, accumulator.working_bytes)
