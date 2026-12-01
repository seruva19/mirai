"""Bounded native final-video and CUDA latency evaluator for ALLOT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch

from mirai.core.inference.allot_sparsity_plan import (
    AllotPlan, TrajectoryMeasurement, calibrate_allot,
)
from mirai.core.models.providers import get_model_family_provider
from mirai.core.moe.routing.esea_schedule import fingerprint_model


@dataclass(frozen=True)
class AllotRequest:
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg_scale: float
    frames: int
    height: int
    width: int
    scheduler: str = "euler"

    def validate(self) -> "AllotRequest":
        if (not isinstance(self.prompt, str) or not self.prompt
                or not isinstance(self.negative_prompt, str) or type(self.seed) is not int or self.seed < 0
                or any(type(v) is not int or v < 1 for v in (self.steps, self.frames, self.height, self.width))
                or type(self.cfg_scale) not in (int, float) or not math.isfinite(self.cfg_scale)
                or self.cfg_scale <= 0 or self.scheduler not in {"euler", "unipc"}):
            raise ValueError("Invalid ALLOT calibration request.")
        return self


def calibrate_native_allot(
    session: Any, *, requests: Sequence[AllotRequest], window_sizes: Sequence[int],
    output_path: str | Path, budget_kind: str, budget_value_ms: float,
    max_evaluations: int, max_trajectory_runs: int, max_reference_bytes: int = 1073741824,
    correction_rounds: int = 3, warmup_runs: int = 1, vae_device: str = "cpu",
    overwrite: bool = False,
) -> AllotPlan:
    """Calibrate mean decoded-video MSE and mean denoising milliseconds.

    Every evaluation regenerates each fixed-seed request. Timings cover only
    the synchronized denoising loop and include every sequential CFG branch;
    text encoding and VAE decoding are outside the latency budget. The frame
    budget is multiplied by the number of requested output frames.
    """
    requests = tuple(requests)
    if not requests or len(requests) > 16:
        raise ValueError("ALLOT calibration requires 1 to 16 requests.")
    for request in requests:
        request.validate()
    first = requests[0]
    signature = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if any(signature(request) != signature(first) for request in requests):
        raise ValueError("ALLOT calibration requests must share sampler, geometry and CFG scale.")
    if (type(max_evaluations) is not int or type(max_trajectory_runs) is not int
            or type(max_reference_bytes) is not int or max_reference_bytes < 1
            or type(warmup_runs) is not int or not 0 <= warmup_runs <= 8
            or type(correction_rounds) is not int or correction_rounds < 0
            or budget_kind not in {"trajectory", "frame"}
            or type(budget_value_ms) not in (int, float) or not math.isfinite(budget_value_ms)
            or budget_value_ms <= 0
            or not 1 <= max_evaluations <= 100000 or max_trajectory_runs < 1
            or max_evaluations * len(requests) + warmup_runs > max_trajectory_runs
            or vae_device not in {"cpu", "cuda"}):
        raise ValueError("Invalid or exceeded ALLOT calibration resource bound.")
    if len(requests) * first.frames * first.height * first.width * 3 * 4 > max_reference_bytes:
        raise ValueError("ALLOT requested reference videos exceed the memory bound.")
    cfg = session.cfg
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or getattr(session, "_resident_vae", False)
            or getattr(inference, "allot_plan_path", "") or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "sparse_attention_mode", "dense") != "basa"
            or getattr(inference, "sparse_attention_layout", "3d") != "1d"
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(inference, "temporal_expert_feature_cache", False)
            or getattr(inference, "diffusion_cache_threshold", 0.0)
            or getattr(inference, "moe_token_chunk_size", 0)
            or getattr(inference, "cfg_mode", "sequential") != "sequential"
            or tuple(getattr(inference, "cfg_interval", (0.0, 1.0))) != (0.0, 1.0)
            or getattr(inference, "uncond_reuse_stride", 1) != 1):
        raise ValueError("ALLOT calibration requires eager resident native inference, 1-D BASA, sequential CFG and caches off.")
    provider = get_model_family_provider(str(cfg.model.type))
    consumer = provider.attention_density_consumer(session.pipeline) if provider is not None else None
    if consumer is None:
        raise ValueError("This provider has no ALLOT density consumer.")
    pipeline = session.pipeline
    model = pipeline.get_training_model()
    parameter = next(model.parameters(), None) if model is not None else None
    if parameter is None or parameter.device.type != "cuda":
        raise ValueError("Native ALLOT latency calibration requires a CUDA denoiser.")
    output = Path(output_path).resolve()
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", "")):
        if source:
            source_path = Path(source).resolve()
            if output == source_path or (source_path.is_dir() and source_path in output.parents):
                raise ValueError("ALLOT output cannot replace a model source artifact.")
    if output.exists() and not overwrite:
        raise FileExistsError(f"ALLOT plan already exists: {output}.")

    from mirai.core.training.preview.preview_solvers import PreviewSolverSpec, resolve_preview_solver
    from mirai.core.training.preview.preview import run_native_denoise_loop

    geometry = (first.frames, first.height, first.width)
    target_shape = pipeline.preview_latent_geometry(frame_count=first.frames, height=first.height, width=first.width)
    shift = float(pipeline.resolve_flow_shift_for_latent_shape((1, *target_shape)))
    solver = resolve_preview_solver(first.scheduler, PreviewSolverSpec(
        num_inference_steps=first.steps, flow_shift=shift, device=str(parameter.device), num_train_timesteps=1000))
    from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver
    if type(solver) is not {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}[first.scheduler]:
        raise ValueError("ALLOT requires the built-in Euler or UniPC sigma sampler.")
    timesteps = tuple(float(v) for v in solver.timesteps.detach().cpu().tolist())
    split = json.dumps([asdict(r) for r in requests], sort_keys=True, separators=(",", ":"), allow_nan=False)
    line = consumer.calibration_lineage(split_sha256=hashlib.sha256(split.encode()).hexdigest(),
                                       sampler=first.scheduler, timesteps=timesteps, geometry=geometry,
                                       cfg_scale=float(first.cfg_scale))
    token_count = math.prod(line.visual_grid)
    if any(type(value) is not int for value in window_sizes):
        raise ValueError("ALLOT window sizes must be integer token counts.")
    sizes = tuple(sorted(token_count if value == 0 else value for value in window_sizes))
    if (not sizes or len(set(sizes)) != len(sizes) or any(type(v) is not int or not 1 <= v <= token_count for v in sizes)
            or sizes[-1] != token_count):
        raise ValueError("ALLOT window sizes must be unique visual-token counts including the full grid.")
    cells = len(line.timesteps) * len(line.layers)
    required = 1 + cells * (len(sizes) - 1) + 1 + correction_rounds
    if max_evaluations < required:
        raise ValueError(f"ALLOT needs at least {required} evaluations for this bounded calibration.")
    densities = tuple(size / token_count for size in sizes)
    dense = tuple(tuple(1.0 for _ in line.layers) for _ in line.timesteps)
    references: list[torch.Tensor] = []
    evaluations = 0

    def run(request, matrix, timer=None):
        return run_native_denoise_loop(
            pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
            cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
            scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
            height=request.height, width=request.width, cfg_mode="sequential", allot_probe=(line, matrix),
            allot_consumer=consumer, allot_measurement=timer,
        )[0]

    for _ in range(warmup_runs):
        run(first, dense)

    def evaluate(matrix):
        nonlocal evaluations
        if evaluations >= max_evaluations:
            raise ValueError("ALLOT evaluation bound exceeded.")
        baseline = evaluations == 0
        evaluations += 1
        latency, error = 0.0, 0.0
        cell_times = [[0.0 for _ in line.layers] for _ in line.timesteps]
        for index, request in enumerate(requests):
            timer = consumer.timer(len(line.timesteps))
            latent = run(request, matrix, timer)
            latency += timer.latency_ms
            for step, row in enumerate(timer.cell_latency_ms):
                for layer, value in enumerate(row):
                    cell_times[step][layer] += value
            try:
                pipeline.load_vae(device=vae_device)
                video = pipeline.decode_latents_native([latent]).detach().to(device="cpu", dtype=torch.float32)
            finally:
                pipeline.offload_vae()
            if not torch.isfinite(video).all():
                raise ValueError("ALLOT evaluator received a non-finite decoded video.")
            if baseline:
                if sum(t.numel() * t.element_size() for t in references) + video.numel() * video.element_size() > max_reference_bytes:
                    raise ValueError("ALLOT decoded reference videos exceed the memory bound.")
                references.append(video)
            else:
                if video.shape != references[index].shape:
                    raise ValueError("ALLOT decoded video shape changed across probes.")
                error += float((video - references[index]).square().mean().item())
        count = len(requests)
        return TrajectoryMeasurement(error / count, latency / count,
                                     tuple(tuple(v / count for v in row) for row in cell_times))

    result = calibrate_allot(line, densities, evaluate, budget_kind=budget_kind,
                             budget_value_ms=budget_value_ms, max_runs=max_evaluations,
                             correction_rounds=correction_rounds)
    if fingerprint_model(model) != line.model_sha256:
        raise RuntimeError("ALLOT source model changed while calibrating.")
    result.save(output, overwrite=overwrite)
    return result
