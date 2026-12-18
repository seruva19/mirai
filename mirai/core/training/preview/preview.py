"""Training preview sampling helpers."""

from __future__ import annotations

import contextlib
import functools
import hashlib
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, ContextManager

from mirai.core.models.native_video import resolve_output_fps
from mirai.core.training.preview.preview_runtime import (
    activate_preview_runtime_assets,
    begin_preview_runtime,
    restore_preview_runtime,
)

try:
    import av
except ModuleNotFoundError:  # pragma: no cover
    av = None  # type: ignore[assignment]

try:
    from PIL import Image
except ModuleNotFoundError:  # pragma: no cover
    Image = None  # type: ignore[assignment]

from mirai.core.inference.cfg_schedule import CfgSchedule
from mirai.core.inference.diffusion_cache import AdaptivePredictionCache, DiffusionPredictionCache

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"Torch is required for preview generation: {exc}")


def _prompt_embed(prompt: str) -> float:
    digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "little") % 10000) / 10000.0


def _parse_resolution(value: Any) -> tuple[int, int]:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return max(1, int(value[0])), max(1, int(value[1]))
    text = str(value).strip().lower()
    if text and "x" in text:
        w_raw, h_raw = text.split("x", 1)
        try:
            return max(1, int(w_raw)), max(1, int(h_raw))
        except ValueError:
            pass
    return 64, 64


def run_cfg_denoise_loop(
    *,
    pipeline: Any,
    prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    seed: int,
    step: int,
    denoise_steps: int,
    scheduler: str,
    cfg_schedule: CfgSchedule | None = None,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    # Place validation-fixture tensors on the model's compute device. Block-swap /
    # residency may have materialised the model on CUDA while the preview inputs
    # would otherwise default to CPU, so resolve the device the same way the
    # native denoise loop does to avoid a cross-device forward.
    device = _resolve_model_compute_device(pipeline)
    dtype = _resolve_model_compute_dtype(pipeline)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) + int(step))
    latent = torch.randn((1,), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    steps = max(1, int(denoise_steps))
    dt = 1.0 / float(steps)
    scale = float(cfg_scale)
    schedule_key = str(scheduler).strip().lower()
    cond_embed = {"t5": torch.tensor([_prompt_embed(prompt)], dtype=dtype, device=device)}
    uncond_embed = {"t5": torch.tensor([_prompt_embed(negative_prompt)], dtype=dtype, device=device)}
    extra_forward_kwargs: dict[str, Any] = dict(pipeline.preview_extra_forward_kwargs())
    stats: list[dict[str, float]] = []
    cached_uncond = None
    last_uncond_step = -1
    reuse_stride = cfg_schedule.uncond_reuse_stride if cfg_schedule is not None else 1
    with torch.no_grad():
        for idx in range(steps):
            t = torch.tensor([1.0 - (idx / float(steps))], dtype=torch.float32)
            if scale <= 1.0 or (cfg_schedule is not None and not cfg_schedule.applies(idx, steps)):
                cached_uncond = None
                v_out = pipeline.forward(latent, t, cond_embed, **extra_forward_kwargs)
            else:
                v_cond = pipeline.forward(latent, t, cond_embed, **extra_forward_kwargs)
                if cached_uncond is None or idx - last_uncond_step >= reuse_stride:
                    v_uncond = pipeline.forward(latent, t, uncond_embed, **extra_forward_kwargs)
                    if reuse_stride > 1:
                        cached_uncond = v_uncond.detach().clone()
                        last_uncond_step = idx
                else:
                    v_uncond = cached_uncond
                v_out = v_uncond + scale * (v_cond - v_uncond)
            if schedule_key == "euler":
                latent = latent - (v_out * dt)
            else:
                latent = latent - (v_out * dt)
            stats.append(
                {
                    "step": float(idx),
                    "latent_mean": float(latent.detach().float().mean().item()),
                    "latent_std": float(latent.detach().float().std(unbiased=False).item()),
                }
            )
    return latent, stats


def _as_context_tensor(context: Any, device: "torch.device") -> "torch.Tensor":
    """Normalise an ``encode_prompt`` result to a single (1, S, D) tensor.

    Native text encoders may return a list of per-prompt tensors or a single
    tensor. The denoise loop encodes one prompt at a time, so collapse either
    form to ``(1, S, D)`` on ``device``.
    """
    if isinstance(context, (list, tuple)):
        context = context[0] if len(context) == 1 else torch.stack(list(context), dim=0)
    if not torch.is_tensor(context):
        context = torch.as_tensor(context)
    context = context.to(device)
    if context.ndim == 2:
        context = context.unsqueeze(0)
    return context


def _resolve_model_compute_device(pipeline: Any) -> "torch.device":
    """Return the device the model actually lives on for preview sampling.

    The preview noise must be created on the same device as the transformer
    weights. Block-swap / residency may leave some blocks on CPU while the
    resident parameters (e.g. patch embedding) stay on GPU, so prefer a CUDA
    parameter when present. Falls back to the cuda/cpu heuristic when no
    parameters are found.
    """
    candidates = []
    model = pipeline.get_training_model()
    if model is not None:
        candidates.append(model)
    for attr in ("low_noise_model", "high_noise_model"):
        expert = getattr(pipeline, attr, None)
        if expert is not None:
            candidates.append(expert)
    fallback: Any = None
    for module in candidates:
        try:
            params = module.parameters()
        except Exception:
            continue
        for param in params:
            dev = param.device
            if dev.type == "cuda":
                return dev
            if fallback is None:
                fallback = dev
    if fallback is not None:
        return fallback
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_model_compute_dtype(pipeline: Any) -> "torch.dtype":
    """Return the dtype of the model's leading parameters for preview sampling.

    The trainer casts the model to its compute dtype (e.g. bf16), so validation
    preview inputs built here must match that dtype or the first matmul fails
    with a Float/BFloat16 mismatch. Falls back to float32 when no parameters
    are found.
    """
    model = pipeline.get_training_model()
    if model is not None:
        try:
            for param in model.parameters():
                return param.dtype
        except Exception:  # pragma: no cover - defensive
            pass
    return torch.float32


def _has_native_sampler_override(pipeline: Any, method_name: str) -> bool:
    fn = getattr(pipeline, method_name, None)
    if not callable(fn):
        return False
    if method_name in getattr(pipeline, "__dict__", {}):
        return True
    from mirai.core.models.base import BasePipeline

    base_fn = getattr(BasePipeline, method_name, None)
    cls_fn = getattr(type(pipeline), method_name, None)
    return cls_fn is not base_fn


def pipeline_needs_uncond_context(
    pipeline: Any,
    *,
    cfg_scale: float,
    rhymeflow_enabled: bool,
    task: str,
) -> bool:
    from mirai.core.inference.conditioning import TEXT_TO_VIDEO

    return (
        float(cfg_scale) > 1.0
        or bool(rhymeflow_enabled)
        or _has_native_sampler_override(pipeline, "sample_native_conditioned_media")
        or (
            _has_native_sampler_override(pipeline, "sample_native_preview")
            and task == TEXT_TO_VIDEO
        )
    )


def _encode_native_prompt(pipeline, prompt, prepared, device):
    encode_conditioned = getattr(pipeline, "encode_conditioned_prompt", None)
    if callable(encode_conditioned):
        return encode_conditioned(prompt, prepared=prepared, device=device)
    return pipeline.encode_prompt(prompt, device=device)


def _encode_native_prompt_pair(pipeline, prompt, negative_prompt, prepared, device):
    encode_pair = getattr(pipeline, "encode_conditioned_prompt_pair", None)
    if callable(encode_pair):
        return encode_pair(prompt, negative_prompt, prepared=prepared, device=device)
    encode_conditioned = getattr(pipeline, "encode_conditioned_prompt", None)
    if callable(encode_conditioned):
        return (
            encode_conditioned(prompt, prepared=prepared, device=device),
            encode_conditioned(negative_prompt, prepared=prepared, device=device),
        )
    return (
        pipeline.encode_prompt(prompt, device=device),
        pipeline.encode_prompt(negative_prompt, device=device),
    )


def _run_native_denoise_loop(
    *,
    pipeline: Any,
    prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    seed: int,
    step: int,
    denoise_steps: int,
    scheduler: str,
    frame_count: int = 17,
    height: int = 480,
    width: int = 832,
    solver_name: str = "euler",
    cfg_mode: str | None = None,
    cfg_schedule: CfgSchedule | None = None,
    diffusion_cache: DiffusionPredictionCache | None = None,
    sparse_cache_coupling: Any = None,
    temporal_expert_run: Any = None,
    cecar_run: Any = None,
    block_sparse_run: Any = None,
    esea_schedule: Any = None,
    esea_provider: Any = None,
    esea_calibration: Any = None,
    allot_plan: Any = None,
    allot_consumer: Any = None,
    allot_probe: Any = None,
    allot_measurement: Any = None,
    forward_fn: Any = None,
    conditioning: Any | None = None,
    encoded_context: tuple[torch.Tensor, torch.Tensor] | None = None,
    rhymeflow_keyframe_density: float = 1.0,
    rhymeflow_similarity_threshold: float | None = None,
    rhymeflow_cache_budget_bytes: int | None = None,
    conditioning_scope: Callable[[], ContextManager[None]] | None = None,
    compute_device: torch.device | None = None,
) -> tuple[torch.Tensor, list[dict[str, float]]]:
    """Real denoise loop using native T5 encoding and flow matching solver.

    ``forward_fn`` overrides the per-step model call; default ``None`` uses
    ``pipeline.forward`` directly. An ``InferenceSession`` may pass a
    ``torch.compile``-wrapped forward and reuses it across steps.
    """
    fwd = forward_fn if forward_fn is not None else pipeline.forward
    from mirai.core.training.preview.preview_solvers import (
        PreviewSolverSpec,
        resolve_preview_solver,
    )

    scale = float(cfg_scale)
    # ``None`` means the caller states no CFG policy, so a family that owns its
    # own CFG execution keeps its native one. The generic loop below is
    # unaffected: it still defaults to sequential.
    requested_cfg_mode = None if cfg_mode is None else str(cfg_mode).strip().lower()
    cfg_mode_key = requested_cfg_mode or "sequential"
    if cfg_mode_key not in {"sequential", "batched", "paired"}:
        raise ValueError(f"Unknown CFG mode '{cfg_mode}'.")
    if temporal_expert_run is not None and cecar_run is not None:
        raise ValueError("CECAR cannot share temporal expert execution.")
    expert_run = temporal_expert_run if temporal_expert_run is not None else cecar_run
    if expert_run is not None and (
        cfg_mode_key != "sequential" or (cfg_schedule is not None and cfg_schedule.enabled)
        or diffusion_cache is not None or sparse_cache_coupling is not None
        or esea_schedule is not None or esea_calibration is not None
        or forward_fn is not None or getattr(pipeline, "owns_native_conditioned_sampling", False)
        or callable(getattr(pipeline, "sample_native_preview", None))
    ):
        raise ValueError("Temporal expert execution requires eager, sequential, unscheduled native CFG.")
    if sparse_cache_coupling is not None:
        if (not getattr(pipeline, "supports_sparse_cache_coupling", False)
                or cfg_mode_key != "sequential" or (cfg_schedule is not None and cfg_schedule.enabled)
                or getattr(pipeline, "_expert_feature_cache", None) is not None):
            raise ValueError("Sparse-cache coupling requires a supported provider and sequential unscheduled CFG.")
        if sparse_cache_coupling.policy.mode == "recap" and diffusion_cache is None:
            raise ValueError("RECAP requires a diffusion prediction cache.")
        if getattr(pipeline, "owns_native_conditioned_sampling", False) or callable(
                getattr(pipeline, "sample_native_preview", None)):
            raise ValueError("This native sampler does not implement sparse-cache coupling.")
    device = compute_device if compute_device is not None else _resolve_model_compute_device(pipeline)
    model_dtype = _resolve_model_compute_dtype(pipeline)

    from mirai.core.inference.conditioning import (
        TEXT_TO_VIDEO,
        VIDEO_TO_VIDEO,
        InferenceConditioningRequest,
        PreparedInferenceConditioning,
        blend_source_with_noise,
        denoising_schedule_start,
    )

    request = conditioning or InferenceConditioningRequest(
        frame_count=int(frame_count),
        height=int(height),
        width=int(width),
    )
    request.validate()

    rhymeflow_enabled = float(rhymeflow_keyframe_density) != 1.0
    if rhymeflow_similarity_threshold is not None:
        from mirai.core.inference.rhymeflow_scheduler import validate_similarity_threshold
        validate_similarity_threshold(rhymeflow_similarity_threshold, density=float(rhymeflow_keyframe_density))
    joint_rhymeflow = False
    if rhymeflow_enabled:
        from mirai.core.inference.rhymeflow_scheduler import RhymeFlowJointSampler
        joint_rhymeflow = (isinstance(pipeline, RhymeFlowJointSampler)
                           and callable(getattr(pipeline, "sample_native_rhymeflow", None)))
        if joint_rhymeflow and requested_cfg_mode is None:
            cfg_mode_key = getattr(pipeline, "rhymeflow_default_cfg_mode", "sequential")
        supported_cfg_modes = getattr(pipeline, "rhymeflow_cfg_modes", ("sequential",))
        if (not 0 < float(rhymeflow_keyframe_density) < 1
                or (not joint_rhymeflow and request.task != TEXT_TO_VIDEO)
                or cfg_mode_key not in (supported_cfg_modes if joint_rhymeflow else ("sequential",))
                or solver_name != "euler" or forward_fn is not None
                or diffusion_cache is not None or sparse_cache_coupling is not None
                or expert_run is not None or block_sparse_run is not None
                or esea_schedule is not None or esea_calibration is not None
                or allot_plan is not None or allot_probe is not None
                or cfg_schedule is not None and cfg_schedule.enabled
                or getattr(pipeline, "_expert_feature_cache", None) is not None
                or (not joint_rhymeflow and getattr(pipeline, "owns_native_conditioned_sampling", False))
                or (not joint_rhymeflow and callable(getattr(pipeline, "sample_native_preview", None)))
                or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
                or getattr(pipeline, "high_noise_model", None) is not None):
            raise ValueError("Partial RhymeFlow requires Euler with a supported unscheduled CFG mode and competing caches and policies off; video-only providers require text-to-video.")
        if not joint_rhymeflow and not getattr(pipeline, "supports_rhymeflow_subset", False):
            raise ValueError("The model provider does not implement full-context selected-frame evaluation for RhymeFlow.")
        if not joint_rhymeflow and getattr(pipeline, "rhymeflow_media_type", None) != "video":
            raise ValueError("Partial RhymeFlow requires a video-only provider; audio requires an audio-compatible evaluator.")

    if allot_measurement is not None and allot_plan is None and allot_probe is None:
        raise ValueError("ALLOT timing requires a bound plan or calibration probe.")

    if allot_plan is not None or allot_probe is not None:
        if (allot_plan is not None and allot_probe is not None or allot_consumer is None
                or esea_calibration is not None
                or expert_run is not None or request.task != TEXT_TO_VIDEO
                or cfg_mode_key != "sequential" or forward_fn is not None
                or diffusion_cache is not None or sparse_cache_coupling is not None
                or (cfg_schedule is not None and cfg_schedule.enabled)
                or getattr(pipeline, "_expert_feature_cache", None) is not None
                or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
                or getattr(pipeline, "high_noise_model", None) is not None
                or getattr(pipeline, "owns_native_conditioned_sampling", False)
                or callable(getattr(pipeline, "sample_native_preview", None))):
            raise ValueError("ALLOT requires an independent single-denoiser sequential text-to-video trajectory with caches off.")

    if esea_schedule is not None or esea_calibration is not None:
        if (esea_schedule is not None and esea_calibration is not None
                or request.task != TEXT_TO_VIDEO or cfg_mode_key != "sequential"
                or forward_fn is not None
                or diffusion_cache is not None or sparse_cache_coupling is not None
                or (cfg_schedule is not None and cfg_schedule.enabled)
                or getattr(pipeline, "_expert_feature_cache", None) is not None
                or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
                or getattr(pipeline, "high_noise_model", None) is not None
                or getattr(pipeline, "owns_native_conditioned_sampling", False)
                or callable(getattr(pipeline, "sample_native_preview", None))):
            raise ValueError("ESEA requires single-denoiser text-to-video sampling with sequential unscheduled CFG and caches off.")

    # Model-agnostic latent geometry: [C, T_lat, H_lat, W_lat]
    channels, t_lat, h_lat, w_lat = pipeline.preview_latent_geometry(
        frame_count=frame_count, height=height, width=width
    )
    target_shape = (channels, t_lat, h_lat, w_lat)

    # A dedicated per-run generator owns both provider-side posterior sampling
    # and the initial diffusion noise without touching global RNG state.
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) + int(step))
    with conditioning_scope() if conditioning_scope else contextlib.nullcontext():
        prepare_conditioning = getattr(pipeline, "prepare_inference_conditioning", None)
        prepared = (
            prepare_conditioning(request, device=str(device), generator=g)
            if callable(prepare_conditioning)
            else PreparedInferenceConditioning.unconditioned(request)
        )
        if not isinstance(prepared, PreparedInferenceConditioning):
            raise TypeError("prepare_inference_conditioning() must return PreparedInferenceConditioning.")
        if rhymeflow_enabled and not joint_rhymeflow and (prepared.prompt_media is not None
                or prepared.condition_latent is not None or prepared.source_latent is not None
                or prepared.forward_media):
            raise ValueError("Partial RhymeFlow does not support provider-supplied media conditioning.")

        needs_uncond_context = pipeline_needs_uncond_context(
            pipeline,
            cfg_scale=scale,
            rhymeflow_enabled=rhymeflow_enabled,
            task=request.task,
        )
        if encoded_context is None:
            try:
                pipeline.load_text_encoder(device=str(device) if conditioning_scope else "cpu")
                if needs_uncond_context:
                    encoded_context = _encode_native_prompt_pair(
                        pipeline, prompt, negative_prompt or "", prepared, str(device),
                    )
                else:
                    encoded_context = (
                        _encode_native_prompt(pipeline, prompt, prepared, str(device)),
                        None,
                    )
            finally:
                pipeline.offload_text_encoder()
        context = _as_context_tensor(encoded_context[0], device)
        context_null = (
            None
            if encoded_context[1] is None
            else _as_context_tensor(encoded_context[1], device)
        )

    # Generate initial noise
    noise = torch.randn(target_shape, dtype=torch.float32, device=device, generator=g)

    if joint_rhymeflow:
        from mirai.core.moe.runtime.specs import get_active_moe_optimization_policy
        if get_active_moe_optimization_policy().packed_bitplane_streaming:
            raise ValueError("Partial RhymeFlow does not support paged bitplane streaming.")
        sampled = pipeline.sample_native_rhymeflow(
            request=request, prepared=prepared, noise=noise, context=context,
            context_null=context_null, denoise_steps=max(1, int(denoise_steps)),
            guidance_scale=float(scale), generator=g, solver_name=str(solver_name),
            rhymeflow_keyframe_density=float(rhymeflow_keyframe_density), cfg_mode=cfg_mode_key,
            **({"rhymeflow_similarity_threshold": float(rhymeflow_similarity_threshold)}
               if rhymeflow_similarity_threshold is not None else {}),
            **({"rhymeflow_cache_budget_bytes": int(rhymeflow_cache_budget_bytes)}
               if rhymeflow_cache_budget_bytes is not None else {}),
        )
        return sampled, []

    if diffusion_cache is not None and cfg_schedule is not None and cfg_schedule.enabled:
        raise ValueError("Diffusion caching cannot be combined with scheduled CFG.")
    cache_kwargs = {}
    if diffusion_cache is not None and getattr(pipeline, "supports_native_diffusion_cache", False):
        cache_kwargs["diffusion_cache"] = diffusion_cache

    schedule_kwargs = {}
    if cfg_schedule is not None and cfg_schedule.enabled:
        if getattr(pipeline, "supports_native_cfg_schedule", False):
            schedule_kwargs["cfg_schedule"] = cfg_schedule

    if block_sparse_run is not None and (
        cfg_mode_key not in (getattr(pipeline, "native_block_sparse_cfg_modes", ()) or ("sequential",))
        or diffusion_cache is not None or sparse_cache_coupling is not None
        or expert_run is not None or forward_fn is not None
        or cfg_schedule is not None and cfg_schedule.enabled
    ):
        raise ValueError("Block-sparse reference requires a supported CFG mode and competing caches and schedules off.")
    conditioned_sampler = getattr(pipeline, "sample_native_conditioned_media", None)
    conditioned_sparse = (callable(conditioned_sampler)
                          and getattr(pipeline, "owns_native_conditioned_sampling", False)
                          and request.task == TEXT_TO_VIDEO
                          and cfg_mode_key in getattr(pipeline, "native_block_sparse_cfg_modes", ()))
    if (block_sparse_run is not None and callable(conditioned_sampler)
            and getattr(pipeline, "owns_native_conditioned_sampling", False) and not conditioned_sparse):
        raise ValueError("Block-sparse reference requires the native denoising step/branch boundary.")
    if callable(conditioned_sampler) and not rhymeflow_enabled:
        if getattr(pipeline, "owns_native_conditioned_sampling", False) and diffusion_cache is not None and not cache_kwargs:
            raise ValueError("This native conditioned sampler does not support diffusion caching.")
        if getattr(pipeline, "owns_native_conditioned_sampling", False) and cfg_schedule is not None and cfg_schedule.enabled and not schedule_kwargs:
            raise ValueError("This native conditioned sampler does not support CFG scheduling.")
        sampled = conditioned_sampler(
            request=request,
            prepared=prepared,
            noise=noise,
            context=context,
            context_null=context_null,
            denoise_steps=max(1, int(denoise_steps)),
            guidance_scale=float(scale),
            generator=g,
            solver_name=str(solver_name),
            **schedule_kwargs,
            **cache_kwargs,
            **({} if requested_cfg_mode is None else {"cfg_mode": requested_cfg_mode}),
            **({"block_sparse_run": block_sparse_run} if block_sparse_run is not None and conditioned_sparse else {}),
        )
        if sampled is not None:
            if block_sparse_run is not None and not conditioned_sparse:
                raise ValueError("Block-sparse reference requires the native denoising step/branch boundary.")
            return sampled, []
        if block_sparse_run is not None and conditioned_sparse:
            raise ValueError("Block-sparse native conditioned sampler returned no output.")

    native_sampler = getattr(pipeline, "sample_native_preview", None)
    from mirai.core.moe.runtime.specs import get_active_moe_optimization_policy
    bitplane_streaming = get_active_moe_optimization_policy().packed_bitplane_streaming
    if bitplane_streaming and rhymeflow_enabled:
        raise ValueError("Partial RhymeFlow does not support paged bitplane streaming.")
    if bitplane_streaming and callable(native_sampler) and request.task == TEXT_TO_VIDEO:
        raise ValueError("Paged bitplane requires a denoising step scope from the native sampler.")
    if (block_sparse_run is not None and callable(native_sampler)
            and cfg_mode_key not in getattr(pipeline, "native_block_sparse_cfg_modes", ())):
        raise ValueError("Block-sparse reference requires the native denoising step/branch boundary.")
    if callable(native_sampler) and request.task == TEXT_TO_VIDEO:
        if diffusion_cache is not None and not cache_kwargs:
            raise ValueError("This native sampler does not support diffusion caching.")
        if cfg_schedule is not None and cfg_schedule.enabled and not schedule_kwargs:
            raise ValueError("This native sampler does not support CFG scheduling.")
        sampled = native_sampler(
            noise=noise,
            context=context,
            context_null=context_null,
            denoise_steps=max(1, int(denoise_steps)),
            guidance_scale=float(scale),
            generator=g,
            solver_name=str(solver_name),
            **schedule_kwargs,
            **cache_kwargs,
            **({} if requested_cfg_mode is None else {"cfg_mode": requested_cfg_mode}),
            **({"sampling_geometry": (int(request.frame_count), int(request.height), int(request.width))}
               if getattr(block_sparse_run, "requires_native_sampling_geometry", False) else {}),
            **({"block_sparse_run": block_sparse_run} if block_sparse_run is not None else {}),
        )
        return sampled, []

    if cfg_mode_key == "paired":
        raise ValueError("Paired CFG requires a family-owned native sampler.")

    # Resolve the configured solver through the preview solver registry.
    steps = max(1, int(denoise_steps))
    flow_shift = float(
        pipeline.resolve_flow_shift_for_latent_shape((1, *target_shape))
    )
    solver = resolve_preview_solver(
        solver_name,
        PreviewSolverSpec(
            num_inference_steps=steps,
            flow_shift=flow_shift,
            device=str(device),
            num_train_timesteps=1000,
        ),
    )
    configure_block_sampling = getattr(block_sparse_run, "configure_sampling", None)
    if configure_block_sampling is not None:
        configure_block_sampling(sampler=str(solver_name),
                                 geometry=(int(frame_count), int(height), int(width)), cfg_scale=scale,
                                 solver=solver)
    configure_block_timesteps = getattr(block_sparse_run, "configure_timesteps", None)
    if configure_block_timesteps is not None:
        configure_block_timesteps(solver.timesteps)
    esea_binding = contextlib.nullcontext()
    allot_binding = contextlib.nullcontext()
    if allot_plan is not None or allot_probe is not None:
        from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver

        supported = {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}
        if solver_name not in supported or type(solver) is not supported[solver_name]:
            raise ValueError("ALLOT requires the built-in Euler or UniPC sigma sampler.")
        if allot_plan is not None:
            allot_plan.validate()
            lineage, densities = allot_plan.lineage, allot_plan.densities
        else:
            lineage, densities = allot_probe
        allot_binding = allot_consumer.bind(
            lineage, densities, sampler=str(solver_name),
            timesteps=tuple(float(value) for value in solver.timesteps.detach().cpu().tolist()),
            geometry=(int(frame_count), int(height), int(width)), cfg_scale=scale,
        )
    if esea_schedule is not None or esea_calibration is not None:
        from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver

        supported = {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}
        if solver_name not in supported or type(solver) is not supported[solver_name]:
            raise ValueError("ESEA requires the built-in Euler or UniPC sigma sampler.")
        sampling = {
            "sampler": str(solver_name),
            "timesteps": tuple(float(value) for value in solver.timesteps.detach().cpu().tolist()),
            "geometry": (int(frame_count), int(height), int(width)),
            "cfg_mode": cfg_mode_key,
            "cfg_scale": scale,
        }
        if esea_calibration is not None:
            esea_calibration.begin_run(**sampling)
        else:
            if esea_provider is None or not esea_provider.esea_schedule:
                raise ValueError("ESEA requires a supporting model provider.")
            esea_binding = esea_provider.bind_esea_schedule(pipeline, esea_schedule, **sampling)
    if allot_plan is not None or allot_probe is not None:
        actual_policy = esea_binding.allot_policy() if esea_schedule is not None else None
        if lineage.esea_policy != actual_policy:
            raise ValueError("ALLOT ESEA schedule or effective policy lineage mismatch.")
    if request.task == VIDEO_TO_VIDEO:
        source = torch.as_tensor(prepared.source_latent)
        if source.ndim == 5 and int(source.shape[0]) == 1:
            source = source[0]
        if tuple(source.shape) != target_shape:
            raise ValueError(
                "V2V source latent does not match requested geometry: "
                f"{tuple(source.shape)} vs {target_shape}."
            )
        source = source.to(device=device, dtype=noise.dtype)
        begin_index = denoising_schedule_start(
            steps, float(prepared.denoising_strength)
        )
        set_begin_index = getattr(solver, "set_begin_index", None)
        if not callable(set_begin_index):
            raise ValueError(
                f"Solver '{solver_name}' does not support V2V schedule truncation."
            )
        set_begin_index(begin_index)
        if len(solver.timesteps) == 0:
            return source, []
        sigma = solver.timesteps[0].to(device=device, dtype=noise.dtype)
        latents = [blend_source_with_noise(source, noise, sigma)]
    else:
        latents = [noise]
    prepared.pin_condition(latents[0])

    if rhymeflow_enabled:
        from mirai.core.inference.rhymeflow_scheduler import (
            RhymeFlowSchedule, run_rhymeflow_euler, uniform_keyframes,
        )
        from mirai.core.inference.solvers.flow import EulerFlowSolver
        if type(solver) is not EulerFlowSolver:
            raise ValueError("Partial RhymeFlow requires the built-in Euler solver.")
        sigmas = tuple(float(value) for value in solver.timesteps.detach().cpu().tolist()) + (0.0,)
        keys = uniform_keyframes(int(latents[0].shape[1]), float(rhymeflow_keyframe_density))
        evaluator = pipeline.build_rhymeflow_evaluator(
            context=context, unconditional_context=context_null, guidance_scale=scale,
        )
        if not callable(evaluator):
            raise ValueError("The model provider did not supply a RhymeFlow evaluator.")
        autocast = (torch.amp.autocast("cuda", dtype=model_dtype)
                    if device.type == "cuda" and model_dtype in {torch.float16, torch.bfloat16}
                    else contextlib.nullcontext())
        try:
            with autocast:
                result = run_rhymeflow_euler(
                    sample=latents[0].unsqueeze(0), sigmas=sigmas, evaluator=evaluator,
                    schedule=RhymeFlowSchedule(keyframes=keys, warmup_steps=min(2, len(sigmas) - 1),
                                               similarity_threshold=rhymeflow_similarity_threshold),
                )
        finally:
            close = getattr(evaluator, "close", None)
            if callable(close):
                close()
        return result.squeeze(0), []

    # Accumulate scalar statistics on device and transfer them together after
    # denoising to avoid synchronizing the device inside every step.
    stat_accum: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    saliency_guidance = None
    uses_saliency_guidance = bool(
        getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
    )
    if (diffusion_cache is not None or sparse_cache_coupling is not None) and (
        uses_saliency_guidance or getattr(pipeline, "high_noise_model", None) is not None
    ):
        raise ValueError("Diffusion caching requires a single denoiser without previous-step routing guidance.")
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=model_dtype)
        if device.type == "cuda"
        and model_dtype in {torch.float16, torch.bfloat16}
        else contextlib.nullcontext()
    )
    cached_uncond = None
    last_uncond_step = -1
    reuse_stride = cfg_schedule.uncond_reuse_stride if cfg_schedule is not None else 1
    binding = (pipeline.sparse_cache_coupling(sparse_cache_coupling)
               if sparse_cache_coupling is not None else contextlib.nullcontext())

    def scoped_fwd(*args, **kwargs):
        if not bitplane_streaming:
            return fwd(*args, **kwargs)
        from mirai.core.models.compressed_weights.packed.bitplane_streaming import bitplane_denoising_step
        with bitplane_denoising_step(idx, len(solver.timesteps)):
            return fwd(*args, **kwargs)

    def branch_forward(branch, sample, timestep, text, **kwargs):
        if block_sparse_run is not None:
            block_sparse_run.begin_branch(idx, branch)
        try:
            if expert_run is not None:
                expert_run.begin_branch(idx, branch)
                result = scoped_fwd(sample, timestep, text, **kwargs)
                expert_run.end_branch()
                return result
            if sparse_cache_coupling is None:
                return scoped_fwd(sample, timestep, text, **kwargs)
            return sparse_cache_coupling.predict(branch, lambda: scoped_fwd(sample, timestep, text, **kwargs))
        finally:
            if block_sparse_run is not None:
                block_sparse_run.end_branch()

    with torch.no_grad(), autocast_ctx, binding, esea_binding as esea_state, allot_binding as allot_state, (allot_measurement or contextlib.nullcontext()):
        for idx, t_val in enumerate(solver.timesteps):
            if allot_state is not None:
                allot_state.set_step(idx)
            if esea_state is not None:
                esea_state.set_step(idx)
            if esea_calibration is not None:
                esea_calibration.set_step(idx)
            prepared.pin_condition(latents[0])
            timestep = t_val.unsqueeze(0).to(device)
            x_list = latents
            sample_a = torch.stack(x_list, dim=0)
            if uses_saliency_guidance and saliency_guidance is None:
                saliency_guidance = sample_a.detach()

            cache_inputs = (sample_a, timestep)
            if sparse_cache_coupling is not None and not sparse_cache_coupling.exact_dense:
                sparse_cache_coupling.tick()
                branches = ("cond", "uncond") if scale > 1.0 else ("cond",)
                if diffusion_cache is not None and any(
                    sparse_cache_coupling.needs_anchor(branch) for branch in branches
                ):
                    diffusion_cache.invalidate()
            if isinstance(diffusion_cache, AdaptivePredictionCache) and idx + 1 == len(solver.timesteps):
                # Conditioned runs may truncate the requested schedule.
                diffusion_cache.invalidate()
            reused = diffusion_cache.lookup(cache_inputs) if diffusion_cache is not None else None
            if reused is not None:
                v_out = reused[0]
            else:
                text_cond = {"t5": context}
                guided = scale > 1.0 and (
                    cfg_schedule is None or cfg_schedule.applies(idx, len(solver.timesteps))
                )
                if not guided:
                    cached_uncond = None
                    v_out = branch_forward(
                        "cond",
                        sample_a,
                        timestep,
                        text_cond,
                        **(
                            {"routing_guidance_latents": saliency_guidance}
                            if uses_saliency_guidance
                            else {}
                        ),
                    )
                else:
                    refresh = cached_uncond is None or idx - last_uncond_step >= reuse_stride
                    if cfg_mode_key == "batched" and refresh:
                        from mirai.core.inference.cfg_batching import (
                            build_batched_cfg_inputs,
                            split_batched_cfg_output,
                        )

                        batch = build_batched_cfg_inputs(
                            sample=sample_a,
                            timestep=timestep,
                            conditional=context,
                            unconditional=context_null,
                        )
                        v_uncond, v_cond = split_batched_cfg_output(
                            scoped_fwd(
                                batch.sample,
                                batch.timestep,
                                batch.text_embeds,
                                **(
                                    {
                                        "routing_guidance_latents": torch.cat(
                                            (saliency_guidance, saliency_guidance),
                                            dim=0,
                                        )
                                    }
                                    if uses_saliency_guidance
                                    else {}
                                ),
                            )
                        )
                    else:
                        text_uncond = {"t5": context_null}
                        guidance_kwargs = (
                            {"routing_guidance_latents": saliency_guidance}
                            if uses_saliency_guidance
                            else {}
                        )
                        v_cond = branch_forward("cond", sample_a, timestep, text_cond, **guidance_kwargs)
                        v_uncond = (
                            branch_forward("uncond", sample_a, timestep, text_uncond, **guidance_kwargs)
                            if refresh else cached_uncond
                        )
                    if refresh and reuse_stride > 1:
                        cached_uncond = v_uncond.detach().clone()
                        last_uncond_step = idx
                    v_out = v_uncond + scale * (v_cond - v_uncond)
                if diffusion_cache is not None:
                    diffusion_cache.store(cache_inputs, (v_out,))

            if uses_saliency_guidance:
                sigma = timestep.detach().float()
                sigma = sigma.reshape(
                    int(sigma.shape[0]),
                    *((1,) * (int(v_out.ndim) - 1)),
                ).to(device=v_out.device, dtype=v_out.dtype)
                saliency_guidance = (sample_a - sigma * v_out).detach()

            # Solver step
            sample = torch.stack(x_list, dim=0) if not isinstance(x_list[0], torch.Tensor) or x_list[0].ndim < 4 else x_list[0].unsqueeze(0)
            if v_out.ndim == 5 and sample.ndim == 5:
                result = solver.step(
                    v_out.squeeze(0),
                    timestep,
                    sample.squeeze(0),
                    generator=g,
                )
                latents = [result.prev_sample]
            else:
                result = solver.step(v_out, timestep, sample, generator=g)
                latents = [result.prev_sample.squeeze(0)] if result.prev_sample.ndim == 5 else [result.prev_sample]
            prepared.pin_condition(latents[0])

            latent_stat = latents[0].detach().float()
            stat_accum.append(
                (idx, latent_stat.mean(), latent_stat.std(unbiased=False))
            )

    if stat_accum:
        means = torch.stack([m for _, m, _ in stat_accum]).cpu().tolist()
        stds = torch.stack([s for _, _, s in stat_accum]).cpu().tolist()
        stats: list[dict[str, float]] = [
            {
                "step": float(idx),
                "latent_mean": float(means[i]),
                "latent_std": float(stds[i]),
            }
            for i, (idx, _mean_t, _std_t) in enumerate(stat_accum)
        ]
    else:
        stats = []

    return latents[0], stats


@torch.inference_mode()
@functools.wraps(_run_native_denoise_loop)
def run_native_denoise_loop(*args: Any, **kwargs: Any) -> tuple[Any, list[dict[str, float]]]:
    pipeline = kwargs.get("pipeline")
    try:
        return _run_native_denoise_loop(*args, **kwargs)
    except Exception:
        flush = getattr(pipeline, "flush_runtime_offloads", None)
        if callable(flush):
            try:
                flush()
            except Exception:
                pass
        raise


def _write_mp4(path: Path, frames: torch.Tensor, fps: float = 8.0) -> bool:
    if av is None:
        return False
    if frames.ndim != 4 or int(frames.shape[1]) != 3:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count, _, height, width = frames.shape
    try:
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("libx264", rate=Fraction(str(fps)))
            stream.width = int(width)
            stream.height = int(height)
            stream.pix_fmt = "yuv420p"
            for idx in range(int(frame_count)):
                rgb = (
                    frames[idx]
                    .detach()
                    .float()
                    .clamp(0.0, 1.0)
                    .mul(255.0)
                    .to(torch.uint8)
                    .permute(1, 2, 0)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                video_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except Exception:
        return False
    return True


def _write_png_fallback(dir_path: Path, stem: str, frames: torch.Tensor) -> Path:
    if Image is None:
        raise RuntimeError("Pillow is required for PNG fallback preview writing.")
    dir_path.mkdir(parents=True, exist_ok=True)
    out_dir = dir_path / f"{stem}_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(int(frames.shape[0])):
        rgb = (
            frames[idx]
            .detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        Image.fromarray(rgb, mode="RGB").save(out_dir / f"{stem}_{idx:04d}.png")
    return out_dir


def _decode_validation_preview_frames(
    *,
    pipeline: Any,
    pred: torch.Tensor,
    scaling_factor: float,
    frame_count: int,
    height: int,
    width: int,
) -> tuple[torch.Tensor, int]:
    unscaled = pred.detach().float() / max(float(scaling_factor), 1e-8)
    supports_decode = getattr(pipeline, "supports_preview_latent_decode", None)
    if callable(supports_decode) and bool(supports_decode()):
        decode_fn = getattr(pipeline, "decode_latents", None)
        if not callable(decode_fn):
            raise RuntimeError(
                "Pipeline declares preview_latent_decode but does not expose decode_latents."
            )
        frames, decode_chunk_count = decode_fn(
            unscaled,
            frame_count=frame_count,
            height=height,
            width=width,
            chunk_size=getattr(pipeline, "model_config", None).params.vae_chunk_size
            if getattr(getattr(pipeline, "model_config", None), "params", None) is not None
            else 16,
            temporal_overlap=1,
        )
        return frames, int(decode_chunk_count)

    value = float(unscaled.detach().float().mean().item())
    frames = torch.zeros((frame_count, 3, height, width), dtype=torch.float32)
    for idx in range(frame_count):
        frames[idx].fill_((((value * 127.0) + idx * 3.0) % 255.0) / 255.0)
    return frames, max(1, (frame_count + max(1, 16) - 1) // max(1, 16))


def _resolve_preview_denoise_mode(pipeline: Any) -> str:
    if bool(pipeline.has_native_inference()):
        return "native"
    supports_validation = getattr(pipeline, "supports_validation_inference", None)
    if callable(supports_validation) and bool(supports_validation()):
        return "validation"
    raise RuntimeError(
        f"{type(pipeline).__name__} does not expose native inference assets "
        "and does not declare validation-fixture preview/inference support."
    )


def generate_preview(
    *,
    trainer,
    step: int,
    output_dir: str | Path,
    prompt: str,
    seed: int,
    sample_blocks_to_swap: int,
    training_blocks_to_swap: int,
    block_swap_mode: str,
    block_swap_backward: bool,
    sample_name: str = "preview",
    sample_cfg_scale: float = 7.5,
    sample_negative_prompt: str = "",
    sample_solver: str = "euler",
    sample_resolution: str = "smallest_bucket",
    sample_frame_count: int = 16,
    denoise_steps: int = 6,
) -> dict[str, Any]:
    pipeline = trainer.pipeline
    runtime = begin_preview_runtime(
        pipeline=pipeline,
        sample_blocks_to_swap=sample_blocks_to_swap,
        training_blocks_to_swap=training_blocks_to_swap,
        block_swap_mode=block_swap_mode,
        block_swap_backward=block_swap_backward,
    )
    decode_chunk_count = 1
    try:
        activate_preview_runtime_assets(runtime)

        uncond_prompt = (
            str(sample_negative_prompt) if str(sample_negative_prompt).strip() else ""
        )
        width, height = _parse_resolution(sample_resolution)
        frame_count = max(1, int(sample_frame_count))

        # Validation fixtures opt into the synthetic path explicitly; supported
        # model families must complete their native preview path or fail.
        preview_mode = _resolve_preview_denoise_mode(pipeline)
        use_native = preview_mode == "native"
        native_preview_error = ""
        if use_native:
            pred, denoise_stats = run_native_denoise_loop(
                pipeline=pipeline,
                prompt=prompt,
                negative_prompt=uncond_prompt,
                cfg_scale=float(sample_cfg_scale),
                seed=int(seed),
                step=int(step),
                denoise_steps=int(denoise_steps),
                scheduler=str(sample_solver),
                frame_count=frame_count,
                height=height,
                width=width,
                solver_name=str(sample_solver),
            )
        if not use_native:
            pred, denoise_stats = run_cfg_denoise_loop(
                pipeline=pipeline,
                prompt=prompt,
                negative_prompt=uncond_prompt,
                cfg_scale=float(sample_cfg_scale),
                seed=int(seed),
                step=int(step),
                denoise_steps=int(denoise_steps),
                scheduler=str(sample_solver),
            )

        out_dir = Path(output_dir) / "samples" / f"step_{step}"
        out_dir.mkdir(parents=True, exist_ok=True)
        name = str(sample_name).strip() or "preview"
        out_path = out_dir / f"{name}.pt"
        from mirai.core.inference.session import serialize_inference_latent

        torch.save(serialize_inference_latent(pred), out_path)

        # Decode latents to pixel frames. A native decode failure invalidates the
        # preview and propagates to the caller; fabricated frames are never emitted.
        if use_native:
            pipeline.load_vae(device="cuda" if torch.cuda.is_available() else "cpu")
            try:
                decoded = pipeline.decode_media_native(pred)
                frames = decoded.frames
                decode_chunk_count = 1
            finally:
                pipeline.offload_vae()
        else:
            frames, decode_chunk_count = _decode_validation_preview_frames(
                pipeline=pipeline,
                pred=pred,
                scaling_factor=runtime.scaling_factor,
                frame_count=frame_count,
                height=height,
                width=width,
            )

        video_path = out_dir / f"{name}.mp4"
        output_fps = resolve_output_fps(pipeline=pipeline, requested=None)
        if use_native and decoded.audio is not None:
            from mirai.core.inference.session import _write_decoded_video

            wrote_mp4 = _write_decoded_video(
                video_path,
                decoded,
                fps=output_fps,
            )
        else:
            wrote_mp4 = _write_mp4(video_path, frames, fps=output_fps)
        png_dir = ""
        if not wrote_mp4:
            if use_native and decoded.audio is not None:
                raise RuntimeError("Joint audio/video preview write produced no media file.")
            video_path = Path()
            png_dir = str(_write_png_fallback(out_dir, name, frames))
    finally:
        restore_preview_runtime(runtime)

    payload = {
        "sample_path": str(out_path),
        "sample_video_path": str(video_path) if str(video_path) else "",
        "sample_frames_dir": png_dir,
        "sample_blocks_to_swap": int(sample_blocks_to_swap),
        "sample_block_swap_overridden": bool(runtime.block_swap_overridden),
        "sample_cfg_scale": float(sample_cfg_scale),
        "sample_cfg_enabled": bool(float(sample_cfg_scale) > 1.0),
        "sample_solver": str(sample_solver),
        "sample_resolution": f"{int(width)}x{int(height)}",
        "sample_frame_count": int(sample_frame_count),
        "sample_adapter_merged": bool(runtime.adapter_merged),
        "sample_adapter_unmerged": bool(runtime.adapter_unmerged),
        "sample_vae_loaded": bool(runtime.vae_loaded),
        "sample_vae_unloaded": bool(runtime.vae_unloaded),
        "sample_decode_chunk_count": int(decode_chunk_count),
        "sample_vae_scaling_factor": float(runtime.scaling_factor),
        "sample_latents_unscaled": True,
        "sample_denoise_steps": int(len(denoise_stats)),
        "sample_denoise_final_mean": float(denoise_stats[-1]["latent_mean"]) if denoise_stats else 0.0,
        "sample_denoise_final_std": float(denoise_stats[-1]["latent_std"]) if denoise_stats else 0.0,
        "sample_native_used": bool(use_native),
        "sample_native_preview_error": native_preview_error,
    }
    return payload
