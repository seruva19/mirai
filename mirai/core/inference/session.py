"""Load-once, generate-many inference session.

``InferenceSession.from_config`` runs the one-time build that
``scripts/infer.py`` performs per process: register builtin components,
load the runtime config, construct the :class:`Trainer`, load an optional
checkpoint/adapter, switch to eval, set the LoRA scale, resolve the inference
mode, and place the pipeline on the compute device. ``session.generate`` then
runs a single denoise loop + latent dump + VAE decode and returns the same
payload dict ``scripts/infer.py`` prints.

Building the model once and calling ``generate`` many times amortizes the fixed
build and placement cost across multiple prompts instead of repeating setup per
generation. The numerics of a single ``generate`` call are identical
to a single ``scripts/infer.py`` run for the same seed and geometry.
"""

from __future__ import annotations

import os
import re
import sys
import shutil
import subprocess
import tempfile
import time
import wave
import math
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import Any, Sequence

from mirai.config.runtime_policy import (
    runtime_policy_summary,
    shared_inference_model_constructor,
)
from mirai.core.builtins import register_builtin_components
from mirai.core.inference.prompt_rewriter import (
    PromptRewriteRequest,
    rewrite_inference_prompts,
)
from mirai.core.inference.component_residency import (
    residency_overrides,
    resolve_inference_component_residency,
)
from mirai.core.models.native_video import (
    DecodedMedia,
    JointMediaLatents,
    JOINT_MEDIA_LATENTS_FORMAT,
    NativeVideoPipeline,
    resolve_output_fps,
)
from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.adapters import load_adapter_payload, normalize_adapter_state
from mirai.core.persistence.checkpoints import load_checkpoint
from mirai.core.training.runtime.cli import (
    emit_runtime_policy_notes,
    load_runtime_config,
)
from mirai.core.training.residency.device_placement import (
    configure_inference_refiner_weight_residency,
    configure_inference_weight_residency,
    place_pipeline_on_device,
    resolve_compute_device,
    resolve_compute_dtype,
)
from mirai.core.training.trainer import Trainer
from mirai.core.training.runtime.trainer import _prepare_forward_fn

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(f"Torch is required: {exc}")


def _sync_perf_counter() -> float:
    """Synchronize pending CUDA work before reading ``perf_counter``."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def serialize_inference_latent(value: Any) -> Any:
    """Return a weights-only-safe latent payload, preserving legacy tensors."""
    if isinstance(value, JointMediaLatents):
        return value.to_payload()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    raise TypeError(f"Unsupported inference latent type: {type(value).__name__}")


def deserialize_inference_latent(payload: Any) -> Any:
    """Restore typed latent payloads while accepting legacy tensor artifacts."""
    if isinstance(payload, torch.Tensor):
        return payload
    if isinstance(payload, dict) and payload.get("format") == JOINT_MEDIA_LATENTS_FORMAT:
        return JointMediaLatents.from_payload(payload)
    raise TypeError(f"Unsupported inference latent payload: {type(payload).__name__}")


def _write_pcm_wav(path: Path, audio: Any, sample_rate: int) -> None:
    if not isinstance(audio, torch.Tensor):
        raise TypeError("Decoded audio must be a tensor.")
    waveform = audio.detach().float().cpu()
    while waveform.ndim > 2 and waveform.shape[0] == 1:
        waveform = waveform[0]
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError(f"Decoded audio must have shape (samples,) or (channels, samples), got {tuple(waveform.shape)}.")
    if waveform.shape[0] > 8 and waveform.shape[1] <= 8:
        waveform = waveform.transpose(0, 1)
    if waveform.shape[0] > 8:
        raise ValueError(f"Decoded audio has unsupported channel count {waveform.shape[0]}.")
    pcm = (
        waveform.clamp(-1.0, 1.0)
        .mul(32767.0)
        .round()
        .to(torch.int16)
        .transpose(0, 1)
        .contiguous()
        .numpy()
    )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(waveform.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def _write_decoded_video(media_path: Path, decoded: DecodedMedia, *, fps: float) -> bool:
    from mirai.core.training.preview.preview import _write_mp4

    if decoded.audio is None:
        return bool(_write_mp4(media_path, decoded.frames, fps=float(fps)))
    if decoded.sample_rate is None or int(decoded.sample_rate) <= 0:
        raise ValueError("Decoded audio requires a positive sample_rate.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to mux decoded joint audio and video.")
    media_path.parent.mkdir(parents=True, exist_ok=True)
    video_path = media_path.with_name(f".{media_path.stem}.video.tmp.mp4")
    audio_path = media_path.with_name(f".{media_path.stem}.audio.tmp.wav")
    try:
        if not _write_mp4(video_path, decoded.frames, fps=float(fps)):
            return False
        _write_pcm_wav(audio_path, decoded.audio, int(decoded.sample_rate))
        completed = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error", "-i", str(video_path),
                "-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(media_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {completed.stderr.strip()}")
        return media_path.is_file() and media_path.stat().st_size > 0
    finally:
        video_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)


def decode_pipeline_video(
    *, pipeline, pred: Any, video_path: Path, fps: float | None = None
) -> None:
    fps = resolve_output_fps(pipeline=pipeline, requested=fps)
    try:
        pipeline.load_vae(
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        decoded = pipeline.decode_media_native(pred)
        frames = decoded.frames
        written = _write_decoded_video(video_path, decoded, fps=float(fps))
    except Exception as exc:
        raise RuntimeError(f"Native VAE decode failed: {exc}") from exc
    finally:
        offload_vae = getattr(pipeline, "offload_vae", None)
        if callable(offload_vae):
            try:
                offload_vae()
            except Exception:
                pass
    # _write_mp4 is best-effort for training previews and signals failure via
    # its return value instead of raising; here a missing file is a failure.
    if not written:
        raise RuntimeError(
            f"Video write produced no file at {video_path}: PyAV ('av') is not "
            f"installed or decoded frames have an unexpected shape "
            f"{tuple(frames.shape)} (expected (T, 3, H, W))."
        )


def decode_pipeline_media(
    *,
    pipeline,
    pred: Any,
    out_path: Path,
    task: str,
    fps: float | None = None,
) -> Path:
    """Decode one latent and write the task's native PNG or MP4 artifact."""
    from mirai.core.inference.conditioning import TEXT_TO_IMAGE

    fps = resolve_output_fps(pipeline=pipeline, requested=fps)
    task_key = str(task)
    media_path = (
        Path(out_path).with_suffix(".png")
        if task_key == TEXT_TO_IMAGE
        else Path(out_path).with_suffix(".mp4")
    )
    try:
        pipeline.load_vae(
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        decoded = pipeline.decode_media_native(pred)
        frames = decoded.frames
        if task_key == TEXT_TO_IMAGE:
            if decoded.audio is not None:
                raise ValueError("Text-to-image decode cannot emit audio.")
            if int(frames.ndim) != 4 or tuple(frames.shape[:2]) != (1, 3):
                raise ValueError(
                    "T2I decode must produce exactly one RGB frame; got "
                    f"{tuple(frames.shape)}."
                )
            from PIL import Image

            media_path.parent.mkdir(parents=True, exist_ok=True)
            rgb = (
                frames[0]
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
            Image.fromarray(rgb, mode="RGB").save(media_path)
            written = media_path.is_file()
        else:
            written = _write_decoded_video(media_path, decoded, fps=float(fps))
    except Exception as exc:
        raise RuntimeError(f"Native VAE decode failed: {exc}") from exc
    finally:
        offload_vae = getattr(pipeline, "offload_vae", None)
        if callable(offload_vae):
            try:
                offload_vae()
            except Exception:
                pass
    if not written:
        raise RuntimeError(
            f"Media write produced no file at {media_path}; decoded shape was "
            f"{tuple(frames.shape)}."
        )
    return media_path


def _probe_input_audio_stream(ffmpeg: str, source_video_path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(source_video_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"ffprobe input audio probe failed: {completed.stderr.strip()}"
            )
        return any(line.strip() == "audio" for line in completed.stdout.splitlines())

    av_error: Exception | None = None
    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        try:
            with av.open(str(source_video_path)) as container:
                return bool(container.streams.audio)
        except Exception as exc:
            av_error = exc

    completed = subprocess.run(
        [ffmpeg, "-i", str(source_video_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    stderr_lines = completed.stderr.splitlines()
    has_input = any(re.match(r"^\s*Input #0,", line) for line in stderr_lines)
    stream_lines = [line for line in stderr_lines if re.match(r"^\s*Stream #0:\d+", line)]
    if has_input and stream_lines:
        return any(
            re.match(r"^\s*Stream #0:\d+[^:]*:\s*Audio:", line) for line in stream_lines
        )
    detail = completed.stderr.strip() or (str(av_error) if av_error is not None else "unreadable media")
    raise RuntimeError(f"ffmpeg input audio probe failed: {detail}")


def _probe_video_duration_seconds(ffmpeg: str, video_path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is not None:
        for entry in ("stream=duration", "format=duration"):
            cmd = [ffprobe, "-v", "error"]
            if entry.startswith("stream="):
                cmd.extend(["-select_streams", "v:0"])
            cmd.extend(["-show_entries", entry, "-of", "csv=p=0", str(video_path)])
            completed = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode == 0:
                for line in completed.stdout.splitlines():
                    text = line.strip()
                    if not text or text.upper() == "N/A":
                        continue
                    try:
                        value = float(text)
                    except ValueError:
                        continue
                    if value > 0.0:
                        return value

    try:
        import av
    except ImportError:
        av = None
    if av is not None:
        try:
            with av.open(str(video_path)) as container:
                if container.streams.video:
                    stream = container.streams.video[0]
                    if stream.duration is not None and stream.time_base is not None:
                        value = float(stream.duration * stream.time_base)
                        if value > 0.0:
                            return value
                if container.duration is not None:
                    value = float(container.duration) / float(av.time_base)
                    if value > 0.0:
                        return value
        except Exception:
            pass

    completed = subprocess.run(
        [ffmpeg, "-i", str(video_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", completed.stderr)
    if match:
        hours, minutes, seconds = match.groups()
        value = int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)
        if value > 0.0:
            return value
    return None


def _paths_collide(first: Path, second: Path) -> bool:
    try:
        if first.exists() and second.exists():
            return os.path.samefile(first, second)
    except OSError:
        pass
    resolved_first = os.path.normcase(str(first.resolve(strict=False)))
    resolved_second = os.path.normcase(str(second.resolve(strict=False)))
    return resolved_first == resolved_second


def validate_inference_paths(
    *, inputs: Sequence[str | Path], out_path: Path, sidecars: Sequence[str | Path],
    task: str | None, writes_latent: bool = True,
) -> None:
    from mirai.core.inference.conditioning import TEXT_TO_IMAGE, normalize_inference_task

    outputs = [out_path.with_suffix(".pt")] if writes_latent else []
    if task:
        suffix = ".png" if normalize_inference_task(task) == TEXT_TO_IMAGE else ".mp4"
        outputs.append(out_path.with_suffix(suffix))
    # --out may already name the latent or decoded media itself.
    if writes_latent and out_path not in outputs:
        outputs.append(out_path)
    outputs.extend(Path(path) for path in sidecars if path)
    occupied = [Path(path) for path in inputs if path]
    for output in outputs:
        for path in occupied:
            if _paths_collide(path, output):
                raise ValueError(f"Inference path conflict between {path} and {output}.")
        occupied.append(output)


def _validate_preserve_input_audio_paths(
    *,
    source_video_path: Path,
    out_path: Path,
    task_key: str,
) -> None:
    from mirai.core.inference.conditioning import TEXT_TO_IMAGE

    derived_media_path = (
        out_path.with_suffix(".png")
        if task_key == TEXT_TO_IMAGE
        else out_path.with_suffix(".mp4")
    )
    candidates = (
        out_path,
        out_path.with_suffix(".pt"),
        derived_media_path,
    )
    for target in candidates:
        if _paths_collide(source_video_path, target):
            raise ValueError(
                "inference.preserve_input_audio=true cannot overwrite the source input_video "
                f"({source_video_path}) via output path {target}; choose a distinct output path."
            )


def _remux_input_audio(video_path: Path, source_video_path: Path) -> bool:
    video_path = Path(video_path)
    source_video_path = Path(source_video_path)
    if _paths_collide(video_path, source_video_path):
        raise ValueError(
            "Cannot remux input audio in place when generated video path and source input_video "
            f"resolve to the same file ({source_video_path})."
        )
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required when inference.preserve_input_audio=true.")
    if not _probe_input_audio_stream(ffmpeg, source_video_path):
        return False
    video_duration = _probe_video_duration_seconds(ffmpeg, video_path)

    tmp_handle = tempfile.NamedTemporaryFile(
        dir=str(video_path.parent),
        prefix=f".{video_path.stem}.audioremux.",
        suffix=video_path.suffix,
        delete=False,
    )
    tmp_path = Path(tmp_handle.name)
    tmp_handle.close()
    try:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-i", str(source_video_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "copy",
        ]
        if video_duration is not None:
            cmd.extend(["-t", f"{video_duration:.6f}"])
        cmd.append(str(tmp_path))
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"ffmpeg input audio remux failed: {completed.stderr.strip()}"
            )
        os.replace(tmp_path, video_path)
        return True
    finally:
        tmp_path.unlink(missing_ok=True)


def resolve_inference_mode(pipeline) -> str:
    if bool(pipeline.has_native_inference()):
        return "native"
    supports_validation = getattr(pipeline, "supports_validation_inference", None)
    if callable(supports_validation) and bool(supports_validation()):
        return "validation"
    raise RuntimeError(
        f"{type(pipeline).__name__} does not expose native inference or an "
        "explicit validation-fixture inference contract."
    )


def _release_paged_on_failure(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            if getattr(self, "_paged_arena_bytes", 0):
                self._base_placement_dirty = True
                self.pipeline.release_inference_paged_experts()
            raise

    return run


def _close_packed_streams(pipeline) -> None:
    close = getattr(pipeline, "close_packed_streams", None)
    if callable(close):
        close()


class InferenceSession:
    """A built-once pipeline that can service many ``generate`` calls.

    Construct via :meth:`from_config`; do not instantiate directly.
    """

    def __init__(
        self,
        *,
        trainer: Trainer,
        cfg: Any,
        runtime_policy_notes: list,
        inference_mode: str,
        checkpoint: str,
        adapter: str,
        lora_scale: float,
        effective_scale: float,
        lora_format: str,
        merge: bool,
        compile_mode: str = "",
        forward_fn: Any = None,
        compile_enabled: bool = False,
        compile_warning: str = "",
        place_on_device: bool = True,
        place_fn: Any = None,
        compute_device: Any = None,
        compute_dtype: Any = None,
        residency_strategy: str = "disabled",
    ) -> None:
        self.trainer = trainer
        self.pipeline = trainer.pipeline
        self.cfg = cfg
        self.runtime_policy_notes = runtime_policy_notes
        self.inference_mode = inference_mode
        self.use_native = inference_mode == "native"
        self.checkpoint = checkpoint
        self.adapter = adapter
        self.lora_scale = lora_scale
        self.effective_scale = effective_scale
        self.lora_format = lora_format
        self.merge = merge
        # Default-off compilation leaves the direct forward path unchanged.
        self.compile_mode = str(compile_mode or "")
        self.compile_enabled = bool(compile_enabled)
        self.compile_warning = str(compile_warning or "")
        self._forward_fn = forward_fn
        self._resident_text_encoder = False
        self._resident_vae = False
        self._place_on_device = bool(place_on_device)
        self._place_fn = place_fn
        self._compute_device = compute_device
        self._compute_dtype = compute_dtype
        self._residency_strategy = str(residency_strategy)
        self._base_placement_dirty = False
        self._paged_arena_bytes = 0
        self._paged_residency_bytes = 0
        self._stage_text_encoder_before_denoiser = False
        self._stage_vae_after_denoiser = False
        # Armed by from_config only when inference.expert_feature_cache is on;
        # None means no cache object exists anywhere in the run.
        self._expert_feature_cache: Any = None

    # -- construction -------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config_path: str,
        *,
        checkpoint: str = "",
        adapter: str = "",
        lora_format: str = "auto",
        lora_scale: float = 1.0,
        merge: bool = False,
        place_on_device: bool = True,
        keep_text_encoder_resident: bool | None = None,
        keep_vae_resident: bool | None = None,
        compile_mode: str = "",
        validate_paths: Callable[[Any], None] | None = None,
        place_fn=None,
        device_fn=None,
        dtype_fn=None,
    ) -> "InferenceSession":
        """Perform the one-time build ``scripts/infer.py`` does per process.

        ``place_fn`` / ``device_fn`` / ``dtype_fn`` default to the shared
        ``device_placement`` helpers; ``scripts/infer.py`` passes its own
        module-level references. ``place_on_device=False`` supports latent decode,
        where the VAE owns device placement.

        ``compile_mode`` is the opt-in ``torch.compile`` inference seam:
        ``""`` (default) leaves the denoise loop calling ``pipeline.forward``
        directly; ``"default"`` /
        ``"reduce-overhead"`` / ``"max-autotune"`` resolve a compiled forward
        ONCE on the session (``dynamic=False``). ``reduce-overhead`` lets
        torch.compile apply CUDA graphs per-region where safe. Any compile
        construction failure returns the eager callable and records one warning.
        """
        _place_fn = place_fn or place_pipeline_on_device
        _device_fn = device_fn or resolve_compute_device
        _dtype_fn = dtype_fn or resolve_compute_dtype

        adapter_path = str(adapter or "").strip()
        register_builtin_components()
        overrides = residency_overrides(keep_text_encoder_resident, keep_vae_resident)
        cfg, runtime_policy_notes = load_runtime_config(
            config_path, entrypoint="infer", **({"inference_overrides": overrides} if overrides else {})
        )
        component_residency = resolve_inference_component_residency(
            config_text_encoder=cfg.inference.keep_text_encoder_resident,
            config_vae=cfg.inference.keep_vae_resident,
            text_encoder_override=keep_text_encoder_resident,
            vae_override=keep_vae_resident,
        )
        component_residency.validate(
            stage_text_encoder=cfg.inference.stage_text_encoder_before_denoiser,
            stage_vae=cfg.inference.stage_vae_after_denoiser,
        )
        if validate_paths is not None:
            validate_paths(cfg)
        emit_runtime_policy_notes(runtime_policy_notes)
        paged = cfg.memory.unified_paged_vram_pool
        paged_direct_fp4 = cfg.memory.unified_paged_vram_direct_fp4
        paged_arena_bytes = paged_residency_bytes = 0
        if paged:
            arena_value = cfg.memory.unified_paged_vram_pool_gib * 1024**3
            if not math.isfinite(arena_value):
                raise ValueError("Paged expert arena byte budget must be finite.")
            paged_arena_bytes = paged_residency_bytes = int(arena_value)
            if not place_on_device or str(compile_mode or "").strip() or cfg.training.compile:
                raise ValueError("Paged expert inference requires device placement and eager execution.")
            base_residency_strategy = str(cfg.memory.weight_residency_strategy).lower()
            refiner_only_transport = (
                base_residency_strategy != "disabled"
                and int(cfg.inference.refiner_blocks_to_swap) > 0
                and not cfg.training.blocks_to_swap
                and not cfg.inference.blocks_to_swap
            )
            if ((base_residency_strategy != "disabled" and not refiner_only_transport)
                    or cfg.training.blocks_to_swap or cfg.inference.blocks_to_swap
                    or cfg.memory.expert_device_cache_gib > 0):
                raise ValueError("Paged expert inference is incompatible with base weight residency policies.")
            if (str(cfg.inference.expert_feature_cache) != "off"
                    or cfg.inference.temporal_expert_feature_cache
                    or cfg.inference.learned_expert_prefetch
                    or cfg.inference.spec_prefetch_artifact_path
                    or cfg.inference.cecar_predictor_path
                    or cfg.inference.expert_miss_surrogate_path
                    or str(cfg.inference.expert_folding_mode) != "off"
                    or cfg.inference.esea_schedule_path or cfg.inference.allot_plan_path
                    or float(cfg.inference.rhymeflow_keyframe_density) != 1.0):
                raise ValueError("Paged expert inference does not support competing expert policies or RhymeFlow.")
            limit = float(cfg.memory.device_residency_budget_gib)
            if not math.isfinite(limit) or limit < 0:
                raise ValueError("memory.device_residency_budget_gib must be finite and non-negative.")
            if limit > 0:
                residency_value = limit * 1024**3
                if not math.isfinite(residency_value):
                    raise ValueError("Paged expert residency byte budget must be finite.")
                paged_residency_bytes = int(residency_value)
            if paged_arena_bytes <= 0 or paged_residency_bytes <= 0:
                raise ValueError("Paged expert inference requires positive byte budgets.")
            paged_device = torch.device(_device_fn())
            paged_dtype = _dtype_fn(cfg)
            if (paged_device.type != "cuda" or not torch.cuda.is_available()
                    or paged_dtype not in (torch.float16, torch.bfloat16)):
                raise ValueError("Paged expert inference requires CUDA with float16 or bfloat16 compute.")
            if paged_device.index is None:
                paged_device = torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.get_device_capability(paged_device)[0] < 8:
                raise ValueError("Paged expert inference requires CUDA SM80 or newer.")
        trainer_cfg = replace(
            cfg,
            memory=replace(
                cfg.memory,
                unified_paged_vram_pool=False,
                unified_paged_vram_direct_fp4=False,
                device_residency_budget_gib=0.0,
            ),
        ) if paged else cfg
        # Apply explicit inference residency before the trainer validates packed prefixes.
        if cfg.memory.stream_disk_keep_blocks_resident or (
            cfg.inference.blocks_to_swap and cfg.memory.packed_vram_resident_layers
        ):
            trainer_cfg = replace(
                trainer_cfg,
                training=replace(
                    trainer_cfg.training,
                    blocks_to_swap=cfg.inference.blocks_to_swap,
                    block_swap_mode=cfg.inference.block_swap_mode,
                ),
            )
        with shared_inference_model_constructor(entrypoint="infer"):
            trainer = Trainer(trainer_cfg)

        session = None
        paged_started = False
        try:
            configure_vae_tiling = getattr(trainer.pipeline, "configure_vae_tiling", None)
            if bool(cfg.inference.vae_tiling):
                if not callable(configure_vae_tiling):
                    raise ValueError(
                        f"model.type='{cfg.model.type}' does not implement inference VAE tiling."
                    )
                configure_vae_tiling(
                    enabled=True,
                    tile_size=int(cfg.inference.vae_tile_size),
                    tile_stride=int(cfg.inference.vae_tile_stride),
                )

            if checkpoint:
                ckpt = load_checkpoint(checkpoint)
                trainer.load_state_dict(ckpt.get("trainer_state", {}))
            if adapter_path:
                adapter_payload = load_adapter_payload(adapter_path)
                normalize_native = getattr(trainer.pipeline, "normalize_adapter_payload", None)
                adapter_state = (
                    normalize_native(adapter_payload, lora_format=lora_format)
                    if callable(normalize_native)
                    else None
                )
                if adapter_state is None:
                    adapter_state = normalize_adapter_state(adapter_payload, lora_format=lora_format)
                trainer.pipeline.validate_adapter_payload(adapter_state)
                trainer.pipeline.load_adapter_state(adapter_state)
            trainer.pipeline.eval()
            trainer.pipeline.set_lora_scale(lora_scale)
            merge_applied = False
            if merge:
                if not bool(trainer.pipeline.supports_adapter_merge_unmerge()):
                    raise RuntimeError(
                        f"{type(trainer.pipeline).__name__} does not support adapter "
                        "merge/unmerge; --merge cannot be honored."
                    )
                merge_applied = bool(trainer.pipeline.merge_adapter())
                if not merge_applied:
                    raise RuntimeError("Adapter merge was requested but did not complete.")
            effective_scale = 1.0 if merge_applied else lora_scale

            if isinstance(trainer.pipeline, NativeVideoPipeline):
                trainer.pipeline.prepare_inference_runtime()

            if getattr(cfg.inference, "flashinfer_dit_ops", False):
                if not isinstance(trainer.pipeline, NativeVideoPipeline):
                    raise ValueError("FlashInfer DiT operations require a supported native video pipeline.")
                trainer.pipeline.configure_flashinfer_dit_ops()

            if cfg.inference.sparse_attention_mode != "dense":
                if str(compile_mode or "").strip():
                    raise ValueError("Sparse attention is incompatible with --compile-mode.")
                if cfg.inference.sparse_attention_mode == "basa":
                    from mirai.core.models.basa_attention import BasaPolicy

                    policy = BasaPolicy(mode="basa", layout=cfg.inference.sparse_attention_layout,
                                        window=cfg.inference.sparse_attention_window,
                                        window_1d=cfg.inference.sparse_attention_window_1d)
                else:
                    from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy

                    policy = BlockSparsePolicy(cfg.inference.sparse_attention_mode,
                                               cfg.inference.sparse_attention_density,
                                               cfg.inference.sparse_attention_selector,
                                               cfg.inference.sparse_attention_west_prior_path,
                                               cfg.inference.bsa_execution_planner,
                                               cfg.inference.bsa_execution_profile_path,
                                               hva_anchor_backend=cfg.inference.hva_anchor_backend,
                                               spade_mass_target=cfg.inference.spade_mass_target)
                trainer.pipeline.configure_sparse_attention(policy)

            if getattr(cfg.inference, "sparse_cache_coupling", "off") != "off":
                if not getattr(trainer.pipeline, "supports_sparse_cache_coupling", False):
                    raise ValueError(f"{type(trainer.pipeline).__name__} does not support sparse-cache coupling.")
                if str(compile_mode or "").strip():
                    raise ValueError("Sparse-cache coupling is incompatible with --compile-mode.")

            inference_mode = resolve_inference_mode(trainer.pipeline)
            compute_device = paged_device if paged else _device_fn()
            compute_dtype = paged_dtype if paged else _dtype_fn(cfg)
            stage_text_encoder = bool(
                cfg.inference.stage_text_encoder_before_denoiser
            )
            if stage_text_encoder and str(compile_mode or "").strip():
                raise ValueError(
                    "inference.stage_text_encoder_before_denoiser=true is currently "
                    "incompatible with --compile-mode."
                )
            stage_vae_after_denoiser = bool(
                cfg.inference.stage_vae_after_denoiser
            )
            if stage_vae_after_denoiser and inference_mode != "native":
                raise ValueError(
                    "inference.stage_vae_after_denoiser=true requires a native pipeline."
                )
            if stage_vae_after_denoiser and str(compile_mode or "").strip():
                raise ValueError(
                    "inference.stage_vae_after_denoiser=true is incompatible "
                    "with --compile-mode."
                )
            # Weight residency is a property of the run, not of the trainer that
            # built the pipeline: the trainer resolves it from the training keys,
            # which an inference config leaves at their defaults. Opting in through
            # inference.blocks_to_swap re-arms the same residency owner for a
            # no-grad forward; without the opt-in nothing is reconfigured and the
            # trainer-resolved strategy stands.
            inference_residency_strategy = configure_inference_weight_residency(
                trainer.pipeline,
                config=cfg,
            )
            refiner_residency_configured = configure_inference_refiner_weight_residency(
                trainer.pipeline,
                config=cfg,
            )
            residency_strategy = (
                inference_residency_strategy
                if inference_residency_strategy is not None
                else (
                    "disabled"
                    if refiner_residency_configured
                    else str(getattr(trainer, "weight_residency_strategy", "disabled"))
                )
            )
            if paged:
                paged_started = True
                trainer.pipeline.prepare_inference_paged_experts(
                    device=compute_device,
                    arena_bytes=paged_arena_bytes,
                    residency_bytes=paged_residency_bytes,
                    **({"direct_fp4": True} if paged_direct_fp4 else {}),
                )
            if place_on_device and not stage_text_encoder:
                # Same placement contract as training: without it the denoiser
                # stays in host RAM and the denoise loop silently runs on CPU.
                # CPU-only hosts keep the pre-placement fp32 semantics.
                if compute_device.type == "cuda":
                    _place_fn(
                        trainer.pipeline,
                        device=compute_device,
                        dtype=compute_dtype,
                        residency_strategy=residency_strategy,
                    )

            # Resolve the compiled forward once after placement so torch.compile
            # traces the on-device module. When disabled, forward_fn stays None.
            # A construction failure yields a
            # single warning and falls back to eager (forward_fn None).
            forward_fn = None
            compile_enabled = False
            compile_warning = ""
            requested_mode = str(compile_mode or "").strip()
            if isinstance(trainer.pipeline, NativeVideoPipeline):
                trainer.pipeline.validate_inference_compile(enabled=bool(requested_mode))
            if requested_mode:
                # Belt-and-suspenders over the construction-level try/except below:
                # make torch.compile fall back to eager per-region on ANY runtime
                # backend/graph-break failure (e.g. no C++ toolchain on a CPU host,
                # or a D2H sync that can't be captured) instead of crashing the run.
                try:  # pragma: no cover - depends on torch build
                    import torch._dynamo as _dynamo

                    _dynamo.config.suppress_errors = True
                except Exception:
                    pass
                resolved_fn, compile_enabled, compile_warning = _prepare_forward_fn(
                    pipeline=trainer.pipeline,
                    compile_requested=True,
                    compile_mode=requested_mode,
                    dynamic=False,
                )
                forward_fn = resolved_fn if compile_enabled else None
                if compile_warning:
                    print(f"[warning] {compile_warning}", file=sys.stderr)

            session = cls(
                trainer=trainer,
                cfg=cfg,
                runtime_policy_notes=runtime_policy_notes,
                inference_mode=inference_mode,
                checkpoint=str(checkpoint) if checkpoint else "",
                adapter=adapter_path,
                lora_scale=lora_scale,
                effective_scale=effective_scale,
                lora_format=lora_format,
                merge=merge_applied,
                compile_mode=requested_mode,
                forward_fn=forward_fn,
                compile_enabled=compile_enabled,
                compile_warning=compile_warning,
                place_on_device=place_on_device,
                place_fn=_place_fn,
                compute_device=compute_device,
                compute_dtype=compute_dtype,
                residency_strategy=residency_strategy,
            )
            session._paged_arena_bytes = paged_arena_bytes if paged else 0
            session._paged_residency_bytes = paged_residency_bytes if paged else 0
            session._paged_direct_fp4 = bool(paged and paged_direct_fp4)
            session._stage_text_encoder_before_denoiser = stage_text_encoder
            session._stage_vae_after_denoiser = stage_vae_after_denoiser
            session._base_placement_dirty = bool(stage_text_encoder and place_on_device)
            trainer.pipeline.set_text_encoder_weight_quantization(
                str(cfg.inference.text_encoder_weight_quantization)
            )
            session._arm_expert_feature_cache()
            session._arm_moe_token_chunking()
            if component_residency.text_encoder:
                session._make_text_encoder_resident()
            if component_residency.vae:
                session._make_vae_resident()
            return session
        except BaseException:
            if session is not None:
                session.close()
            else:
                try:
                    if paged_started:
                        trainer.pipeline.release_inference_paged_experts()
                finally:
                    _close_packed_streams(trainer.pipeline)
            raise

    # -- expert-branch feature cache ----------------------------------------
    @contextmanager
    def _feature_cache_trajectory(self):
        cache = self._expert_feature_cache
        snapshot = {}
        try:
            yield snapshot
            if cache is not None:
                snapshot.update(cache.telemetry.snapshot())
        finally:
            if cache is not None:
                cache.reset()

    def _arm_expert_feature_cache(self) -> None:
        """Build and attach the cross-timestep branch cache when configured.

        Nothing is imported or constructed while
        ``inference.expert_feature_cache='off'``, so the default run holds no
        cache object and the MoE seam is the one the memory policy resolved.
        """
        inference_cfg = self.cfg.inference
        if str(getattr(inference_cfg, "expert_feature_cache", "off")) == "off":
            return
        from mirai.core.moe.runtime.expert_feature_cache import (
            ExpertFeatureCache,
            ExpertFeatureCachePolicy,
        )

        cache = ExpertFeatureCache(
            ExpertFeatureCachePolicy(
                mode=str(inference_cfg.expert_feature_cache),
                drift_threshold=float(
                    inference_cfg.expert_feature_cache_drift_threshold
                ),
                max_reuse_span=int(
                    inference_cfg.expert_feature_cache_max_reuse_span
                ),
                slots=int(inference_cfg.expert_feature_cache_slots),
            )
        )
        self.pipeline.configure_expert_feature_cache(cache)
        self._expert_feature_cache = cache

    def _arm_moe_token_chunking(self) -> None:
        """Bound inference-time routed-expert workspace when configured."""

        size = int(getattr(self.cfg.inference, "moe_token_chunk_size", 0))
        if size <= 0:
            return
        from mirai.core.moe.runtime.token_chunking import MoETokenChunkPolicy

        self.pipeline.configure_moe_token_chunking(
            MoETokenChunkPolicy(token_chunk_size=size)
        )

    # -- resident-weight seams ---------------------------------------------
    # These opt-in flags leave the pipeline unchanged when disabled. When
    # enabled, the load/offload hooks are replaced so the text encoder or VAE remains
    # on the compute device across generate() calls. close() restores the hooks
    # and offloads the resident modules.
    def _make_text_encoder_resident(self) -> None:
        if self._resident_text_encoder:
            return
        self.pipeline.load_text_encoder(device=str(self._compute_device))
        self._orig_load_text_encoder = self.pipeline.load_text_encoder
        self._orig_offload_text_encoder = self.pipeline.offload_text_encoder
        self.pipeline.load_text_encoder = lambda *, device=None: None
        self.pipeline.offload_text_encoder = lambda: None
        self._resident_text_encoder = True

    def _make_vae_resident(self) -> None:
        if self._resident_vae:
            return
        self._orig_offload_vae = self.pipeline.offload_vae
        self.pipeline.offload_vae = lambda: None
        self._resident_vae = True

    def close(self) -> None:
        """Release runtime resources, including persistent packed readers."""
        try:
            self._offload_modules()
        finally:
            try:
                if isinstance(self.pipeline, NativeVideoPipeline):
                    self.pipeline.release_inference_runtime()
            finally:
                _close_packed_streams(self.pipeline)

    def _offload_modules(self) -> None:
        if getattr(self, "_paged_arena_bytes", 0):
            self.pipeline.release_inference_paged_experts()
            self._base_placement_dirty = True
        if getattr(self, "_residency_strategy", "disabled") not in {"", "disabled"}:
            release_base = getattr(self.pipeline, "release_base_transformer", None)
            if callable(release_base):
                try:
                    release_base()
                except Exception:
                    pass
                self._base_placement_dirty = True
            else:
                flush = getattr(self.pipeline, "flush_runtime_offloads", None)
                if callable(flush):
                    try:
                        flush()
                    except Exception:
                        pass
        if self._resident_text_encoder:
            try:
                self._release_text_encoder()
            except Exception:
                pass
        if self._resident_vae:
            try:
                self._release_vae()
            except Exception:
                pass

    def _release_text_encoder(self) -> None:
        del self.pipeline.load_text_encoder
        del self.pipeline.offload_text_encoder
        self._resident_text_encoder = False
        self.pipeline.offload_text_encoder()

    def _release_vae(self) -> None:
        del self.pipeline.offload_vae
        self._resident_vae = False
        self.pipeline.offload_vae()

    def _ensure_base_placement(self) -> None:
        """Restore the base transformer after an on-demand refiner released it."""

        if not self._base_placement_dirty:
            return
        if (
            self._place_on_device
            and self._place_fn is not None
            and getattr(self._compute_device, "type", "cpu") == "cuda"
        ):
            try:
                if getattr(self, "_paged_arena_bytes", 0):
                    self.pipeline.prepare_inference_paged_experts(
                        device=self._compute_device,
                        arena_bytes=self._paged_arena_bytes,
                        residency_bytes=self._paged_residency_bytes,
                        **(
                            {"direct_fp4": True}
                            if getattr(self, "_paged_direct_fp4", False)
                            else {}
                        ),
                    )
                self._place_fn(
                    self.pipeline,
                    device=self._compute_device,
                    dtype=self._compute_dtype,
                    residency_strategy=self._residency_strategy,
                )
            except BaseException:
                if getattr(self, "_paged_arena_bytes", 0):
                    self.pipeline.release_inference_paged_experts()
                raise
        self._base_placement_dirty = False

    # -- refiner pre-flight ------------------------------------------------
    def _validate_refine_request(
        self, refine: dict, *, frames: int, height: int, width: int
    ) -> dict:
        """Fail fast on an unusable --refine request before the base denoise.

        Rejects invalid requests before a base denoise run is started, and
        returns the request the family resolved, so the run reports the values
        that drove it rather than the values that were typed.
        """
        if str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense":
            raise ValueError("Sparse attention does not support a separate refiner.")
        resolved = self.pipeline.validate_refinement_request(
            refine, frames=int(frames), height=int(height), width=int(width)
        )
        if not isinstance(resolved, dict):
            raise RuntimeError(
                f"{type(self.pipeline).__name__}.validate_refinement_request must "
                "return the resolved refinement request."
            )
        return resolved

    def __enter__(self) -> "InferenceSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- generation ---------------------------------------------------------
    @contextmanager
    def _stage_media_conditioning(self, timings: dict | None):
        start = _sync_perf_counter() if timings is not None else 0.0
        self._base_placement_dirty = True
        self.pipeline.release_base_transformer()
        yield
        self._ensure_base_placement()
        if self._residency_strategy not in {"", "disabled"}:
            self.pipeline.flush_runtime_offloads()
        if timings is not None:
            timings["conditioning_s"] = _sync_perf_counter() - start

    @_release_paged_on_failure
    def generate(
        self,
        *,
        prompt: str,
        out_path,
        negative_prompt: str | None = None,
        seed: int = 42,
        steps: int = 20,
        cfg_scale: float = 5.0,
        frames: int = 17,
        height: int = 480,
        width: int = 832,
        fps: float | None = None,
        scheduler: str = "euler",
        decode_latent: str = "",
        allow_latent_output_only: bool = False,
        timings: dict | None = None,
        refine: dict | None = None,
        prompt_rewriter: str | None = None,
        cfg_mode: str | None = None,
        task: str | None = None,
        input_image: Any | None = None,
        input_video: Any | None = None,
        input_audio: Any | None = None,
        reference_images: Sequence[Any] | None = None,
        denoising_strength: float | None = None,
        preserve_input_audio: bool | None = None,
        keep_text_encoder_resident: bool | None = None,
        keep_vae_resident: bool | None = None,
    ) -> dict:
        """Run one denoise + decode and return the ``scripts/infer.py`` payload.

        This is the per-run body of ``scripts/infer.py`` (denoise loop, latent
        dump, VAE decode, file write, payload assembly), unchanged except that
        the model build/placement it shared has already happened in
        :meth:`from_config`.

        ``refine=None`` leaves the base payload and behavior unchanged. When a
        dict of refiner parameters is supplied, the model family resolves it
        against its own released refinement profile — an entry left ``None``
        means "the family decides" — and then hands the base final latent to its
        on-demand refiner before the standard VAE decode. Which parameters are
        meaningful, and what the stage does with them, is family-owned; the base
        transformer is released off the compute device before the refiner is
        loaded (VRAM realism).
        """
        mem_cfg = getattr(self.cfg, "memory", None)
        for flag in ("packed_stream_readv_slot_bank", "packed_stream_native_victim_select"):
            if not getattr(mem_cfg, flag, False):
                continue
            if str(getattr(mem_cfg, "packed_stream_backend", "")).strip().lower() != "io_uring":
                raise ValueError(f"memory.{flag} requires the io_uring backend.")
            if not getattr(self.pipeline, "supports_packed_stream_ring_options", False):
                raise NotImplementedError(f"This pipeline does not support memory.{flag}.")
        residency = resolve_inference_component_residency(
            config_text_encoder=getattr(self.cfg.inference, "keep_text_encoder_resident", False),
            config_vae=getattr(self.cfg.inference, "keep_vae_resident", False),
            text_encoder_override=keep_text_encoder_resident,
            vae_override=keep_vae_resident,
        )
        residency.validate(
            stage_text_encoder=getattr(self, "_stage_text_encoder_before_denoiser", False),
            stage_vae=getattr(self, "_stage_vae_after_denoiser", False),
        )
        if not residency.text_encoder and getattr(self, "_resident_text_encoder", False):
            self._release_text_encoder()
        if not residency.vae and getattr(self, "_resident_vae", False):
            self._release_vae()
        if residency.text_encoder:
            self._make_text_encoder_resident()
        if residency.vae:
            self._make_vae_resident()
        output_fps = resolve_output_fps(pipeline=self.pipeline, requested=fps)
        from mirai.core.inference.cfg_schedule import CfgSchedule
        from mirai.core.inference.diffusion_cache import build_prediction_cache

        cfg_schedule = CfgSchedule(
            tuple(getattr(self.cfg.inference, "cfg_interval", (0.0, 1.0))),
            getattr(self.cfg.inference, "uncond_reuse_stride", 1),
        )
        schedule_kwargs = {"cfg_schedule": cfg_schedule} if cfg_schedule.enabled else {}
        rhymeflow_density = float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0))
        rhymeflow_threshold = getattr(self.cfg.inference, "rhymeflow_similarity_threshold", None)
        rhymeflow_budget_gib = float(getattr(self.cfg.inference, "rhymeflow_cache_budget_gib", 24.0))
        if rhymeflow_threshold is not None:
            from mirai.core.inference.rhymeflow_scheduler import validate_similarity_threshold
            validate_similarity_threshold(rhymeflow_threshold, density=rhymeflow_density)
        if rhymeflow_density != 1.0:
            if not self.use_native:
                raise ValueError("RhymeFlow requires a native selected-frame evaluator.")
            schedule_kwargs["rhymeflow_keyframe_density"] = rhymeflow_density
            if rhymeflow_threshold is not None:
                schedule_kwargs["rhymeflow_similarity_threshold"] = float(rhymeflow_threshold)
            if rhymeflow_budget_gib != 24.0:
                schedule_kwargs["rhymeflow_cache_budget_bytes"] = max(1, int(round(rhymeflow_budget_gib * (1024**3))))
        decode_latent_path = str(decode_latent or "").strip()
        diffusion_cache = None
        cache_threshold = getattr(self.cfg.inference, "diffusion_cache_threshold", 0.0)
        if cache_threshold and not decode_latent_path:
            if not self.use_native:
                raise ValueError("Diffusion caching requires native inference.")
            if cfg_schedule.enabled or self._expert_feature_cache is not None:
                raise ValueError("Diffusion caching requires default CFG scheduling and expert-feature caching off.")
            diffusion_cache = build_prediction_cache(self.cfg.inference, steps)
            schedule_kwargs["diffusion_cache"] = diffusion_cache
        coupling_mode = getattr(self.cfg.inference, "sparse_cache_coupling", "off")
        if coupling_mode != "off" and not decode_latent_path:
            if refine is not None:
                raise ValueError("Sparse-cache coupling does not support a separate refiner.")
            if not self.use_native or cfg_schedule.enabled or self._expert_feature_cache is not None:
                raise ValueError("Sparse-cache coupling requires native inference, default CFG scheduling, and expert caching off.")
            from mirai.core.inference.sparse_cache_coupling import SparseCacheCoupling, SparseCachePolicy

            policy = SparseCachePolicy(
                mode=coupling_mode,
                mass=self.cfg.inference.sparse_cache_mass,
                block_size=self.cfg.inference.sparse_cache_block_size,
                max_age=self.cfg.inference.sparse_cache_max_age,
                drift_threshold=self.cfg.inference.sparse_cache_drift_threshold,
                residual_decay=self.cfg.inference.sparse_cache_residual_decay,
            )
            schedule_kwargs["sparse_cache_coupling"] = SparseCacheCoupling(policy)
        discard_refiner_context = getattr(
            self.pipeline, "discard_refiner_context", None
        )
        if callable(discard_refiner_context):
            discard_refiner_context()
        if not decode_latent_path and not getattr(
            self, "_stage_text_encoder_before_denoiser", False
        ):
            self._ensure_base_placement()
            if self._residency_strategy not in {"", "disabled"}:
                # A swapped run has no training step boundary, so the residency
                # owner would otherwise carry one run's transfer log into the
                # next call of a batched session.
                self.pipeline.flush_runtime_offloads()
        from mirai.core.inference.conditioning import (
            TEXT_TO_IMAGE,
            TEXT_TO_VIDEO,
            VIDEO_TO_VIDEO,
            InferenceConditioningRequest,
            normalize_inference_task,
        )

        task_key = normalize_inference_task(
            task if task is not None else self.cfg.inference.task
        )
        effective_preserve_input_audio = (
            bool(getattr(self.cfg.inference, "preserve_input_audio", False))
            if preserve_input_audio is None
            else bool(preserve_input_audio)
        )
        effective_frames = 1 if task_key == TEXT_TO_IMAGE else int(frames)
        validate_recipe = getattr(self.pipeline, "validate_inference_recipe", None)
        if callable(validate_recipe) and not decode_latent_path:
            validate_recipe(
                scheduler=str(scheduler),
                steps=int(steps),
                cfg_scale=float(cfg_scale),
                task=task_key,
            )
        strength = float(
            denoising_strength
            if denoising_strength is not None
            else self.cfg.inference.denoising_strength
        )
        rewriter_name = str(
            prompt_rewriter
            if prompt_rewriter is not None
            else self.cfg.inference.prompt_rewriter
        ).strip().lower() or "none"
        provider = get_model_family_provider(str(self.cfg.model.type))
        if provider is None:
            raise ValueError(
                f"No model-family provider registered for '{self.cfg.model.type}'."
            )
        provider.validate_inference_prompt_rewriter(rewriter_name)
        if not provider.supports_inference_task(task_key):
            supported = ", ".join(provider.inference_tasks)
            raise ValueError(
                f"Model family '{provider.model_type}' does not support inference "
                f"task '{task_key}'; supported: {supported}."
            )
        raw_reference_images = (
            getattr(self.cfg.inference, "reference_images", ())
            if reference_images is None
            else reference_images
        )
        if not isinstance(raw_reference_images, Sequence) or isinstance(
            raw_reference_images, (str, bytes, bytearray)
        ):
            raise ValueError("reference_images must be an ordered sequence of entries.")
        resolved_reference_images = tuple(raw_reference_images)
        for item in resolved_reference_images:
            if item is None or (
                isinstance(item, (str, bytes)) and not item.strip()
            ):
                raise ValueError("reference_images entries must be non-empty.")
        max_reference_images = int(getattr(provider, "max_reference_images", 0))
        if len(resolved_reference_images) > max_reference_images:
            raise ValueError(
                f"Model family '{provider.model_type}' accepts at most "
                f"{max_reference_images} reference images; got "
                f"{len(resolved_reference_images)}."
            )
        cfg_mode_key = str(
            cfg_mode if cfg_mode is not None else self.cfg.inference.cfg_mode
        ).strip().lower() or "sequential"
        temporal_requested = (
            bool(getattr(self.cfg.inference, "temporal_expert_feature_cache", False))
            or bool(str(getattr(self.cfg.inference, "expert_miss_surrogate_path", "") or "").strip())
            or str(getattr(self.cfg.inference, "expert_folding_mode", "off")).strip().lower() != "off"
            or str(getattr(getattr(self.cfg, "memory", None), "expert_device_cache_policy", "lru"))
            .strip().lower() in {"oled_temporal", "mira_hot_stage"}
        ) and not decode_latent_path
        if temporal_requested:
            if (not self.use_native or cfg_mode_key != "sequential" or cfg_schedule.enabled
                    or diffusion_cache is not None or coupling_mode != "off"
                    or self._expert_feature_cache is not None or self._forward_fn is not None
                    or refine is not None or task_key != TEXT_TO_VIDEO
                    or self._compute_dtype != torch.bfloat16
                    or self._residency_strategy not in {"", "disabled"}
                    or getattr(self.pipeline, "high_noise_model", None) is not None
                    or getattr(self.pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
                    or not callable(getattr(self.pipeline, "temporal_expert_execution", None))):
                raise ValueError("Temporal expert execution requires BF16 eager native text-to-video inference with sequential unscheduled CFG and competing caches off.")
        if bool(getattr(self.cfg.inference, "learned_expert_prefetch", False)) and (
            not temporal_requested or decode_latent_path
            or str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
            or str(getattr(self.cfg.inference, "esea_schedule_path", "") or "").strip()
            or str(getattr(self.cfg.inference, "allot_plan_path", "") or "").strip()
            or float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0)) != 1.0
            or int(getattr(self.cfg.inference, "moe_token_chunk_size", 0)) != 0
        ):
            raise ValueError("Learned expert prefetch requires the original dense token layout and temporal weight cache.")
        spec_prefetch_path = str(getattr(self.cfg.inference, "spec_prefetch_artifact_path", "") or "").strip()
        if spec_prefetch_path and (
            not temporal_requested or decode_latent_path
            or str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
            or str(getattr(self.cfg.inference, "esea_schedule_path", "") or "").strip()
            or str(getattr(self.cfg.inference, "allot_plan_path", "") or "").strip()
            or str(getattr(self.cfg.inference, "cecar_predictor_path", "") or "").strip()
            or float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0)) != 1.0
            or int(getattr(self.cfg.inference, "moe_token_chunk_size", 0)) != 0
        ):
            raise ValueError("Speculative expert prefetch requires dense temporal expert inference without competing selectors.")
        esea_path = str(getattr(self.cfg.inference, "esea_schedule_path", "") or "").strip()
        allot_path = str(getattr(self.cfg.inference, "allot_plan_path", "") or "").strip()
        block_sparse_requested = str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) in {
            "ab_sparse", "hva", "spade",
        }
        cecar_path = str(getattr(self.cfg.inference, "cecar_predictor_path", "") or "").strip()
        if str(getattr(self.cfg.inference, "expert_miss_surrogate_path", "") or "").strip() and (
            not temporal_requested or decode_latent_path
            or str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
            or esea_path or allot_path or cecar_path
            or float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0)) != 1.0
        ):
            raise ValueError("Expert miss recovery requires dense native temporal inference without competing policies.")
        if str(getattr(self.cfg.inference, "expert_folding_mode", "off")) == "scalar_folding" and (
            str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
            or esea_path or allot_path or cecar_path
            or float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0)) != 1.0
        ):
            raise ValueError("Scalar folding requires dense attention and competing routing or sampling policies off.")
        if cecar_path and (
            not self.use_native or decode_latent_path or task_key != TEXT_TO_VIDEO or refine is not None
            or cfg_mode_key != "sequential" or cfg_schedule.enabled or diffusion_cache is not None
            or coupling_mode != "off" or temporal_requested or self._expert_feature_cache is not None
            or self._forward_fn is not None or esea_path or allot_path or block_sparse_requested
            or str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
            or float(getattr(self.cfg.inference, "rhymeflow_keyframe_density", 1.0)) != 1.0
            or int(getattr(self.cfg.inference, "moe_token_chunk_size", 0)) != 0
            or self._residency_strategy not in {"", "disabled"}
            or getattr(self.pipeline, "high_noise_model", None) is not None
            or getattr(self.pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
            or getattr(self.pipeline, "_cache_aware_routing_mode", "off") != "off"
            or not callable(getattr(self.pipeline, "cecar_execution", None))
        ):
            raise ValueError("CECAR requires eager resident native text-to-video inference with sequential CFG, dense attention, and competing routing or cache policies off.")
        if block_sparse_requested and (
            not self.use_native or decode_latent_path or task_key != TEXT_TO_VIDEO or refine is not None
            or cfg_mode_key not in (getattr(self.pipeline, "native_block_sparse_cfg_modes", ()) or ("sequential",))
            or cfg_schedule.enabled or diffusion_cache is not None
            or coupling_mode != "off" or temporal_requested or self._expert_feature_cache is not None
            or self._forward_fn is not None or (esea_path and not allot_path)
            or self._residency_strategy not in {"", "disabled"}
            or getattr(self.pipeline, "high_noise_model", None) is not None
            or getattr(self.pipeline, "uses_previous_clean_routing_guidance", lambda: False)()
            or not callable(getattr(self.pipeline, "block_sparse_attention_run", None))
        ):
            raise ValueError("Block-sparse reference requires resident native text-to-video inference with a supported CFG mode and competing caches and schedules off.")
        if allot_path:
            consumer = provider.attention_density_consumer(self.pipeline)
            if (not self.use_native or consumer is None or decode_latent_path or refine is not None
                    or temporal_requested or task_key != TEXT_TO_VIDEO
                    or cfg_mode_key != "sequential" or cfg_schedule.enabled or diffusion_cache is not None
                    or coupling_mode != "off" or self._expert_feature_cache is not None
                    or self._forward_fn is not None
                    or not (str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) == "basa"
                            and str(getattr(self.cfg.inference, "sparse_attention_layout", "3d")) == "1d"
                            or block_sparse_requested
                            and str(getattr(self.cfg.inference, "sparse_attention_layout", "3d")) == "3d"
                            and str(getattr(self.cfg.inference, "sparse_attention_selector", "none")) == "none"
                            and str(getattr(self.cfg.inference, "bsa_execution_planner", "off")) == "off")
                    or int(getattr(self.cfg.inference, "moe_token_chunk_size", 0)) != 0
                    or self._residency_strategy not in {"", "disabled"}):
                raise ValueError("ALLOT requires eager resident native text-to-video inference, 1-D BASA or a supported block-sparse strategy, sequential CFG and caches and refiner off.")
            from mirai.core.inference.allot_sparsity_plan import AllotPlan

            schedule_kwargs["allot_plan"] = AllotPlan.load(allot_path)
            schedule_kwargs["allot_consumer"] = consumer
        if temporal_requested and esea_path:
            raise ValueError("Temporal expert execution is incompatible with ESEA.")
        if esea_path:
            if (not self.use_native or not provider.esea_schedule or decode_latent_path
                    or refine is not None or cfg_mode_key != "sequential" or cfg_schedule.enabled
                    or diffusion_cache is not None or coupling_mode != "off"
                    or self._expert_feature_cache is not None or self._forward_fn is not None
                    or (str(getattr(self.cfg.inference, "sparse_attention_mode", "dense")) != "dense"
                        and not allot_path)
                    or int(getattr(self.cfg.inference, "moe_token_chunk_size", 0)) != 0
                    or self._residency_strategy not in {"", "disabled"}):
                raise ValueError("ESEA requires eager, resident native inference, dense attention or a matching ALLOT plan, sequential CFG, and caches, chunking and refiner off.")
            from mirai.core.moe.routing.esea_schedule import ESEASchedule

            schedule_kwargs["esea_schedule"] = ESEASchedule.load(esea_path)
            schedule_kwargs["esea_provider"] = provider
        if coupling_mode != "off" and not decode_latent_path and cfg_mode_key != "sequential":
            raise ValueError("Sparse-cache coupling requires sequential CFG.")
        if cfg_mode_key == "batched" and not provider.supports_batched_cfg_inference():
            raise ValueError(
                f"Model family '{provider.model_type}' does not support batched CFG inference."
            )
        if cfg_mode_key == "paired" and (not self.use_native or not provider.paired_cfg_inference):
            raise ValueError(
                f"Model family '{provider.model_type}' does not support paired CFG in this runtime."
            )
        # A family that ships a default negative prompt degrades
        # measurably under an empty one, so no path may reach the denoise loop
        # with that combination silently. This is a warning, not a failure: an
        # empty unconditional is a legitimate deliberate request (ablation,
        # cfg_scale=1). It is unreachable from a correct run, which omits the
        # negative prompt and receives the family default.
        negative_prompt = provider.generation_defaults().resolve_negative_prompt(negative_prompt)
        empty_negative_warning = provider.generation_defaults().empty_negative_prompt_warning(
            str(negative_prompt), model_type=str(provider.model_type)
        )
        if empty_negative_warning is not None:
            print(f"[warning] {empty_negative_warning}", file=sys.stderr)
        rewritten = rewrite_inference_prompts(
            rewriter_name,
            PromptRewriteRequest(prompt=prompt, negative_prompt=str(negative_prompt), image=input_image),
        )
        original_prompt = prompt
        original_negative_prompt = str(negative_prompt)
        prompt = rewritten.prompt
        negative_prompt = rewritten.negative_prompt
        use_native = self.use_native
        out_path = Path(out_path)
        if (
            effective_preserve_input_audio
            and task_key == VIDEO_TO_VIDEO
            and isinstance(input_video, (str, Path))
            and str(input_video).strip()
        ):
            _validate_preserve_input_audio_paths(
                source_video_path=Path(input_video),
                out_path=out_path,
                task_key=task_key,
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Refine pre-flight (fail fast BEFORE the expensive base denoise). Only
        # runs when --refine is set; the default path is untouched.
        if refine is not None:
            refine = self._validate_refine_request(
                refine,
                frames=effective_frames,
                height=int(height),
                width=int(width),
            )
            # Arming the stage can change the rate the family decodes at, so the
            # output rate is resolved again against the now-configured pipeline.
            output_fps = resolve_output_fps(pipeline=self.pipeline, requested=fps)

        # Provider hooks drive text encoding, denoising, VAE decode, and media output.
        from mirai.core.training.preview.preview import (
            run_cfg_denoise_loop,
            run_native_denoise_loop,
        )

        feature_stats = None
        if self._expert_feature_cache is not None:
            # Branch features are only comparable within one denoising
            # trajectory, so nothing survives across generate() calls.
            self._expert_feature_cache.reset()

        ran_denoise_loop = True
        conditioning = None
        video_written = False
        media_written = False
        media_path: Path | None = None
        audio_preserved = False
        encoded_context = None
        conditioning_scope = None
        if (
            getattr(self, "_stage_text_encoder_before_denoiser", False)
            and use_native
            and not decode_latent_path
        ):
            if task_key == TEXT_TO_VIDEO:
                from mirai.core.training.preview.preview import pipeline_needs_uncond_context

                needs_uncond_context = pipeline_needs_uncond_context(
                    self.pipeline,
                    cfg_scale=float(cfg_scale),
                    rhymeflow_enabled=(
                        float(schedule_kwargs.get("rhymeflow_keyframe_density", 1.0)) != 1.0
                    ),
                    task=task_key,
                )
                with self._stage_media_conditioning(timings):
                    self.pipeline.load_text_encoder(device=str(self._compute_device))
                    try:
                        cond_embed = self.pipeline.encode_prompt(
                            prompt, device=str(self._compute_device)
                        )
                        uncond_embed = (
                            self.pipeline.encode_prompt(
                                str(negative_prompt or ""), device=str(self._compute_device)
                            )
                            if needs_uncond_context
                            else None
                        )
                        encoded_context = (cond_embed, uncond_embed)
                    finally:
                        self.pipeline.offload_text_encoder()
            elif getattr(self.pipeline, "supports_staged_media_conditioning", False):
                conditioning_scope = lambda: self._stage_media_conditioning(timings)
                schedule_kwargs.update(
                    conditioning_scope=conditioning_scope, compute_device=self._compute_device,
                )
            else:
                raise ValueError(
                    "inference.stage_text_encoder_before_denoiser is unavailable for this task."
                )
        if decode_latent_path:
            try:
                pred = deserialize_inference_latent(
                    torch.load(decode_latent_path, map_location="cpu", weights_only=True)
                )
            except (TypeError, ValueError) as exc:
                raise SystemExit(
                    f"--decode-latent contains an unsupported latent artifact: {exc}"
                ) from exc
        else:
            _denoise_t0 = _sync_perf_counter() if timings is not None else 0.0
            if use_native:
                conditioning = InferenceConditioningRequest(
                    task=task_key,
                    input_image=input_image,
                    input_video=input_video,
                    input_audio=(
                        input_audio
                        if input_audio is not None
                        else self.cfg.inference.input_audio or None
                    ),
                    reference_images=resolved_reference_images,
                    denoising_strength=strength,
                    frame_count=effective_frames,
                    height=int(height),
                    width=int(width),
                ).validate()
                cecar_scope = {
                    "task": task_key, "frames": effective_frames, "height": int(height),
                    "width": int(width), "steps": int(steps), "scheduler": str(scheduler),
                    "cfg_scale": float(cfg_scale), "dtype": str(self._compute_dtype),
                }
                temporal_binding = (
                    self.pipeline.temporal_expert_execution(
                        self.cfg.inference, self._compute_device,
                        **({"scope": cecar_scope} if (spec_prefetch_path or getattr(
                            self.cfg.inference, "learned_expert_prefetch_predictor_path", "")) else {}),
                    ) if temporal_requested else nullcontext(None)
                )
                block_binding = (self.pipeline.block_sparse_attention_run(seed)
                                 if block_sparse_requested else nullcontext(None))
                cecar_binding = (self.pipeline.cecar_execution(
                    device=self._compute_device, scope=cecar_scope, artifact_path=cecar_path
                ) if cecar_path else nullcontext(None))
                if getattr(self.cfg.inference, "picard_k2_enabled", False):
                    raise NotImplementedError(
                        "inference.picard_k2_enabled is not wired into the native session denoise loop; "
                        "use PicardBatchPolicy explicitly or disable picard_k2_enabled."
                    )
                if getattr(self.cfg.inference, "hybrid_relay_enabled", False):
                    raise NotImplementedError(
                        "inference.hybrid_relay_enabled is not wired into the native session denoise loop; "
                        "use HybridRelayPolicy explicitly with validated draft/corrector providers or disable hybrid_relay_enabled."
                    )
                if getattr(self.cfg.inference, "multi_seed_layer_reuse", False):
                    raise NotImplementedError(
                        "inference.multi_seed_layer_reuse is not wired into the native session denoise loop; "
                        "use MultiSeedLayerReusePolicy explicitly or disable multi_seed_layer_reuse."
                    )
                if getattr(self.cfg.inference, "resident_first_enabled", False):
                    raise NotImplementedError(
                        "inference.resident_first_enabled is not wired into the native session denoise loop; "
                        "use ResidentFirstRouterPolicy explicitly or disable resident_first_enabled."
                    )
                if getattr(self.cfg.inference, "lookahead_residual_mlp", False):
                    raise NotImplementedError(
                        "inference.lookahead_residual_mlp is not wired into the native session denoise loop; "
                        "use ResidualLookaheadCorrector explicitly or disable lookahead_residual_mlp."
                    )
                if mem_cfg is not None:
                    _unwired_mem_flags = (
                        ("bitplane_routed_cuda", bool(getattr(mem_cfg, "bitplane_routed_cuda", False))),
                        ("bitplane_lut_dtype", str(getattr(mem_cfg, "bitplane_lut_dtype", "fp32")).strip().lower() != "fp32"),
                        ("require_disk_streaming_budget", bool(getattr(mem_cfg, "require_disk_streaming_budget", False))),
                        ("packed_stream_per_layer_slot_quotas_path", bool(str(getattr(mem_cfg, "packed_stream_per_layer_slot_quotas_path", "")).strip())),
                        ("packed_stream_caller_worker", bool(getattr(mem_cfg, "packed_stream_caller_worker", False))),
                    )
                    for _flag_name, _enabled in _unwired_mem_flags:
                        if _enabled:
                            raise NotImplementedError(
                                f"memory.{_flag_name} is not wired into the native InferenceSession runtime; "
                                "use its standalone API explicitly or leave it at its default."
                            )
                with (
                    self._feature_cache_trajectory() as feature_stats,
                    temporal_binding as temporal_run,
                    block_binding as block_run,
                    cecar_binding as cecar_run,
                ):
                    try:
                        pred, _denoise_stats = run_native_denoise_loop(
                            pipeline=self.pipeline,
                            prompt=prompt,
                            negative_prompt=str(negative_prompt),
                            cfg_scale=float(cfg_scale),
                            seed=int(seed),
                            step=0,
                            denoise_steps=int(steps),
                            scheduler=str(scheduler),
                            frame_count=effective_frames,
                            height=int(height),
                            width=int(width),
                            solver_name=str(scheduler),
                            cfg_mode=cfg_mode_key,
                            forward_fn=self._forward_fn,
                            conditioning=conditioning,
                            encoded_context=encoded_context,
                            **({"temporal_expert_run": temporal_run} if temporal_run is not None else {}),
                            **({"cecar_run": cecar_run} if cecar_run is not None else {}),
                            **({"block_sparse_run": block_run} if block_run is not None else {}),
                            **schedule_kwargs,
                        )
                    except Exception:
                        if self._residency_strategy not in {"", "disabled"}:
                            flush = getattr(self.pipeline, "flush_runtime_offloads", None)
                            if callable(flush):
                                try:
                                    flush()
                                except Exception:
                                    pass
                        raise
            else:
                if task_key != TEXT_TO_VIDEO:
                    raise ValueError(
                        "Validation-fixture inference supports text_to_video only."
                    )
                with self._feature_cache_trajectory() as feature_stats:
                    pred, _denoise_stats = run_cfg_denoise_loop(
                        pipeline=self.pipeline,
                        prompt=prompt,
                        negative_prompt=str(negative_prompt),
                        cfg_scale=float(cfg_scale),
                        seed=int(seed),
                        step=0,
                        denoise_steps=int(steps),
                        scheduler=str(scheduler),
                        **schedule_kwargs,
                    )
            if timings is not None:
                timings["denoise_s"] = _sync_perf_counter() - _denoise_t0
                if conditioning_scope is not None:
                    timings["denoise_s"] = max(
                        0.0,
                        timings["denoise_s"] - float(timings.get("conditioning_s", 0.0)),
                    )
            torch.save(serialize_inference_latent(pred), out_path.with_suffix(".pt"))
        refined = False
        if refine is not None and ran_denoise_loop:
            device = self._compute_device
            dtype = self._compute_dtype if device.type == "cuda" else None
            _refine_t0 = _sync_perf_counter() if timings is not None else 0.0
            # The family refiner releases the base transformer before loading its
            # own weights. Mark placement dirty before entering so a failed refine
            # is also recoverable by the next generate() call.
            self._base_placement_dirty = True
            pred = self.pipeline.refine_inference_latent(
                base_latent=pred,
                request=refine,
                prompt=prompt,
                negative_prompt=str(negative_prompt),
                seed=int(seed),
                device=str(device),
                dtype=dtype,
                conditioning=conditioning,
            )
            if timings is not None:
                timings["refine_s"] = _sync_perf_counter() - _refine_t0
            torch.save(serialize_inference_latent(pred), out_path.with_suffix(".pt"))
            refined = True
        if ran_denoise_loop:
            # VAE decode and task-native media write.
            _decode_t0 = _sync_perf_counter() if timings is not None else 0.0
            if (
                getattr(self, "_stage_vae_after_denoiser", False)
                and use_native
                and not decode_latent_path
            ):
                self._base_placement_dirty = True
                self.pipeline.release_base_transformer()
            try:
                media_path = decode_pipeline_media(
                    pipeline=self.pipeline,
                    pred=pred,
                    out_path=out_path,
                    task=task_key,
                    fps=output_fps,
                )
                media_written = True
                video_written = task_key != TEXT_TO_IMAGE
            except Exception as exc:
                if not allow_latent_output_only:
                    raise SystemExit(str(exc)) from exc
                print(f"[warning] {exc}", file=sys.stderr)
                media_written = False
                video_written = False
            if (
                effective_preserve_input_audio
                and video_written
                and task_key == VIDEO_TO_VIDEO
                and media_path is not None
                and isinstance(input_video, (str, Path))
            ):
                source_video_path = Path(input_video)
                if source_video_path.is_file():
                    audio_preserved = _remux_input_audio(media_path, source_video_path)
            if timings is not None:
                timings["decode_s"] = _sync_perf_counter() - _decode_t0

        payload = {
            "status": (
                "partial"
                if bool(use_native and not media_written and allow_latent_output_only)
                else "ok"
            ),
            "checkpoint": self.checkpoint,
            "adapter": self.adapter,
            "decode_latent": decode_latent_path,
            "output_path": str(out_path),
            "seed": int(seed),
            "lora_scale": self.lora_scale,
            "effective_lora_scale": self.effective_scale,
            "lora_format": self.lora_format,
            "merge": bool(self.merge),
            "prompt": prompt,
            "negative_prompt": str(negative_prompt),
            "fps": output_fps,
            "inference_mode": self.inference_mode,
            "native_inference": use_native,
            "video_written": video_written,
            "runtime_policy": runtime_policy_summary(self.cfg),
            "runtime_policy_notes": list(self.runtime_policy_notes),
        }
        if effective_preserve_input_audio and video_written:
            payload["audio_preserved"] = bool(audio_preserved)
        if task_key != TEXT_TO_VIDEO:
            payload["task"] = task_key
            payload["media_written"] = media_written
            payload["media_path"] = str(media_path) if media_path is not None else ""
            if task_key == TEXT_TO_IMAGE:
                payload["image_written"] = media_written
            if task_key == "video_to_video":
                payload["denoising_strength"] = strength
        if refined:
            # Only present when --refine ran; default payload stays byte-identical.
            payload["refined"] = True
            # ``refine`` is the family-resolved request, so the payload names the
            # parameters the stage ran with and nothing the family does not own.
            payload["refiner"] = dict(refine)
        if rewriter_name != "none":
            payload["prompt_rewriter"] = rewriter_name
            payload["original_prompt"] = original_prompt
            payload["original_negative_prompt"] = original_negative_prompt
        if cfg_mode_key != "sequential":
            payload["cfg_mode"] = cfg_mode_key
        if cfg_schedule.enabled and ran_denoise_loop:
            payload["cfg_interval"] = list(cfg_schedule.interval)
            payload["uncond_reuse_stride"] = cfg_schedule.uncond_reuse_stride
        if diffusion_cache is not None and ran_denoise_loop:
            payload["diffusion_cache"] = diffusion_cache.snapshot()
        if self._expert_feature_cache is not None:
            payload["expert_feature_cache"] = {
                "mode": self._expert_feature_cache.policy.mode,
                "drift_threshold": self._expert_feature_cache.policy.drift_threshold,
                "max_reuse_span": self._expert_feature_cache.policy.max_reuse_span,
                "slots": self._expert_feature_cache.policy.slots,
                **(feature_stats if feature_stats is not None else self._expert_feature_cache.telemetry.snapshot()),
            }
        return payload


@dataclass(frozen=True)
class ClipExpertRequest:
    """One clip's routed token slice in a multi-clip inference queue."""

    clip_id: str
    timestep: float
    tokens: torch.Tensor
    expert_indices: torch.Tensor
    expert_weights: torch.Tensor
    conditioning: Any = None


@dataclass(frozen=True)
class CrossClipExpertAssignment:
    """Per-clip token positions and routing slots assigned to one shared expert."""

    clip_id: str
    token_positions: torch.Tensor
    slot_positions: torch.Tensor
    route_weights: torch.Tensor


@dataclass(frozen=True)
class CrossClipExpertDispatch:
    """Deduplicated cross-clip token group serviced by one expert weight load."""

    expert_id: int
    assignments: tuple[CrossClipExpertAssignment, ...]


@dataclass(frozen=True)
class CrossClipExpertUnionPlan:
    """Bit-exact cross-clip expert request union across independent inference clips."""

    union_experts: tuple[int, ...]
    dispatches: tuple[CrossClipExpertDispatch, ...]
    sequential_expert_loads: int
    union_expert_loads: int
    saved_expert_loads: int
    dedup_ratio: float


def build_cross_clip_expert_union(
    requests: Sequence[ClipExpertRequest],
) -> CrossClipExpertUnionPlan:
    """Group routed tokens from independent clips by unique expert ID.

    Independent clips may carry different timesteps, prompts, seeds, and
    conditioning while sharing a single weight load per expert in the union.
    """
    if not requests:
        return CrossClipExpertUnionPlan(
            union_experts=(),
            dispatches=(),
            sequential_expert_loads=0,
            union_expert_loads=0,
            saved_expert_loads=0,
            dedup_ratio=1.0,
        )
    seen_clip_ids: set[str] = set()
    by_expert: dict[int, list[CrossClipExpertAssignment]] = {}
    sequential_loads = 0
    for req in requests:
        cid = str(req.clip_id)
        if cid in seen_clip_ids:
            raise ValueError(f"Duplicate clip_id {cid!r} in cross-clip expert union.")
        seen_clip_ids.add(cid)
        if req.tokens.ndim != 2:
            raise ValueError(f"Clip {cid!r} tokens must be 2D (T, D), got {tuple(req.tokens.shape)}.")
        if req.expert_indices.ndim != 2 or req.expert_weights.shape != req.expert_indices.shape:
            raise ValueError(
                f"Clip {cid!r} expert_indices and expert_weights must share 2D shape (T, K)."
            )
        if req.expert_indices.shape[0] != req.tokens.shape[0]:
            raise ValueError(f"Clip {cid!r} token count does not match routing table rows.")
        indices_cpu = req.expert_indices.detach().to(device="cpu", dtype=torch.long)
        unique_clip_experts = sorted({int(v) for v in indices_cpu.reshape(-1).tolist()})
        sequential_loads += len(unique_clip_experts)
        for expert_id in unique_clip_experts:
            matches = (indices_cpu == expert_id).nonzero(as_tuple=False)
            tok_pos = matches[:, 0].to(device=req.tokens.device, dtype=torch.long)
            slot_pos = matches[:, 1].to(device=req.tokens.device, dtype=torch.long)
            weights = req.expert_weights[tok_pos, slot_pos]
            by_expert.setdefault(expert_id, []).append(
                CrossClipExpertAssignment(
                    clip_id=cid,
                    token_positions=tok_pos,
                    slot_positions=slot_pos,
                    route_weights=weights,
                )
            )
    union_experts = tuple(sorted(by_expert.keys()))
    dispatches = tuple(
        CrossClipExpertDispatch(expert_id=eid, assignments=tuple(by_expert[eid]))
        for eid in union_experts
    )
    union_loads = len(union_experts)
    saved = max(0, sequential_loads - union_loads)
    dedup_ratio = float(sequential_loads) / float(max(1, union_loads)) if sequential_loads else 1.0
    return CrossClipExpertUnionPlan(
        union_experts=union_experts,
        dispatches=dispatches,
        sequential_expert_loads=sequential_loads,
        union_expert_loads=union_loads,
        saved_expert_loads=saved,
        dedup_ratio=dedup_ratio,
    )


def execute_cross_clip_expert_union(
    requests: Sequence[ClipExpertRequest],
    run_expert: Callable[[int, torch.Tensor, tuple[str, ...], tuple[float, ...], tuple[Any, ...]], torch.Tensor],
    *,
    preserve_per_clip_batch: bool = False,
) -> tuple[dict[str, torch.Tensor], CrossClipExpertUnionPlan]:
    """Execute one MoE layer across independent clips with one load per union expert.

    Per-clip outputs are accumulated in canonical top-k slot order, eliminating
    cross-expert reduction-order drift. In the default batched union mode, tokens
    from all clips routed to the same expert are concatenated into one ``run_expert``
    call; this assumes ``run_expert`` is row-independent (no cross-token batch
    statistics) and matches sequential execution within floating-point matmul
    associativity (or bitwise when ``run_expert`` is batch-size-invariant). Set
    ``preserve_per_clip_batch=True`` to invoke ``run_expert`` per clip while still
    visiting each union expert once, preserving exact per-clip batch shapes for
    any callback.
    """
    plan = build_cross_clip_expert_union(requests)
    req_by_id = {str(req.clip_id): req for req in requests}
    # Store per-clip per-slot contributions (T, K, D_out) and sum across K canonically.
    slot_buffers: dict[str, torch.Tensor | None] = {str(req.clip_id): None for req in requests}
    for dispatch in plan.dispatches:
        if preserve_per_clip_batch:
            per_assignment_outs: list[torch.Tensor] = []
            for assignment in dispatch.assignments:
                req = req_by_id[assignment.clip_id]
                selected = req.tokens.index_select(0, assignment.token_positions)
                n_rows = int(selected.shape[0])
                per_assignment_outs.append(
                    run_expert(
                        dispatch.expert_id,
                        selected,
                        (assignment.clip_id,) * n_rows,
                        (float(req.timestep),) * n_rows,
                        (req.conditioning,) * n_rows,
                    )
                )
        else:
            chunks: list[torch.Tensor] = []
            row_clip_ids: list[str] = []
            row_timesteps: list[float] = []
            row_conds: list[Any] = []
            slice_sizes: list[int] = []
            for assignment in dispatch.assignments:
                req = req_by_id[assignment.clip_id]
                selected = req.tokens.index_select(0, assignment.token_positions)
                n_rows = int(selected.shape[0])
                chunks.append(selected)
                slice_sizes.append(n_rows)
                row_clip_ids.extend([assignment.clip_id] * n_rows)
                row_timesteps.extend([float(req.timestep)] * n_rows)
                row_conds.extend([req.conditioning] * n_rows)
            stacked = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            expert_out = run_expert(
                dispatch.expert_id,
                stacked,
                tuple(row_clip_ids),
                tuple(row_timesteps),
                tuple(row_conds),
            )
            per_assignment_outs = []
            offset = 0
            for n_rows in slice_sizes:
                per_assignment_outs.append(expert_out[offset : offset + n_rows])
                offset += n_rows
        for assignment, out_slice in zip(dispatch.assignments, per_assignment_outs, strict=True):
            req = req_by_id[assignment.clip_id]
            buf = slot_buffers[assignment.clip_id]
            if buf is None:
                buf = torch.zeros(
                    (req.tokens.shape[0], req.expert_indices.shape[1], out_slice.shape[-1]),
                    dtype=out_slice.dtype,
                    device=out_slice.device,
                )
                slot_buffers[assignment.clip_id] = buf
            weighted = out_slice * assignment.route_weights.to(dtype=out_slice.dtype, device=out_slice.device).unsqueeze(-1)
            buf[assignment.token_positions, assignment.slot_positions] = weighted
    outputs: dict[str, torch.Tensor] = {}
    for req in requests:
        cid = str(req.clip_id)
        buf = slot_buffers[cid]
        if buf is None:
            outputs[cid] = torch.zeros_like(req.tokens)
        else:
            acc = buf[:, 0]
            for slot_idx in range(1, buf.shape[1]):
                acc = acc + buf[:, slot_idx]
            outputs[cid] = acc
    return outputs, plan


__all__ = [
    "ClipExpertRequest",
    "CrossClipExpertAssignment",
    "CrossClipExpertDispatch",
    "CrossClipExpertUnionPlan",
    "InferenceSession",
    "build_cross_clip_expert_union",
    "decode_pipeline_media",
    "decode_pipeline_video",
    "execute_cross_clip_expert_union",
    "_remux_input_audio",
    "resolve_inference_mode",
    "resolve_output_fps",
    "serialize_inference_latent",
    "deserialize_inference_latent",
]
