"""Benchmark and validation harness for cache, training, and preview paths."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.config.loader import load_config
from mirai.config.runtime_policy import runtime_policy_summary
from mirai.core.builtins import register_builtin_components
from mirai.core.dataset.cache import build_cache, load_cache
from mirai.core.models.providers import model_supports_native_cache_encoding
from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.data.batches import sample_batch
from mirai.core.training.data.schema import resolve_training_batch_schema
from mirai.core.training.runtime.cli import (
    emit_runtime_policy_notes,
    load_runtime_config,
)
from mirai.core.training.residency.memory import current_vram_used_mb
from mirai.core.training.optim.optimizer import build_optimizer
from mirai.core.training.preview.preview import generate_preview
from mirai.core.training.residency.device_placement import (
    move_batch_to_device,
    place_pipeline_on_device,
    resolve_compute_device,
    resolve_compute_dtype,
)
from mirai.core.training.optim.scheduler import build_scheduler
from mirai.core.training.trainer import Trainer

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(f"Torch is required: {exc}")

_MEDIA_SUFFIXES = {
    ".pt",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp",
    ".mp4",
    ".webm",
    ".mov",
    ".mkv",
    ".avi",
}


def _text_embed_scalar(value: object) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().mean().item())
    return float(value)


_IO_TRACE_KEYS = ("io_ms", "t_io", "t_io_ms", "t_wait_io_ms")
_COMPUTE_TRACE_KEYS = (
    "compute_ms",
    "t_compute",
    "t_compute_ms",
    "t_block_compute_ms",
    "compute_ms_per_layer_per_mb",
)


def _finite_nonnegative_float(value: object, name: str) -> float:
    if type(value) not in {int, float}:
        raise ValueError(f"{name} must be a finite non-negative number.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return result


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(value)


def _normalize_microbatch_windows(microbatch_windows: Sequence[int]) -> tuple[int, ...]:
    if isinstance(microbatch_windows, (str, bytes)):
        raise ValueError("microbatch_windows must be a sequence of positive integers.")
    try:
        values = list(microbatch_windows)
    except TypeError as exc:
        raise ValueError("microbatch_windows must be a sequence of positive integers.") from exc
    windows: set[int] = set()
    for value in values:
        if type(value) is not int or value < 1:
            raise ValueError("microbatch_windows must contain only positive integers.")
        windows.add(value)
    if not windows:
        raise ValueError("microbatch_windows must contain at least one positive integer.")
    return tuple(sorted(windows))


def _trace_metric(
    row: Mapping[str, Any],
    names: Sequence[str],
    *,
    index: int,
    label: str,
) -> float:
    for name in names:
        if name in row:
            return _finite_nonnegative_float(row[name], f"trace[{index}].{name}")
    raise ValueError(f"trace[{index}] is missing {label}.")


def _normalize_nvme_overlap_trace(
    trace: Sequence[Mapping[str, Any]],
) -> list[tuple[float, float]]:
    if isinstance(trace, (str, bytes)):
        raise ValueError("trace must be a sequence of layer mappings.")
    try:
        rows_in = list(trace)
    except TypeError as exc:
        raise ValueError("trace must be a sequence of layer mappings.") from exc
    rows: list[tuple[float, float]] = []
    for index, row in enumerate(rows_in):
        if not isinstance(row, Mapping):
            raise ValueError(f"trace[{index}] must be a mapping.")
        rows.append(
            (
                _trace_metric(row, _IO_TRACE_KEYS, index=index, label="io_ms"),
                _trace_metric(row, _COMPUTE_TRACE_KEYS, index=index, label="compute_ms"),
            )
        )
    if not rows:
        raise ValueError("trace must contain at least one layer.")
    return rows


def _nvme_overlap_results(
    layer_timings: Sequence[tuple[float, float]],
    *,
    microbatch_windows: Sequence[int],
    prefetch_depth: int,
) -> list[dict[str, Any]]:
    windows = _normalize_microbatch_windows(microbatch_windows)
    depth = _nonnegative_int(prefetch_depth, "prefetch_depth")
    results: list[dict[str, Any]] = []
    for window in windows:
        per_block: list[dict[str, Any]] = []
        io_free = 0.0
        compute_free = 0.0
        layer_starts: list[float] = []
        for block_id, (io_ms, compute_ms_per_mb) in enumerate(layer_timings):
            t_wait_io = float(io_ms)
            t_compute = float(compute_ms_per_mb) * float(window)
            if block_id == 0 or depth == 0:
                io_start = compute_free
                io_end = io_start + t_wait_io
                exposed = t_wait_io
                compute_start = io_end
            else:
                issue_time = layer_starts[max(0, block_id - depth)]
                io_start = max(io_free, issue_time)
                io_end = io_start + t_wait_io
                exposed = max(0.0, io_end - compute_free)
                compute_start = max(compute_free, io_end)
            layer_starts.append(compute_start)
            compute_free = compute_start + t_compute
            io_free = io_end
            block_denominator = t_compute + exposed
            per_block.append(
                {
                    "block_id": block_id,
                    "t_wait_io_ms": t_wait_io,
                    "t_block_compute_ms": t_compute,
                    "exposed_io_wait_ms": exposed,
                    "stall_ratio": exposed / block_denominator if block_denominator else 0.0,
                }
            )
        total_io = math.fsum(block["t_wait_io_ms"] for block in per_block)
        total_compute = math.fsum(block["t_block_compute_ms"] for block in per_block)
        total_exposed = math.fsum(block["exposed_io_wait_ms"] for block in per_block)
        stall_denominator = total_compute + total_exposed
        results.append(
            {
                "microbatch_window": window,
                "t_wait_io_ms": total_io,
                "t_block_compute_ms": total_compute,
                "exposed_io_wait_ms": total_exposed,
                "stall_ratio": total_exposed / stall_denominator if stall_denominator else 0.0,
                "overlap_efficiency": 1.0 - (total_exposed / total_io) if total_io > 0.0 else 1.0,
                "per_block": per_block,
            }
        )
    return results


def _nvme_overlap_report(
    *,
    mode: str,
    layer_timings: Sequence[tuple[float, float]],
    microbatch_windows: Sequence[int],
    prefetch_depth: int,
) -> dict[str, Any]:
    windows = _normalize_microbatch_windows(microbatch_windows)
    depth = _nonnegative_int(prefetch_depth, "prefetch_depth")
    results = _nvme_overlap_results(
        layer_timings,
        microbatch_windows=windows,
        prefetch_depth=depth,
    )
    return {
        "status": "ok",
        "mode": mode,
        "microbatch_windows": list(windows),
        "prefetch_depth": depth,
        "layers": len(layer_timings),
        "results": results,
    }


def simulate_nvme_overlap(
    *,
    microbatch_windows: Sequence[int] = (1, 2, 4, 8),
    layers: int = 8,
    io_ms_per_layer: float = 12.0,
    compute_ms_per_layer_per_mb: float = 10.0,
    prefetch_depth: int = 1,
) -> dict[str, Any]:
    layer_count = _positive_int(layers, "layers")
    io_ms = _finite_nonnegative_float(io_ms_per_layer, "io_ms_per_layer")
    compute_ms = _finite_nonnegative_float(
        compute_ms_per_layer_per_mb,
        "compute_ms_per_layer_per_mb",
    )
    report = _nvme_overlap_report(
        mode="synthetic",
        layer_timings=[(io_ms, compute_ms)] * layer_count,
        microbatch_windows=microbatch_windows,
        prefetch_depth=prefetch_depth,
    )
    report["io_ms_per_layer"] = io_ms
    report["compute_ms_per_layer_per_mb"] = compute_ms
    return report


def replay_nvme_overlap_trace(
    trace: Sequence[Mapping[str, Any]],
    *,
    microbatch_windows: Sequence[int] = (1, 2, 4, 8),
    prefetch_depth: int = 1,
) -> dict[str, Any]:
    return _nvme_overlap_report(
        mode="trace_replay",
        layer_timings=_normalize_nvme_overlap_trace(trace),
        microbatch_windows=microbatch_windows,
        prefetch_depth=prefetch_depth,
    )


def _parse_microbatch_windows_text(value: object) -> tuple[int, ...]:
    parts = [part.strip() for part in str(value).split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("microbatch windows must be a comma-separated list of positive integers.")
    try:
        values = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise ValueError("microbatch windows must be a comma-separated list of positive integers.") from exc
    return _normalize_microbatch_windows(values)


def _trace_rows_from_payload(payload: object) -> object:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("trace", "layers", "blocks"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if key == "blocks" and isinstance(value, Mapping):
                block_order = payload.get("block_order")
                if isinstance(block_order, list) and block_order:
                    missing = [name for name in block_order if name not in value]
                    if missing:
                        raise ValueError(
                            f"trace JSON 'block_order' references unknown blocks: {missing}"
                        )
                    return [value[name] for name in block_order]
                raise ValueError(
                    "trace JSON has an unordered 'blocks' mapping without 'block_order'; "
                    "pass an ordered list of layers or include 'block_order'."
                )
        if any(key in payload for key in _IO_TRACE_KEYS) and any(
            key in payload for key in _COMPUTE_TRACE_KEYS
        ):
            return [payload]
    raise ValueError("trace JSON must be a layer list or contain a trace, layers, or blocks list.")


def _nvme_option(args: argparse.Namespace, name: str) -> object:
    subcommand_value = getattr(args, f"nvme_{name}", None)
    if subcommand_value is not None:
        return subcommand_value
    return getattr(args, name)


def _cmd_nvme_overlap(args: argparse.Namespace) -> dict[str, Any]:
    windows = _parse_microbatch_windows_text(_nvme_option(args, "microbatch_windows"))
    prefetch_depth = _nonnegative_int(_nvme_option(args, "prefetch_depth"), "prefetch_depth")
    trace_path = str(_nvme_option(args, "trace") or "").strip()
    if trace_path:
        payload = json.loads(Path(trace_path).read_text(encoding="utf-8"))
        return replay_nvme_overlap_trace(
            _trace_rows_from_payload(payload),
            microbatch_windows=windows,
            prefetch_depth=prefetch_depth,
        )
    return simulate_nvme_overlap(
        microbatch_windows=windows,
        layers=_positive_int(_nvme_option(args, "layers"), "layers"),
        io_ms_per_layer=_finite_nonnegative_float(_nvme_option(args, "io_ms"), "io_ms"),
        compute_ms_per_layer_per_mb=_finite_nonnegative_float(
            _nvme_option(args, "compute_ms"),
            "compute_ms",
        ),
        prefetch_depth=prefetch_depth,
    )


def _emit_nvme_overlap_report(report: dict[str, Any], out: object) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    out_text = str(out or "").strip()
    if out_text:
        out_path = Path(out_text).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _add_nvme_overlap_options(
    parser: argparse.ArgumentParser,
    *,
    dest_prefix: str,
    with_defaults: bool,
) -> None:
    parser.add_argument(
        "--microbatch-windows",
        dest=f"{dest_prefix}microbatch_windows",
        default="1,2,4,8" if with_defaults else None,
        metavar="M[,M...]",
        help="Comma-separated positive microbatch windows.",
    )
    parser.add_argument(
        "--layers",
        dest=f"{dest_prefix}layers",
        type=int,
        default=8 if with_defaults else None,
        help="Synthetic layer count.",
    )
    parser.add_argument(
        "--io-ms",
        dest=f"{dest_prefix}io_ms",
        type=float,
        default=12.0 if with_defaults else None,
        help="Synthetic I/O time per layer in milliseconds.",
    )
    parser.add_argument(
        "--compute-ms",
        dest=f"{dest_prefix}compute_ms",
        type=float,
        default=10.0 if with_defaults else None,
        help="Synthetic compute milliseconds per layer per microbatch.",
    )
    parser.add_argument(
        "--prefetch-depth",
        dest=f"{dest_prefix}prefetch_depth",
        type=int,
        default=1 if with_defaults else None,
        help="I/O prefetch depth; zero disables overlap.",
    )
    parser.add_argument(
        "--trace",
        dest=f"{dest_prefix}trace",
        default="" if with_defaults else None,
        help="Optional JSON layer trace for replay instead of the synthetic model.",
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="", help="Path to TOML config.")
    p.add_argument("--out", default="", help="Optional path for JSON report.")
    p.add_argument(
        "--nvme-overlap",
        action="store_true",
        help="Run the NVMe I/O versus compute overlap micro-benchmark without a config.",
    )
    _add_nvme_overlap_options(p, dest_prefix="", with_defaults=True)
    sub = p.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="Run benchmark harness (cache + train + preview).")
    run.add_argument("--steps", type=int, default=30, help="Short train benchmark steps.")

    cache_validate = sub.add_parser(
        "cache-validate",
        help="Validate caption/text cache invalidation and disk footprint.",
    )

    loss_cmp = sub.add_parser(
        "loss-weighting",
        help="Compare loss curves for uniform vs min_snr_gamma weighting.",
    )
    loss_cmp.add_argument("--steps", type=int, default=300, help="Comparison steps.")

    tol = sub.add_parser(
        "loss-tolerance",
        help="Compare baseline vs memory-feature loss curves and report %% delta.",
    )
    tol.add_argument("--steps", type=int, default=500, help="Comparison steps.")

    profile = sub.add_parser(
        "module-profile",
        help="Profile target module presets (step time/VRAM) on short runs.",
    )
    profile.add_argument("--steps", type=int, default=10, help="Short run steps per preset.")
    profile.add_argument("--rank", type=int, default=32, help="Adapter rank metadata override.")

    nvme = sub.add_parser(
        "nvme-overlap",
        help="Simulate or replay NVMe I/O versus compute overlap.",
    )
    nvme.add_argument("--config", dest="nvme_config", default=None, help="Optional TOML config path.")
    nvme.add_argument("--out", dest="nvme_out", default=None, help="Optional path for JSON report.")
    _add_nvme_overlap_options(nvme, dest_prefix="nvme_", with_defaults=False)

    args = p.parse_args()
    nvme_mode = bool(args.nvme_overlap) or args.cmd == "nvme-overlap"
    if args.nvme_overlap and args.cmd not in (None, "nvme-overlap"):
        p.error("--nvme-overlap cannot be combined with another benchmark subcommand")
    if args.cmd is None and not args.nvme_overlap:
        p.error("a subcommand is required unless --nvme-overlap is passed")
    if not nvme_mode and not str(args.config).strip():
        p.error("--config is required for this benchmark command")
    return args


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1))
    return float(ordered[idx])


def _assert_native_i2v_clip_ready(*, cfg, records: list[dict]) -> None:
    schema = resolve_training_batch_schema(
        model_type=str(cfg.model.type),
        strategy_type=str(cfg.strategy.type),
    )
    if not schema.requires("clip_embed"):
        return
    if all(rec.get("clip_embed") is not None for rec in records):
        return
    raise SystemExit(
        "Cache is missing clip_embed records required for this model/strategy benchmark. "
        "Rebuild cache with strict native assets enabled and conditioning checkpoints present."
    )


def _run_short_train(
    *,
    cfg,
    records: list[dict],
    steps: int,
) -> dict:
    trainer = Trainer(cfg)
    compute_device = resolve_compute_device()
    compute_dtype = resolve_compute_dtype(cfg)
    place_pipeline_on_device(
        trainer.pipeline,
        device=compute_device,
        dtype=compute_dtype,
        residency_strategy=str(trainer.weight_residency_strategy),
    )
    params = list(trainer.get_trainable_parameters())
    named = list(trainer.pipeline.get_named_trainable_parameters())
    opt_result = build_optimizer(
        params=params,
        named_params=named,
        optimizer_type=cfg.optimizer.type,
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
        weight_decay_filter=cfg.optimizer.weight_decay_filter,
        loraplus_lr_ratio=cfg.optimizer.loraplus_lr_ratio,
        module_lr_multipliers=cfg.adapter.lr_multipliers,
        allow_fallback=cfg.optimizer.allow_fallback,
        stochastic_rounding=cfg.optimizer.stochastic_rounding,
    )
    optimizer = opt_result.optimizer
    scheduler = build_scheduler(optimizer, warmup_steps=cfg.training.warmup_steps)
    rng = random.Random(cfg.training.seed)

    timings_ms: list[float] = []
    losses: list[float] = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    warmup_steps = 1
    measured_steps = max(1, int(steps))
    for step_index in range(warmup_steps + measured_steps):
        batch = sample_batch(
            records,
            int(cfg.training.batch_size),
            rng,
            masked_loss=bool(cfg.training.masked_loss),
        )
        batch = move_batch_to_device(
            batch,
            device=compute_device,
            dtype=compute_dtype,
        )
        optimizer.zero_grad(set_to_none=True)
        if compute_device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss, _ = trainer.compute_loss(batch)
        if torch.is_tensor(loss):
            loss.backward()
        optimizer.step()
        scheduler.step()
        if compute_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if step_index < warmup_steps:
            continue
        timings_ms.append(float(elapsed_ms))
        losses.append(float(loss.item()) if torch.is_tensor(loss) else float(loss))

    avg_step_ms = float(sum(timings_ms) / max(1, len(timings_ms)))
    vram_peak_mb = 0.0
    if torch.cuda.is_available():
        vram_peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    return {
        "trainer": trainer,
        "warmup_steps": warmup_steps,
        "timings_ms": timings_ms,
        "losses": losses,
        "p95_step_time_ms": _p95(timings_ms),
        "avg_step_time_ms": avg_step_ms,
        "step_1000_wall_clock_s": avg_step_ms,
        "vram_peak_mb": float(max(vram_peak_mb, current_vram_used_mb())),
    }


def _resolve_output_path(args: argparse.Namespace, default_name: str) -> Path:
    if str(args.out).strip():
        return Path(str(args.out)).resolve()
    out_dir = ROOT / "artifacts" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    return (out_dir / default_name).resolve()


def _ensure_cache(cfg) -> tuple[dict, float]:
    t0 = time.perf_counter()
    payload = build_cache(
        cfg.dataset.path,
        cfg.dataset.cache_path,
        max_cache_skip_ratio=cfg.dataset.max_cache_skip_ratio,
        cache_mode=cfg.dataset.cache_mode,
        cache_compression=cfg.dataset.cache_compression,
        fp8_text_encoder=cfg.dataset.fp8_text_encoder,
        clips_per_video=cfg.dataset.clips_per_video,
        tag_shuffle_variants=cfg.dataset.tag_shuffle_variants,
        partial_recovery=cfg.dataset.partial_recovery,
        mask_extension=cfg.dataset.mask_extension,
        native_encode=model_supports_native_cache_encoding(str(cfg.model.type), cfg),
        model_type=cfg.model.type,
        model_variant=cfg.model.params.variant,
        model_path=cfg.model.path,
        model_dtype=cfg.model.dtype,
        model_denoiser_subfolder=str(getattr(cfg.model.params, "denoiser_subfolder", "transformer")),
        native_max_frames=33,
        strict_native_assets=bool(cfg.model.params.strict_native_assets),
    )
    elapsed = max(1e-9, time.perf_counter() - t0)
    return payload, elapsed


def _cmd_run(args: argparse.Namespace, cfg) -> dict:
    cache_payload, cache_elapsed = _ensure_cache(cfg)
    records = list(cache_payload.get("records", []))
    if not records:
        raise SystemExit("Cache has no records.")
    _assert_native_i2v_clip_ready(cfg=cfg, records=records)
    bench = _run_short_train(cfg=cfg, records=records, steps=int(args.steps))
    trainer = bench["trainer"]
    t0 = time.perf_counter()
    preview = generate_preview(
        trainer=trainer,
        step=int(args.steps),
        output_dir=cfg.logging.output_dir,
        prompt=cfg.logging.sample_prompt,
        seed=cfg.logging.sample_seed,
        sample_name="benchmark_preview",
        sample_blocks_to_swap=cfg.logging.sample_blocks_to_swap,
        training_blocks_to_swap=cfg.training.blocks_to_swap,
        block_swap_mode=cfg.training.block_swap_mode,
        block_swap_backward=cfg.training.block_swap_backward,
        sample_cfg_scale=cfg.logging.sample_cfg_scale,
        sample_negative_prompt=cfg.logging.sample_negative_prompt,
        sample_solver=cfg.logging.sample_solver,
        sample_resolution=cfg.logging.sample_resolution,
        sample_frame_count=cfg.logging.sample_frame_count,
    )
    preview_elapsed = time.perf_counter() - t0
    metrics = {
        "p95_step_time_ms": float(bench["p95_step_time_ms"]),
        "step_1000_wall_clock_s": float(bench["step_1000_wall_clock_s"]),
        "cache_throughput_samples_per_s": float(
            int(cache_payload.get("num_records", len(records))) / max(1e-9, cache_elapsed)
        ),
        "time_to_first_preview_s": float(preview_elapsed),
        "peak_vram_mb": float(bench["vram_peak_mb"]),
    }
    return {
        "status": "ok",
        "profile_id": "sparse_moe_test_ref",
        "num_records": int(cache_payload.get("num_records", len(records))),
        "cache_elapsed_s": float(cache_elapsed),
        "short_train_steps": int(args.steps),
        "warmup_steps": int(bench["warmup_steps"]),
        "metrics": metrics,
        "preview": preview,
    }


def _cmd_cache_validate(args: argparse.Namespace, cfg) -> dict:
    cache_payload, _ = _ensure_cache(cfg)
    records_before = list(cache_payload.get("records", []))
    if not records_before:
        raise SystemExit("Cache has no records.")

    dataset_path = Path(cfg.dataset.path)
    media_files = sorted(
        [path for path in dataset_path.iterdir() if path.is_file() and path.suffix.lower() in _MEDIA_SUFFIXES]
    )
    if not media_files:
        raise SystemExit("Dataset has no media files.")
    sample_file = media_files[0]
    caption_path = sample_file.with_suffix(".txt")
    original_caption = caption_path.read_text(encoding="utf-8") if caption_path.exists() else ""
    try:
        before_embed = None
        sample_id = sample_file.stem
        for rec in records_before:
            if str(rec.get("sample_id", "")).startswith(sample_id):
                before_embed = _text_embed_scalar(rec.get("text_embed", 0.0))
                break
        caption_path.write_text((original_caption.strip() + ", drift_check\n").lstrip(", "), encoding="utf-8")
        cache_payload_after = build_cache(
            cfg.dataset.path,
            cfg.dataset.cache_path,
            max_cache_skip_ratio=cfg.dataset.max_cache_skip_ratio,
            cache_mode=cfg.dataset.cache_mode,
            cache_compression=cfg.dataset.cache_compression,
            fp8_text_encoder=cfg.dataset.fp8_text_encoder,
            clips_per_video=cfg.dataset.clips_per_video,
            tag_shuffle_variants=cfg.dataset.tag_shuffle_variants,
            partial_recovery=False,
            mask_extension=cfg.dataset.mask_extension,
            native_encode=model_supports_native_cache_encoding(str(cfg.model.type), cfg),
            model_type=cfg.model.type,
            model_variant=cfg.model.params.variant,
            model_path=cfg.model.path,
            model_dtype=cfg.model.dtype,
            model_denoiser_subfolder=str(getattr(cfg.model.params, "denoiser_subfolder", "transformer")),
            native_max_frames=33,
            strict_native_assets=bool(cfg.model.params.strict_native_assets),
        )
        after_embed = None
        for rec in cache_payload_after.get("records", []):
            if str(rec.get("sample_id", "")).startswith(sample_id):
                after_embed = _text_embed_scalar(rec.get("text_embed", 0.0))
                break
    finally:
        caption_path.write_text(original_caption, encoding="utf-8")

    cache_file = Path(cfg.dataset.cache_path)
    disk_bytes = int(cache_file.stat().st_size) if cache_file.exists() else 0
    return {
        "status": "ok",
        "sample_id": sample_id,
        "before_text_embed": before_embed,
        "after_text_embed": after_embed,
        "invalidation_detected": bool(before_embed != after_embed),
        "num_records": int(cache_payload_after.get("num_records", 0)),
        "estimated_disk_bytes": int(cache_payload_after.get("estimated_disk_bytes", 0)),
        "cache_file_bytes": int(disk_bytes),
    }


def _loss_curve(cfg, records: list[dict], *, mode: str, steps: int) -> list[float]:
    cfg_local = deepcopy(cfg)
    cfg_local.training.loss_weighting = str(mode)
    bench = _run_short_train(cfg=cfg_local, records=records, steps=steps)
    return [float(v) for v in bench["losses"]]


def _cmd_loss_weighting(args: argparse.Namespace, cfg) -> dict:
    cache = load_cache(cfg.dataset.cache_path) if Path(cfg.dataset.cache_path).exists() else _ensure_cache(cfg)[0]
    records = list(cache.get("records", []))
    if not records:
        raise SystemExit("Cache has no records.")
    _assert_native_i2v_clip_ready(cfg=cfg, records=records)
    steps = max(1, int(args.steps))
    uniform = _loss_curve(cfg, records, mode="uniform", steps=steps)
    min_snr = _loss_curve(cfg, records, mode="min_snr_gamma", steps=steps)
    return {
        "status": "ok",
        "steps": steps,
        "uniform": {
            "losses": uniform,
            "loss_mean": float(sum(uniform) / max(1, len(uniform))),
            "loss_last": float(uniform[-1]),
        },
        "min_snr_gamma": {
            "losses": min_snr,
            "loss_mean": float(sum(min_snr) / max(1, len(min_snr))),
            "loss_last": float(min_snr[-1]),
        },
    }


def _cmd_module_profile(args: argparse.Namespace, cfg) -> dict:
    cache = load_cache(cfg.dataset.cache_path) if Path(cfg.dataset.cache_path).exists() else _ensure_cache(cfg)[0]
    records = list(cache.get("records", []))
    if not records:
        raise SystemExit("Cache has no records.")
    _assert_native_i2v_clip_ready(cfg=cfg, records=records)
    base_trainer = Trainer(cfg)
    presets = sorted(base_trainer.pipeline.get_adapter_target_presets().keys())
    output: dict[str, dict[str, float]] = {}
    for preset in presets:
        cfg_local = deepcopy(cfg)
        cfg_local.adapter.target_preset = str(preset)
        cfg_local.adapter.rank = int(args.rank)
        bench = _run_short_train(cfg=cfg_local, records=records, steps=max(1, int(args.steps)))
        output[str(preset)] = {
            "p95_step_time_ms": float(bench["p95_step_time_ms"]),
            "peak_vram_mb": float(bench["vram_peak_mb"]),
        }
    return {
        "status": "ok",
        "rank": int(args.rank),
        "steps_per_preset": int(args.steps),
        "results": output,
    }


def _family_supports_quantized_frozen_weights(cfg) -> bool:
    """Probe whether the configured family implements quantized frozen weights."""
    try:
        provider = get_model_family_provider(str(cfg.model.type))
        if provider is None:
            return False
        model_cls = provider.require_pipeline_type()
        factory = getattr(model_cls, "from_training_config", None)
        pipeline = factory(cfg) if callable(factory) else model_cls(cfg.model)
        return bool(pipeline.supports_quantized_frozen_weights())
    except Exception:
        return False


def _cmd_loss_tolerance(args: argparse.Namespace, cfg) -> dict:
    cache = load_cache(cfg.dataset.cache_path) if Path(cfg.dataset.cache_path).exists() else _ensure_cache(cfg)[0]
    records = list(cache.get("records", []))
    if not records:
        raise SystemExit("Cache has no records.")
    steps = max(1, int(args.steps))
    baseline_losses = _loss_curve(cfg, records, mode=str(cfg.training.loss_weighting), steps=steps)
    cfg_flags = deepcopy(cfg)
    # Apply only memory features declared by the configured provider and record
    # the resolved surface in the report.
    fp8_applied = _family_supports_quantized_frozen_weights(cfg)
    if fp8_applied:
        cfg_flags.memory.frozen_weight_quantization = "fp8"
    cfg_flags.memory.weight_residency_strategy = "stream_disk"
    flagged_losses = _loss_curve(
        cfg_flags,
        records,
        mode=str(cfg_flags.training.loss_weighting),
        steps=steps,
    )
    baseline_mean = float(sum(baseline_losses) / max(1, len(baseline_losses)))
    flagged_mean = float(sum(flagged_losses) / max(1, len(flagged_losses)))
    delta_pct = (
        abs(flagged_mean - baseline_mean) / max(1e-9, abs(baseline_mean)) * 100.0
    )
    return {
        "status": "ok",
        "steps": steps,
        "fp8_frozen_weight_quantization_applied": bool(fp8_applied),
        "weight_residency_strategy": "stream_disk",
        "baseline_loss_mean": baseline_mean,
        "feature_flags_loss_mean": flagged_mean,
        "loss_delta_pct": float(delta_pct),
        "within_5pct_tolerance": bool(delta_pct <= 5.0),
    }


def main() -> int:
    args = _parse_args()
    if args.cmd == "nvme-overlap" or args.nvme_overlap:
        try:
            report = _cmd_nvme_overlap(args)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"nvme-overlap: {exc}") from exc
        _emit_nvme_overlap_report(report, _nvme_option(args, "out"))
        return 0

    register_builtin_components()
    cfg, runtime_policy_notes = load_runtime_config(
        args.config,
        entrypoint="benchmark",
    )
    emit_runtime_policy_notes(runtime_policy_notes)

    if args.cmd == "run":
        report = _cmd_run(args, cfg)
        default_name = "benchmark_latest.json"
    elif args.cmd == "cache-validate":
        report = _cmd_cache_validate(args, cfg)
        default_name = "cache_validation.json"
    elif args.cmd == "loss-weighting":
        report = _cmd_loss_weighting(args, cfg)
        default_name = "loss_weighting_compare.json"
    elif args.cmd == "module-profile":
        report = _cmd_module_profile(args, cfg)
        default_name = "target_module_profile.json"
    elif args.cmd == "loss-tolerance":
        report = _cmd_loss_tolerance(args, cfg)
        default_name = "loss_tolerance.json"
    else:
        raise SystemExit(f"Unknown command '{args.cmd}'.")

    out_path = _resolve_output_path(args, default_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report["runtime_policy"] = runtime_policy_summary(cfg)
    report["runtime_policy_notes"] = list(runtime_policy_notes)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report_path": str(out_path), **report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
