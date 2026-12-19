"""Preview runtime lifecycle helpers."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


@dataclass
class PreviewRuntimeContext:
    pipeline: Any
    previous_training: bool
    original_block_swap_state: dict[str, Any]
    live_residency_device: Any = None
    block_swap_overridden: bool = False
    adapter_merged: bool = False
    adapter_unmerged: bool = False
    vae_loaded: bool = False
    vae_unloaded: bool = False
    scaling_factor: float = 0.18215


def begin_preview_runtime(
    *,
    pipeline: Any,
    sample_blocks_to_swap: int,
    training_blocks_to_swap: int,
    block_swap_mode: str,
    block_swap_backward: bool,
) -> PreviewRuntimeContext:
    previous_training = True
    if hasattr(pipeline, "_is_training"):
        previous_training = bool(getattr(pipeline, "_is_training"))
    original_state = _snapshot_block_swap_state(pipeline)
    effective_training_blocks = _effective_training_blocks_to_swap(
        original_state, training_blocks_to_swap
    )
    if (
        original_state.get("block_swap_transfer_strategy") in {"routed_experts", "split_block"}
        and 0 <= int(sample_blocks_to_swap) < effective_training_blocks
    ):
        raise ValueError(
            "Training previews with intra-block routed/split swap must reuse the training swap count."
        )
    if (
        bool(original_state.get("stream_disk_direct_shards", False))
        and int(sample_blocks_to_swap) == 0
        and effective_training_blocks > 0
    ):
        raise ValueError(
            "Training previews with stream_disk_direct_shards=true cannot disable "
            "block swap (sample_blocks_to_swap=0); keep sample_blocks_to_swap >= 1 "
            "or reuse the training swap count."
        )
    pipeline.eval()
    live_device = original_state.get("bound_device")
    context = PreviewRuntimeContext(
        pipeline=pipeline,
        previous_training=previous_training,
        original_block_swap_state=original_state,
        live_residency_device=live_device,
        scaling_factor=float(pipeline.get_vae_scaling_factor()),
    )
    try:
        context.block_swap_overridden = _override_preview_block_swap(
            pipeline=pipeline,
            original_state=context.original_block_swap_state,
            live_device=live_device,
            sample_blocks_to_swap=sample_blocks_to_swap,
            training_blocks_to_swap=training_blocks_to_swap,
            block_swap_mode=block_swap_mode,
            block_swap_backward=block_swap_backward,
        )
    except Exception:
        try:
            _restore_block_swap_state(
                pipeline, original_state, live_device=live_device
            )
        except Exception:
            pass
        if previous_training:
            pipeline.train()
        raise
    return context


def activate_preview_runtime_assets(context: PreviewRuntimeContext) -> None:
    pipeline = context.pipeline
    if bool(pipeline.supports_adapter_merge_unmerge()):
        context.adapter_merged = bool(pipeline.merge_adapter())
    if bool(pipeline.supports_preview_latent_decode()):
        context.scaling_factor = float(pipeline.load_vae_to_gpu())
        context.vae_loaded = True


def restore_preview_runtime(context: PreviewRuntimeContext) -> None:
    pipeline = context.pipeline
    if bool(pipeline.supports_preview_latent_decode()):
        pipeline.unload_vae_from_gpu()
        context.vae_unloaded = True
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if bool(pipeline.supports_adapter_merge_unmerge()):
        context.adapter_unmerged = bool(pipeline.unmerge_adapter()) or bool(context.adapter_merged)
    if context.block_swap_overridden:
        _restore_block_swap_state(
            pipeline,
            context.original_block_swap_state,
            live_device=context.live_residency_device,
        )
    if context.previous_training:
        pipeline.train()


def _snapshot_block_swap_state(pipeline: Any) -> dict[str, Any]:
    state = pipeline.get_block_swap_state()
    if not isinstance(state, dict):
        return {"enabled": False}
    return dict(state)


def _effective_training_blocks_to_swap(
    original_state: dict[str, Any], training_blocks_to_swap: int
) -> int:
    snapshot_blocks = original_state.get("blocks_to_swap")
    if (
        original_state.get("enabled", True)
        and isinstance(snapshot_blocks, int)
        and not isinstance(snapshot_blocks, bool)
        and snapshot_blocks > 0
    ):
        return snapshot_blocks
    return int(training_blocks_to_swap)


def _build_weight_residency_kwargs(
    pipeline: Any,
    state: dict[str, Any],
    *,
    strategy: str,
    blocks_to_swap: int,
    mode: str,
    block_swap_backward: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "strategy": strategy,
        "blocks_to_swap": int(blocks_to_swap),
        "mode": mode,
        "block_swap_backward": bool(block_swap_backward),
    }
    params = inspect.signature(pipeline.set_weight_residency_strategy).parameters
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    def _maybe_set(param_name: str, value: Any) -> None:
        if value is not None and (param_name in params or accepts_var_kw):
            kwargs[param_name] = value

    resolved_strategy = str(strategy).strip().lower()
    transfer_strategy = state.get("block_swap_transfer_strategy")
    if transfer_strategy is not None:
        _maybe_set("block_swap_transfer_strategy", str(transfer_strategy))
    offload_dir = state.get("disk_offload_dir")
    if offload_dir is None:
        offload_dir = state.get("offload_dir")
    if offload_dir is not None and resolved_strategy == "stream_disk":
        _maybe_set("offload_dir", str(offload_dir))
    if "stream_disk_direct_shards" in state:
        _maybe_set(
            "stream_disk_direct_shards",
            bool(state.get("stream_disk_direct_shards", False))
            if resolved_strategy == "stream_disk"
            else False,
        )
    planner = state.get("block_residency_planner")
    if planner is not None:
        _maybe_set("block_residency_planner", str(planner))
    prefetch_depth = state.get("block_swap_prefetch_depth")
    if prefetch_depth is not None:
        _maybe_set("block_swap_prefetch_depth", int(prefetch_depth))
    priority = state.get("block_residency_priority")
    if priority is not None:
        _maybe_set("block_residency_priority", str(priority))
    execution_mode = state.get("weight_residency_execution_mode")
    if execution_mode is not None:
        _maybe_set("execution_mode", execution_mode)
    if "block_swap_adaptive_budget" in state:
        _maybe_set("block_swap_adaptive_budget", bool(state.get("block_swap_adaptive_budget", False)))
    if "block_swap_adaptive_target_free_gib" in state:
        _maybe_set(
            "block_swap_adaptive_target_free_gib",
            float(state.get("block_swap_adaptive_target_free_gib", 0.0)),
        )
    if "residency_exclusive_vram_ram" in state:
        _maybe_set("residency_exclusive_vram_ram", bool(state.get("residency_exclusive_vram_ram", False)))
    return kwargs


def _reapply_live_residency(
    pipeline: Any, *, live_device: Any, strategy: str
) -> None:
    if live_device is None:
        return
    place_fn = getattr(pipeline, "place_offloaded_modules", None)
    if callable(place_fn):
        place_fn(device=live_device, strategy=strategy)


def _restore_block_swap_state(
    pipeline: Any, state: dict[str, Any], *, live_device: Any = None
) -> None:
    if bool(pipeline.supports_weight_residency_strategy()):
        restored_strategy = str(state.get("weight_residency_strategy", "disabled"))
        kwargs = _build_weight_residency_kwargs(
            pipeline,
            state,
            strategy=restored_strategy,
            blocks_to_swap=int(state.get("blocks_to_swap", 0)),
            mode=str(state.get("mode", "sync")),
            block_swap_backward=bool(state.get("block_swap_backward", True)),
        )
        pipeline.set_weight_residency_strategy(**kwargs)
        _reapply_live_residency(
            pipeline,
            live_device=live_device,
            strategy=restored_strategy,
        )
        return
    if not bool(pipeline.supports_block_swap()):
        return
    if not state.get("enabled"):
        pipeline.set_block_swap(blocks_to_swap=0, mode="sync", block_swap_backward=True)
        return
    pipeline.set_block_swap(
        blocks_to_swap=int(state.get("blocks_to_swap", 0)),
        mode=str(state.get("mode", "sync")),
        block_swap_backward=bool(state.get("block_swap_backward", True)),
    )


def _override_preview_block_swap(
    *,
    pipeline: Any,
    original_state: dict[str, Any],
    live_device: Any = None,
    sample_blocks_to_swap: int,
    training_blocks_to_swap: int,
    block_swap_mode: str,
    block_swap_backward: bool,
) -> bool:
    supports_weight_residency = bool(pipeline.supports_weight_residency_strategy())
    supports_block_swap = bool(pipeline.supports_block_swap())
    effective_training_blocks = _effective_training_blocks_to_swap(
        original_state, training_blocks_to_swap
    )
    if (
        int(sample_blocks_to_swap) >= 0
        and effective_training_blocks > int(sample_blocks_to_swap)
        and supports_weight_residency
    ):
        original_strategy = str(
            original_state.get("weight_residency_strategy", "block_swap")
        )
        override_strategy = (
            "disabled" if int(sample_blocks_to_swap) == 0 else original_strategy
        )
        kwargs = _build_weight_residency_kwargs(
            pipeline,
            original_state,
            strategy=override_strategy,
            blocks_to_swap=int(sample_blocks_to_swap),
            mode=str(block_swap_mode),
            block_swap_backward=bool(block_swap_backward),
        )
        pipeline.set_weight_residency_strategy(**kwargs)
        _reapply_live_residency(
            pipeline,
            live_device=live_device,
            strategy=override_strategy,
        )
        return True
    if (
        int(sample_blocks_to_swap) >= 0
        and effective_training_blocks > int(sample_blocks_to_swap)
        and supports_block_swap
    ):
        pipeline.set_block_swap(
            blocks_to_swap=int(sample_blocks_to_swap),
            mode=str(block_swap_mode),
            block_swap_backward=bool(block_swap_backward),
        )
        return True
    return False
