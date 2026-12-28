"""One-device adapter training and inference runtime for MAGI-2 Preview.

The architecture and checkpoint naming follow SandAI's Apache-2.0 reference
implementation vendored under :mod:`mirai.vendors.magi2_preview`. Heavy runtime
imports remain lazy so the rest of Mirai is usable without them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields, replace
from itertools import accumulate
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

from mirai.core.inference.cfg_schedule import CfgSchedule
from mirai.core.inference.conditioning import (
    IMAGE_TO_VIDEO,
    TEXT_TO_VIDEO,
    InferenceConditioningRequest,
    PreparedInferenceConditioning,
)
from mirai.core.inference.diffusion_cache import BlockResidualReplay, DiffusionPredictionCache, residual_cache_range
from mirai.core.models.magi2_preview.tiled_attention import training_window

from mirai.core.models.base import (
    MemoryFeatureCapabilities,
    ModelExtensionCapabilities,
    SyntheticBatchSpec,
)
from mirai.core.models.magi2_preview.conditioning import Magi2ImageReferences, encode_image_references
from mirai.core.models.magi2_preview.quantized_experts import (
    MAGI2_FUSED_GGUF_FORMATS,
    MAGI2_PACKED_EXPERT_FORMATS,
    MAGI2_ROUTED_EXPERT_TENSORS,
    Magi2Nf4ExpertStore,
    iter_magi2_moe_layers,
    magi2_expert_store,
)
from mirai.core.models.magi2_preview.refiner import (
    MAGI2_REFINER_OUTPUT_FPS,
    MAGI2_REFINER_SUBFOLDER,
    Magi2RefineSettings,
)
from mirai.core.models.magi2_preview.refiner_attention import (
    MAGI2_REFINER_ATTENTION_BACKEND_DEFAULT,
    Magi2RefinerAttentionUnsupported,
    normalize_refiner_attention_backend,
)
from mirai.core.models.magi2_preview.refiner_cuda_graph import (
    Magi2RefinerGraphMode,
    parse_refiner_cuda_graph_mode,
)
from mirai.core.models.native_video import DecodedMedia, JointMediaLatents, NativeVideoPipeline, VideoLatentLayout
from mirai.core.models.providers import (
    FamilyGenerationDefaults,
    ModelFamilyProvider,
    NativeCacheEncoderConfig,
    register_model_family_provider,
)
from mirai.core.moe.routing.contracts import SparseMoECapabilities
from mirai.core.moe.runtime.specs import (
    ExpertTensorSpec,
    MoEOptimizationPolicy,
    validate_expert_tensor_specs,
)
from mirai.core.moe.runtime.expert_transfer_profile import (
    load_expert_transfer_profile,
    validate_expert_transfer_profile_identity,
)
from mirai.core.training.residency.block_swap import BlockSwapManager, RoutedSwapRegion
from mirai.core.training.residency.device_placement import WeightResidencyExecutionMode
from mirai.core.training.residency.tensor_residency import (
    move_tensors_outside_modules,
    move_trainable_tensors,
)
from mirai.core.training.runtime.compilation import CompilationRegion


# Hidden width of the Qwen3.5 text encoder shipped with the MAGI-2 snapshot;
# ``ModelConfig.text_in_channels`` in the released architecture JSON.
MAGI2_TEXT_EMBED_WIDTH = 5120

# The vendored ``TransformerBlock`` carries a single whole-block recompute flag,
# so the family implements only the "off" family and "standard".
MAGI2_GRADIENT_CHECKPOINTING_OFF = frozenset({"off", "false", "none", "0", ""})
MAGI2_GRADIENT_CHECKPOINTING_ON = frozenset({"standard", "on", "true", "1"})

# Flow-UniPC defaults to a single batched conditional/unconditional forward.
MAGI2_NATIVE_SOLVER = "unipc"
MAGI2_NATIVE_CFG_MODE = "batched"
MAGI2_RELEASED_PREVIEW_WIDTH = 896
MAGI2_RELEASED_PREVIEW_HEIGHT = 512
MAGI2_RELEASED_FRAMES = 249
MAGI2_RELEASED_PREVIEW_STEPS = 100
MAGI2_RELEASED_PREVIEW_CFG_SCALE = 5.0
# A Turbo VAE middle window carries two context latents in addition to its
# configured step. Bound that complete window from the latent geometry while
# preserving the released 7/7 schedule for the preview grid and smaller inputs.
MAGI2_VAE_MAX_WINDOW_VOLUME = 32_640

# The audio placeholder is drawn from a family-owned stream rather than from the
# latent-noise stream the training loop seeds, so the two draws stay independent
# of each other's shapes and call counts.
MAGI2_AUDIO_NOISE_SEED_OFFSET = 20_011


def _valid_audio_tokens(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= -1


def resolve_magi2_audio_tokens(configured: int, latent_frames: int) -> int:
    """Only -1 selects the frame-derived length. Zero requests an empty track."""
    if not _valid_audio_tokens(configured):
        raise ValueError("MAGI-2 audio_tokens must be -1 (auto) or a nonnegative integer.")
    return (latent_frames - 1) * 8 + 1 if configured == -1 else configured

# The preview transformer is positioned on a 25 fps timeline sampled at
# temporal stride 8 (``vae_stride[0] = 8``, ``time_pos_fps = 25 / 8 = 3.125``),
# so a frame request is expressed on that 25 fps timeline. The preview-only
# decode is half-rate: the Turbo VAE expands T latent frames into 4 * (T - 1) +
# 1 physical frames, which play back as the requested duration at 12.5 fps.
# Upstream reaches 25 fps by running the refiner, which interpolates the latent
# to 2T - 1 frames before its own denoise; that stage is not part of this
# preview-only path.
MAGI2_REQUEST_FPS = 25.0
MAGI2_NATIVE_OUTPUT_FPS = 12.5

# Generation envelope of the single-GPU sampling path, in latent frames. T=32
# is the horizon the preview model is trained for: it is exactly the ten
# seconds upstream resolves for its own default request. Larger T is refiner
# space rather than a longer preview - the refiner, not a longer preview,
# produces T=63 - and sampling the preview there collapses to flat output.
# Minimum supported sequence length floor. Both bounds constrain generation
# only; training forwards accept any representable latent length.
MAGI2_MIN_SAMPLING_LATENT_FRAMES = 8
MAGI2_MAX_SAMPLING_LATENT_FRAMES = 32

# Routed expert formats are independent of companion projection packing.
MAGI2_FROZEN_WEIGHT_QUANTIZATION_FORMATS = MAGI2_PACKED_EXPERT_FORMATS
MAGI2_NF4_BLOCKSIZE = 64


def _magi2_request_frames(latent_frames: int) -> int:
    """Requested frames on the 25 fps timeline for ``latent_frames`` latents."""
    return 8 * (int(latent_frames) - 1) + 1


def _magi2_decoded_frames(latent_frames: int) -> int:
    """Physical frames the Turbo VAE decodes from ``latent_frames`` latents."""
    return 4 * (int(latent_frames) - 1) + 1


def resolve_magi2_vae_decode_chunk_size(
    *,
    latent_frames: int,
    latent_height: int,
    latent_width: int,
    released_chunk_size: int,
    requested_chunk_size: int = 0,
) -> int:
    """Choose a deterministic temporal window that bounds decoder activations.

    The vendored decoder adds one context latent on each side of a middle
    window.  Its peak is therefore governed by ``H * W * (step + 2)`` rather
    than by decoded output size.  An explicit positive request wins; zero keeps
    the released window where it fits and shrinks only large spatial grids.
    """

    frames = int(latent_frames)
    height = int(latent_height)
    width = int(latent_width)
    released = int(released_chunk_size)
    requested = int(requested_chunk_size)
    if frames < 1 or height < 1 or width < 1:
        raise ValueError("MAGI-2 VAE latent dimensions must all be >= 1.")
    if released < 1:
        raise ValueError("MAGI-2 released VAE chunk size must be >= 1.")
    if requested < 0:
        raise ValueError("MAGI-2 requested VAE chunk size must be >= 0.")
    if requested > 0:
        return requested
    safe_step = max(
        1,
        MAGI2_VAE_MAX_WINDOW_VOLUME // (height * width) - 2,
    )
    return min(released, safe_step)


MAGI2_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
    "attn_only": (".attention.linear_qkv", ".attention.linear_proj"),
    "attn_router": (
        ".attention.linear_qkv",
        ".attention.linear_proj",
        ".mlp.moe_mlp.gate",
    ),
    "attn_router_routed_experts": (
        ".attention.linear_qkv",
        ".attention.linear_proj",
        ".mlp.moe_mlp.gate",
    ),
}


class LowRankWeight(nn.Module):
    """Shape-preserving LoRA parametrization for MAGI-2 packed weights."""

    def __init__(self, shape: tuple[int, ...], *, rank: int, alpha: float) -> None:
        super().__init__()
        if len(shape) < 2:
            raise ValueError("MAGI-2 LoRA targets must have at least two dimensions.")
        self.shape = tuple(int(v) for v in shape)
        self.rows = int(torch.tensor(self.shape[:-1]).prod().item())
        self.cols = int(self.shape[-1])
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.runtime_scale = 1.0
        self.lora_a = nn.Parameter(torch.empty(self.rank, self.cols))
        self.lora_b = nn.Parameter(torch.zeros(self.rows, self.rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)

    def resolve_lora_scale(self) -> tuple[float, float]:
        return float(self.scale), float(self.runtime_scale)

    def forward(self, base: torch.Tensor) -> torch.Tensor:
        if base.numel() == 0:
            raise RuntimeError("Packed MAGI-2 adapters use activation-space execution.")
        delta = (self.lora_b @ self.lora_a).reshape(self.shape)
        return base + delta.to(dtype=base.dtype) * self.scale * self.runtime_scale


@dataclass(frozen=True)
class Magi2RuntimeOptions:
    config_path: str
    audio_tokens: int = -1
    refiner_config_path: str = ""
    refiner_subfolder: str = MAGI2_REFINER_SUBFOLDER
    refiner_attention_backend: str = MAGI2_REFINER_ATTENTION_BACKEND_DEFAULT
    refiner_query_chunk_size: int = 0
    refiner_head_chunk_size: int = 0
    refiner_cpu_activations: bool = False
    refiner_strict_parity: bool = False
    refiner_weight_quantization: str = "none"
    refiner_cuda_graph: Magi2RefinerGraphMode = Magi2RefinerGraphMode.OFF
    refiner_block_swap_mode: str = "sync"
    vae_decode_chunk_size: int = 0
    vae_decode_tile_size: int = 0
    vae_decode_tile_overlap: int = 4

    def __post_init__(self) -> None:
        if not _valid_audio_tokens(self.audio_tokens):
            raise ValueError("MAGI-2 audio_tokens must be -1 (auto) or a nonnegative integer.")
        if type(self.refiner_head_chunk_size) is not int or self.refiner_head_chunk_size < 0:
            raise ValueError(
                "MAGI-2 family_params.refiner_head_chunk_size must be a nonnegative integer."
            )
        if type(self.refiner_cpu_activations) is not bool:
            raise ValueError(
                "MAGI-2 family_params.refiner_cpu_activations must be a boolean."
            )


@dataclass(frozen=True)
class Magi2ResidencyRequest:
    """The block-residency policy the family was configured with.

    Captured at configuration time so the refiner stage can stream its own
    layers under exactly the policy the preview transformer runs under, rather
    than re-deriving one from config it does not own.
    """

    enabled: bool
    blocks_to_swap: int
    mode: str
    block_residency_planner: str
    block_swap_prefetch_depth: int
    block_residency_priority: str
    block_swap_transfer_strategy: str
    offload_dir: str | None
    block_swap_adaptive_budget: bool = False
    block_swap_adaptive_target_free_gib: float = 0.0
    residency_exclusive_vram_ram: bool = False


class _InferenceStageProfiler:
    stages = ("attention", "moe", "block_swap")

    def __init__(self, device, units):
        from time import perf_counter

        self.device = device if device is not None and device.type == "cuda" else None
        self.clock = self._event if self.device else perf_counter
        self.handles = []
        self.layer_count = len(units)
        self.reset()
        try:
            for _, layer in units:
                self._attach(layer.attention, "attention")
                self._attach(layer.mlp, "moe")
        except BaseException:
            self.close()
            raise

    def _event(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def _attach(self, module, stage):
        starts = []

        def begin(_module, _args):
            starts.append(self.clock())

        def end(_module, _args, _output):
            if starts:
                self.finish(stage, starts.pop())

        self.handles.append(module.register_forward_pre_hook(begin))
        self.handles.append(module.register_forward_hook(end, always_call=True))

    def finish(self, stage, start, *, count=True):
        end = self.clock()
        if count:
            self.calls[stage] += 1
        if self.device:
            self.pending.append((stage, start, end))
        else:
            self.seconds[stage] += end - start

    def reset(self):
        self.seconds = dict.fromkeys(self.stages, 0.0)
        self.calls = dict.fromkeys(self.stages, 0)
        self.pending = []

    def snapshot(self):
        pending = []
        for stage, start, end in self.pending:
            if end.query() and start.query():
                self.seconds[stage] += start.elapsed_time(end) / 1000
            else:
                pending.append((stage, start, end))
        self.pending = pending
        return dict(enabled=True, backend="cuda_events" if self.device else "cpu_perf_counter",
                    layer_count=self.layer_count,
                    **{f"{stage}_calls": self.calls[stage] for stage in self.stages},
                    **{f"{stage}_seconds": self.seconds[stage] for stage in self.stages})

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending.clear()


class Magi2PreviewPipeline(nn.Module, NativeVideoPipeline):
    """Native MAGI-2 denoiser with host-resident block streaming."""

    supports_native_cfg_schedule = True
    supports_native_diffusion_cache = True
    supports_packed_stream_ring_options = True
    native_block_sparse_cfg_modes = ("batched",)
    rhymeflow_cfg_modes = ("batched",)
    rhymeflow_default_cfg_mode = "batched"

    def sample_native_rhymeflow(self, **kwargs):
        if getattr(self, "_sampler_graph_mode", "off") != "off":
            raise ValueError("MAGI sampler graph does not support RhymeFlow.")
        from mirai.core.models.magi2_preview.rhymeflow import sample_magi2_rhymeflow

        return sample_magi2_rhymeflow(self, **kwargs)

    def configure_sparse_attention(self, policy) -> None:
        if getattr(self, "_attention_tile_size", 0):
            raise ValueError("MAGI-2 sparse attention conflicts with attention_tile_size.")
        if policy.mode == "basa":
            from mirai.core.models.magi2_preview.basa import bind_magi2_basa
            bind_magi2_basa(self.transformer, policy)
            return
        if policy.mode not in {"ab_sparse", "hva", "spade"}:
            raise ValueError("Unsupported MAGI-2 sparse attention policy.")
        if (str(getattr(self.model_config, "attention_backend", "auto")).strip().lower() != "auto"
                or getattr(self, "_sampler_graph_mode", "off") != "off"):
            raise ValueError("MAGI-2 block-sparse attention requires the automatic backend and sampler graph off.")
        from mirai.core.models.magi2_preview.basa import bind_magi2_block_sparse
        bind_magi2_block_sparse(self.transformer, policy)

    def block_sparse_attention_run(self, seed):
        from mirai.core.models.magi2_preview.basa import bind_magi2_block_sparse_run
        return bind_magi2_block_sparse_run(self.transformer, seed, pipeline=self)
    # Class-level defaults so every policy seam answers identically before
    # __init__ has run, which is how the weightless contract probes reach them.
    _refiner: Any | None = None
    _refine_settings: "Magi2RefineSettings | None" = None
    _residency_request: "Magi2ResidencyRequest | None" = None
    _refiner_residency_request: "Magi2ResidencyRequest | None" = None
    _expert_stores: "dict[str, Magi2Nf4ExpertStore]" = {}
    _packed_companion_linears: tuple[nn.Module, ...] = ()
    _packed_norms: tuple[nn.Module, ...] = ()
    _companion_weight_quantization = "none"
    _router_int8_enabled = False
    _routing_collapse: Any | None = None
    _last_diagnostics: "dict[str, float]" = {}

    def __init__(
        self,
        model_config: Any,
        memory_config: Any | None = None,
        *,
        seed: int | None = None,
        inference_config: Any | None = None,
    ) -> None:
        super().__init__()
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import validate_gds_options

        self.model_config = model_config
        self._packed_stream_backend = getattr(memory_config, "packed_stream_backend", "auto")
        self._packed_stream_gds_batch_depth = getattr(memory_config, "packed_stream_gds_batch_depth", 0)
        self._packed_stream_gds_vram_lookahead_slots = getattr(
            memory_config, "packed_stream_gds_vram_lookahead_slots", 0
        )
        self._packed_stream_gds_allow_compat = getattr(memory_config, "packed_stream_gds_allow_compat", False)
        validate_gds_options(
            self._packed_stream_backend, self._packed_stream_gds_batch_depth,
            self._packed_stream_gds_vram_lookahead_slots, self._packed_stream_gds_allow_compat,
        )
        self._packed_stream_cache_bytes = int(float(getattr(memory_config, "packed_stream_cache_gib", 0)) * 1024**3)
        self._packed_stream_prefetch_depth = int(getattr(memory_config, "packed_stream_prefetch_depth", 0))
        self._packed_stream_backward_oracle_depth = int(
            getattr(memory_config, "packed_stream_backward_oracle_depth", 0)
        )
        self._packed_backward_bytes = int(getattr(memory_config, "packed_stream_backward_budget_mib", 0)) << 20
        self._packed_stream_timestep_warmup_bins = int(
            getattr(memory_config, "packed_stream_timestep_warmup_bins", 0)
        )
        self._packed_stream_online_lookahead_rank = int(
            getattr(memory_config, "packed_stream_online_lookahead_rank", 0)
        )
        self._packed_stream_overlap_telemetry = bool(
            getattr(memory_config, "packed_stream_overlap_telemetry", False)
        )
        self._packed_stream_persistent_wave_arena = bool(
            getattr(memory_config, "packed_stream_persistent_wave_arena", False)
        )
        self._packed_stream_readv_slot_bank = bool(getattr(memory_config, "packed_stream_readv_slot_bank", False))
        self._packed_stream_native_victim_select = bool(getattr(memory_config, "packed_stream_native_victim_select", False))
        self._packed_stream_zero_copy_reads = bool(
            getattr(memory_config, "packed_stream_zero_copy_reads", False)
        )
        self._packed_stream_io_uring_flags = tuple(
            getattr(memory_config, "packed_stream_io_uring_flags", ()) or ()
        )
        self._packed_stream_write_combined_staging = bool(
            getattr(memory_config, "packed_stream_write_combined_staging", False)
        )
        self._packed_stream_cuda_batch_copy = bool(
            getattr(memory_config, "packed_stream_cuda_batch_copy", False)
        )
        self._packed_stream_cache_eviction = str(
            getattr(memory_config, "packed_stream_cache_eviction", "lru") or "lru"
        ).strip().lower()
        self._packed_stream_cache_pin_layers = getattr(memory_config, "packed_stream_cache_pin_layers", 0)
        self._packed_stream_cache_pinned_fraction = float(
            getattr(memory_config, "packed_stream_cache_pinned_fraction", 0.0)
        )
        self._packed_lossless_pages = getattr(memory_config, "packed_stream_lossless_pages", False)
        self._packed_adaptive_backward = getattr(memory_config, "packed_stream_adaptive_backward", False)
        self._packed_share_host_runs = getattr(memory_config, "packed_stream_share_host_runs", False)
        self._packed_stream_cache_exclusive_vram = bool(
            getattr(memory_config, "residency_exclusive_vram_ram", False)
        )
        self._moe_device_group_offsets = bool(
            getattr(memory_config, "moe_device_group_offsets", False)
        )
        self._training_prefetch_runtime = None
        self._layer_pingpong = str(getattr(memory_config, "weight_residency_strategy", "")).strip().lower() == "layer_pingpong"
        self._stream_expert_artifact = getattr(memory_config, "weight_residency_strategy", "disabled") == "stream_disk"
        self._retain_mapped_expert_buffers = (
            self._stream_expert_artifact
            and self._packed_stream_backend in {"auto", "staged"}
        )
        # The frozen-weight storage decision is read before the checkpoint is
        # touched: packing the routed experts is only a host-memory saving if the
        # released BF16 stack is never materialized in the first place.
        self._frozen_weight_quantization = str(
            getattr(memory_config, "frozen_weight_quantization", "none") or "none"
        ).strip().lower()
        self._quantize_experts_on_load = bool(
            getattr(memory_config, "quantize_experts_on_load", False)
        )
        self._expert_fused_iq1 = getattr(memory_config, "expert_fused_iq1", False)
        if type(self._expert_fused_iq1) is not bool:
            raise ValueError("memory.expert_fused_iq1 must be a boolean.")
        self._expert_quantization_rotation = str(
            getattr(model_config.params, "expert_quantization_rotation", "off") or "off"
        ).strip().lower()
        if self._expert_quantization_rotation not in {"off", "hadamard", "learned"}:
            raise ValueError("model.params.expert_quantization_rotation must be 'off', 'hadamard', or 'learned'.")
        self._packed_expert_state_path = str(
            getattr(memory_config, "frozen_weight_packed_state_path", "") or ""
        ).strip()
        self._expert_precision_plan_path = str(getattr(memory_config, "expert_precision_plan_path", "") or "").strip()
        self._packed_pinned_host_layers = getattr(memory_config, "packed_pinned_host_layers", None)
        self._packed_host_ring_slots = getattr(memory_config, "packed_host_ring_slots", 2)
        self._packed_vram_resident_layers = getattr(memory_config, "packed_vram_resident_layers", 0)
        self._packed_vram_budget_gib = getattr(memory_config, "packed_vram_budget_gib", 0.0)
        self._resolved_packed_vram_resident_layers = 0
        if self._layer_pingpong and (not self._packed_expert_state_path or self._packed_vram_budget_gib):
            raise ValueError("layer_pingpong requires a packed artifact and an explicit resident prefix.")
        if not self._layer_pingpong and (self._packed_vram_resident_layers or self._packed_vram_budget_gib) and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring", "gds"}
        ):
            raise ValueError("MAGI-2 packed VRAM pinning requires stream_disk, a packed artifact and a range reader.")
        if self._expert_precision_plan_path and self._packed_expert_state_path:
            raise ValueError("MAGI-2 precision plans require a source checkpoint without a packed expert artifact.")
        self._nf4_blocksize = int(
            getattr(memory_config, "quantization_block_size", MAGI2_NF4_BLOCKSIZE)
        )
        self._nvfp4_scale_rule = str(getattr(memory_config, "nvfp4_scale_rule", "standard"))
        if self._nvfp4_scale_rule != "standard" and self._frozen_weight_quantization != "nvfp4":
            raise ValueError("MAGI-2 adaptive NVFP4 scaling requires NVFP4 expert weights.")
        self._expert_stores: dict[str, Magi2Nf4ExpertStore] = {}
        self._packed_companion_linears: tuple[nn.Module, ...] = ()
        self._applied_expert_precision_plan = ""
        self._moe_optimization_policy = MoEOptimizationPolicy()
        self._moe_token_chunk_policy: Any | None = None
        # Armed only by inference.expert_feature_cache; None keeps the MoE seam
        # exactly as the memory policy resolved it.
        self._expert_feature_cache: Any = None
        self._inference_decoupled_topk_schedule: Any | None = None
        self._inference_decoupled_topk_telemetry: dict[str, Any] = {}
        self._inference_decoupled_topk_timestep_bucket: float | None = None
        if inference_config is not None and (
            int(getattr(inference_config, "moe_inference_topk", 0))
            or int(getattr(inference_config, "moe_inference_norm_topk", 0))
            or str(getattr(inference_config, "moe_inference_topk_schedule", "") or "").strip()
        ):
            from mirai.core.models.magi2_preview.inference_topk import (
                parse_moe_inference_topk_schedule,
            )

            try:
                self._inference_decoupled_topk_schedule = parse_moe_inference_topk_schedule(
                    str(getattr(inference_config, "moe_inference_topk_schedule", "") or ""),
                    moe_inference_topk=int(getattr(inference_config, "moe_inference_topk", 0)),
                    moe_inference_norm_topk=int(getattr(inference_config, "moe_inference_norm_topk", 0)),
                )
            except ValueError as exc:
                raise ValueError(f"Invalid MAGI-2 inference decoupled top-k configuration: {exc}") from exc
        family = dict(getattr(model_config.params, "family_params", {}) or {})
        self._audio_vae_path = family.get("audio_vae_path", "")
        self._audio_vae = None
        self._paged_graph_input_workspace_pages = family.get("paged_graph_input_workspace_pages", 0)
        if type(self._paged_graph_input_workspace_pages) is not int or self._paged_graph_input_workspace_pages < 0:
            raise ValueError("MAGI-2 paged_graph_input_workspace_pages must be a non-negative integer.")
        self._sampler_graph_mode = family.get("sampler_graph", "off")
        self._block_residual_cache = residual_cache_range(family.get("block_residual_cache"))
        self._triton_rope = family.get("triton_rope", False)
        if type(self._triton_rope) is not bool:
            raise ValueError("MAGI-2 triton_rope must be a boolean.")
        self._attention_tile_size = family.get("attention_tile_size", 0)
        self._training_attention_window = training_window(family.get("training_attention_window"))
        if type(self._attention_tile_size) is not int or not 0 <= self._attention_tile_size <= 1024:
            raise ValueError("MAGI-2 attention_tile_size must be an integer in [0, 1024].")
        graph_pinned_gib = family.get("sampler_graph_pinned_gib", 0.0)
        if self._sampler_graph_mode not in ("off", "required"):
            raise ValueError("MAGI-2 sampler_graph must be 'off' or 'required'.")
        if self._sampler_graph_mode != "off" and self._inference_decoupled_topk_schedule is not None:
            raise ValueError("MAGI-2 inference decoupled top-k is incompatible with Magi2PreparedTransformerGraph.")
        if (type(graph_pinned_gib) not in (int, float) or not math.isfinite(graph_pinned_gib)
                or graph_pinned_gib < 0
                or (self._sampler_graph_mode == "required") != (graph_pinned_gib > 0)):
            raise ValueError("MAGI-2 sampler_graph requires a positive sampler_graph_pinned_gib budget.")
        host_limit = float(getattr(memory_config, "max_pinned_host_gib", 12.0))
        if graph_pinned_gib > host_limit:
            raise ValueError("MAGI-2 sampler graph pinned budget exceeds memory.max_pinned_host_gib.")
        self._refiner_graph_host_limits = (
            host_limit, float(getattr(memory_config, "minimum_system_memory_gib", 0.0)),
        )
        self._sampler_graph_pinned_bytes = int(graph_pinned_gib * 1024**3)
        if graph_pinned_gib and self._sampler_graph_pinned_bytes <= 0:
            raise ValueError("MAGI-2 sampler graph pinned budget must hold at least one byte.")
        if self._nvfp4_scale_rule != "standard" and (
            self._expert_precision_plan_path
            or any(family.get(key) for key in (
                "expert_pruning_plan_path", "expert_consolidation_plan_path",
                "expert_shared_basis_rank", "expert_mixture_basis_rank",
            ))
        ):
            raise ValueError("MAGI-2 adaptive NVFP4 scaling requires uniform expert packing without transforms.")
        self._expert_router_backend = family.get("expert_router_backend", "torch")
        if self._expert_router_backend not in ("torch", "triton"):
            raise ValueError("MAGI-2 expert_router_backend must be 'torch' or 'triton'.")
        staging_gib = family.get("expert_pinned_staging_gib")
        if staging_gib is not None and (type(staging_gib) not in {int, float} or not 0 <= staging_gib <= 6):
            raise ValueError("MAGI-2 expert_pinned_staging_gib must be between 0 and 6.")
        if staging_gib is not None and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
        ):
            raise ValueError("MAGI-2 expert_pinned_staging_gib requires host-backed packed artifact streaming.")
        self._packed_stream_staging_bytes = None if staging_gib is None else int(staging_gib * 1024**3)
        self._expert_read_gap_bytes = family.get("expert_read_gap_bytes", 0)
        self._expert_ready_window = family.get("expert_ready_window", 0)
        self._ready_surrogate = None
        if family.get("inference_ready_surrogate") is not None:
            from .grouped_moe import ready_surrogate_policy

            self._ready_surrogate = ready_surrogate_policy(family["inference_ready_surrogate"])
            if self._sampler_graph_mode != "off":
                raise ValueError("MAGI-2 inference_ready_surrogate requires sampler_graph off.")
        if type(self._expert_ready_window) is not int or self._expert_ready_window not in (0, *range(2, 33)):
            raise ValueError("MAGI-2 expert_ready_window must be 0 or an integer in [2, 32].")
        if (self._expert_ready_window or self._ready_surrogate) and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_cache_bytes <= 0
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
        ):
            raise ValueError("MAGI-2 expert_ready_window or inference_ready_surrogate requires a cached host-backed packed stream.")
        if self._packed_lossless_pages and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_backend != "staged"
        ):
            raise ValueError("MAGI-2 packed_stream_lossless_pages requires a staged packed artifact.")
        if type(self._expert_read_gap_bytes) is not int or not 0 <= self._expert_read_gap_bytes <= 32 * 1024**2:
            raise ValueError("MAGI-2 expert_read_gap_bytes must be an integer in [0, 33554432].")
        if self._expert_read_gap_bytes and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_cache_bytes <= 0
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
        ):
            raise ValueError("MAGI-2 expert_read_gap_bytes requires a cached host-backed packed stream.")
        predictor_mode = getattr(memory_config, "expert_prefetch_predictor_mode", "off")
        self._grouter_prefetch = predictor_mode == "grouter"
        if predictor_mode == "online":
            self._packed_stream_online_lookahead_rank = 16
        self._expert_prefetch_lookahead = 1 if predictor_mode == "residual" else family.get("expert_prefetch_lookahead", 0)
        if type(self._expert_prefetch_lookahead) is not int or self._expert_prefetch_lookahead not in (0, 1, 2):
            raise ValueError("MAGI-2 expert_prefetch_lookahead must be 0, 1, or 2.")
        if self._expert_prefetch_lookahead:
            host_lookahead = (
                self._packed_stream_backend in {"staged", "direct_io", "io_uring"}
                and self._packed_stream_cache_bytes > 0
            )
            gds_lookahead = (
                self._packed_stream_backend == "gds"
                and getattr(self, "_packed_stream_gds_vram_lookahead_slots", 0) > 0
            )
            if (
                not self._stream_expert_artifact or not self._packed_expert_state_path
                or not (host_lookahead or gds_lookahead)
            ):
                raise ValueError(
                    "MAGI-2 expert lookahead requires a host-backed packed stream and a positive host cache, "
                    "or GDS packed streaming with positive VRAM lookahead slots."
                )
        self._expert_contextual_lookahead = family.get("expert_contextual_lookahead", False)
        if type(self._expert_contextual_lookahead) is not bool or (
            self._expert_contextual_lookahead and not self._packed_stream_online_lookahead_rank
        ):
            raise ValueError("MAGI-2 expert_contextual_lookahead requires a boolean and positive online lookahead rank when enabled.")
        training_prefetch_enabled = any((
            self._packed_stream_backward_oracle_depth,
            self._packed_stream_timestep_warmup_bins,
            self._grouter_prefetch,
            self._packed_stream_online_lookahead_rank,
        ))
        if training_prefetch_enabled and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_cache_bytes <= 0
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
        ):
            raise ValueError("MAGI-2 training prefetch requires a host-backed packed stream and a positive host cache.")
        self._compact_expert_lora = family.get("expert_compact_lora", False)
        from .expert_lora import expert_lora_options

        self._expert_lora_basis, self._expert_lora_update_interval = expert_lora_options(family)
        self._expert_lora_overlap = family.get("expert_lora_overlap", False)
        self._shared_expert_overlap = False if self._layer_pingpong else family.get("shared_expert_overlap", False)
        if type(self._shared_expert_overlap) is not bool or (
            self._shared_expert_overlap and self._packed_stream_prefetch_depth <= 0
        ):
            raise ValueError("MAGI-2 shared_expert_overlap requires a boolean and positive packed_stream_prefetch_depth when enabled.")
        self._expert_lora_group_size = family.get("expert_lora_group_size", 0)
        if type(self._expert_lora_group_size) is not int or self._expert_lora_group_size not in (0, *range(2, 33)):
            raise ValueError("MAGI-2 expert_lora_group_size must be 0 or an integer in [2, 32].")
        padding = family.get("expert_lora_padding_percent", 0)
        if type(padding) is not int or not 0 <= padding <= 100:
            raise ValueError("MAGI-2 expert_lora_padding_percent must be an integer in [0, 100].")
        if padding and not self._expert_lora_group_size:
            raise ValueError("MAGI-2 expert_lora_padding_percent requires expert_lora_group_size.")
        self._expert_lora_padding_percent = padding
        if type(self._expert_lora_overlap) is not bool or (
            self._expert_lora_overlap and self._packed_stream_prefetch_depth <= 0
        ):
            raise ValueError("MAGI-2 expert_lora_overlap requires a boolean and positive packed_stream_prefetch_depth when enabled.")
        if type(self._compact_expert_lora) is not bool:
            raise ValueError("MAGI-2 expert_compact_lora must be a boolean.")
        self._int8_expert_checkpoint = family.get("expert_int8_checkpoint", False)
        if type(self._int8_expert_checkpoint) is not bool:
            raise ValueError("MAGI-2 expert_int8_checkpoint must be a boolean.")
        if self._int8_expert_checkpoint and self._frozen_weight_quantization not in MAGI2_PACKED_EXPERT_FORMATS:
            raise ValueError("MAGI-2 expert_int8_checkpoint requires packed expert weights.")
        self._int8_expert_checkpoint_offload = family.get("expert_int8_checkpoint_offload", False)
        if type(self._int8_expert_checkpoint_offload) is not bool:
            raise ValueError("MAGI-2 expert_int8_checkpoint_offload must be a boolean.")
        if self._int8_expert_checkpoint_offload and not self._int8_expert_checkpoint:
            raise ValueError("MAGI-2 expert_int8_checkpoint_offload requires expert_int8_checkpoint.")
        self._int8_expert_checkpoint_lz4 = family.get("expert_int8_checkpoint_lz4", False)
        if type(self._int8_expert_checkpoint_lz4) is not bool:
            raise ValueError("MAGI-2 expert_int8_checkpoint_lz4 must be a boolean.")
        if self._int8_expert_checkpoint_lz4 and not self._int8_expert_checkpoint_offload:
            raise ValueError("MAGI-2 expert_int8_checkpoint_lz4 requires expert_int8_checkpoint_offload.")
        self._int8_expert_checkpoint_bitpack = family.get("expert_int8_checkpoint_bitpack", False)
        if type(self._int8_expert_checkpoint_bitpack) is not bool:
            raise ValueError("MAGI-2 expert_int8_checkpoint_bitpack must be a boolean.")
        if self._int8_expert_checkpoint_bitpack and (self._int8_expert_checkpoint_lz4 or not self._int8_expert_checkpoint_offload):
            raise ValueError("MAGI-2 expert_int8_checkpoint_bitpack requires checkpoint offload without LZ4.")
        self._fused_fp4_experts = family.get("expert_fused_fp4", False)
        if type(self._fused_fp4_experts) is not bool:
            raise ValueError("MAGI-2 expert_fused_fp4 must be a boolean.")
        if self._fused_fp4_experts and self._frozen_weight_quantization not in {"nvfp4", "mxfp4"}:
            raise ValueError("MAGI-2 expert_fused_fp4 requires NVFP4 or MXFP4 experts.")
        self._fused_gguf_experts = family.get("expert_fused_gguf", False)
        if type(self._fused_gguf_experts) is not bool:
            raise ValueError("MAGI-2 expert_fused_gguf must be a boolean.")
        if self._fused_gguf_experts and self._frozen_weight_quantization not in MAGI2_FUSED_GGUF_FORMATS:
            raise ValueError("MAGI-2 expert_fused_gguf requires IQ2_XS, IQ3_XXS or IQ4_XS experts.")
        self._fused_int4_experts = family.get("expert_fused_int4", False)
        if type(self._fused_int4_experts) is not bool:
            raise ValueError("MAGI-2 expert_fused_int4 must be a boolean.")
        if self._fused_int4_experts and self._frozen_weight_quantization != "int4":
            raise ValueError("MAGI-2 expert_fused_int4 requires INT4 experts.")
        self._fused_nf4_experts = family.get("expert_fused_nf4", False)
        if type(self._fused_nf4_experts) is not bool:
            raise ValueError("MAGI-2 expert_fused_nf4 must be a boolean.")
        if self._fused_nf4_experts and self._frozen_weight_quantization != "nf4":
            raise ValueError("MAGI-2 expert_fused_nf4 requires NF4 experts.")
        self._fused_fp8_experts = family.get("expert_fused_fp8", False)
        if type(self._fused_fp8_experts) is not bool:
            raise ValueError("MAGI-2 expert_fused_fp8 must be a boolean.")
        if self._fused_fp8_experts and self._frozen_weight_quantization != "fp8":
            raise ValueError("MAGI-2 expert_fused_fp8 requires FP8 experts.")
        self._expert_segment_window_mib = family.get("expert_segment_window_mib", 0)
        if type(self._expert_segment_window_mib) is not int or not 0 <= self._expert_segment_window_mib <= 65536:
            raise ValueError("MAGI-2 expert_segment_window_mib must be an integer in [0, 65536].")
        self._expert_lora_fused_add = family.get("expert_lora_fused_add", False)
        if type(self._expert_lora_fused_add) is not bool or self._expert_lora_fused_add and (
            not self._expert_lora_group_size or not (
                self._fused_fp4_experts or self._fused_gguf_experts or self._fused_int4_experts or self._fused_fp8_experts
            )
        ):
            raise ValueError("MAGI-2 expert_lora_fused_add requires grouped LoRA and a fused packed kernel.")
        self._persistent_packed_experts = family.get("expert_persistent_packed", False)
        if type(self._persistent_packed_experts) is not bool:
            raise ValueError("MAGI-2 expert_persistent_packed must be a boolean.")
        if self._persistent_packed_experts and not (
            self._fused_fp4_experts or self._fused_gguf_experts or self._fused_int4_experts or self._fused_fp8_experts
        ):
            raise ValueError("MAGI-2 expert_persistent_packed requires a fused packed expert mode.")
        self._packed_graph_cache_size = family.get("expert_packed_graph_cache_size", 0)
        if type(self._packed_graph_cache_size) is not int or not 0 <= self._packed_graph_cache_size <= 8:
            raise ValueError("MAGI-2 expert_packed_graph_cache_size must be an integer in [0, 8].")
        if self._packed_graph_cache_size and self._layer_pingpong:
            raise ValueError("layer_pingpong does not support CUDA Graphs")
        if self._packed_graph_cache_size and not self._persistent_packed_experts:
            raise ValueError("MAGI-2 expert_packed_graph_cache_size requires expert_persistent_packed.")
        self._cpu_expert_max_tokens = family.get("expert_cpu_max_tokens", 0)
        if type(self._cpu_expert_max_tokens) is not int or not 0 <= self._cpu_expert_max_tokens <= 10:
            raise ValueError("MAGI-2 expert_cpu_max_tokens must be an integer in [0, 10].")
        if self._cpu_expert_max_tokens and (
            not self._stream_expert_artifact or not self._packed_expert_state_path
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
        ):
            raise ValueError("Hybrid MAGI-2 experts require a host-backed packed stream.")
        self._native_nvfp4_layout = family.get("expert_nvfp4_native_layout", False)
        if type(self._native_nvfp4_layout) is not bool:
            raise ValueError("MAGI-2 expert_nvfp4_native_layout must be a boolean.")
        if self._native_nvfp4_layout and (
            self._frozen_weight_quantization != "nvfp4"
            or self._expert_precision_plan_path
            or str(getattr(model_config.params, "expert_precision_calibration", "off")) != "off"
            or any(family.get(key) for key in (
                "expert_pruning_plan_path", "expert_consolidation_plan_path",
                "expert_shared_basis_rank", "expert_mixture_basis_rank",
            ))
        ):
            raise ValueError("MAGI-2 expert_nvfp4_native_layout requires uniform NVFP4 expert packing.")
        from mirai.core.models.magi2_preview.working_set import Magi2ExpertWorkingSet

        self._expert_working_set = Magi2ExpertWorkingSet(
            fraction=family.get("expert_working_set_fraction", 1.0),
            hold_steps=family.get("expert_working_set_hold_steps", 4),
            anneal_steps=family.get("expert_working_set_anneal_steps", 0),
        )
        if self._expert_working_set.fraction < 1 and (
            not self._stream_expert_artifact
            or self._packed_stream_cache_bytes <= 0
            or not self._packed_expert_state_path
            or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
            or getattr(memory_config, "packed_state_preload", "") != "off"
            or getattr(memory_config, "expert_weight_access", "") != "active_group_dequant"
        ):
            raise ValueError(
                "MAGI-2 expert working sets require stream_disk, a packed expert artifact, "
                "a host-backed packed stream backend, packed_state_preload='off', a positive packed stream cache, "
                "and expert_weight_access='active_group_dequant'."
            )
        self._expert_working_set_window: tuple[int, int] | None = None
        from mirai.core.models.magi2_preview.mixed_experts import MAGI2_EXPERT_ROTATION_SIZES

        self._expert_rotation_group_size = family.get("expert_rotation_group_size", 0)
        from mirai.core.models.magi2_preview.companion_weights import MAGI2_COMPANION_FORMATS, MAGI2_NORM_FORMATS

        companion = family.get("companion_weight_quantization", "none")
        non_expert = getattr(memory_config, "non_expert_quantization", "none")
        self._skip_attention_gate_packing = non_expert != "none"
        if non_expert != "none" and companion not in ("none", non_expert):
            raise ValueError("Conflicting non_expert_quantization and companion_weight_quantization.")
        self._companion_weight_quantization = companion if non_expert == "none" else non_expert
        if self._companion_weight_quantization not in MAGI2_COMPANION_FORMATS:
            raise ValueError("MAGI-2 companion_weight_quantization must be 'none', 'fp8', or 'nf4'.")
        self._norm_weight_quantization = family.get("norm_weight_quantization", "none")
        if self._norm_weight_quantization not in MAGI2_NORM_FORMATS:
            raise ValueError("MAGI-2 norm_weight_quantization must be 'none' or 'int8'.")
        if type(self._expert_rotation_group_size) is not int or self._expert_rotation_group_size not in MAGI2_EXPERT_ROTATION_SIZES:
            raise ValueError("Invalid MAGI-2 expert Hadamard group size.")
        if self._expert_rotation_group_size and not (
            self._packed_expert_state_path
            or self._expert_precision_plan_path
            or str(getattr(model_config.params, "expert_precision_calibration", "off")).strip().lower() in {"imatrix", "alphaq", "contrast"}
        ):
            raise ValueError("MAGI-2 expert rotation requires precision calibration, a mixed plan, or a rotated artifact.")
        if self._expert_quantization_rotation == "hadamard" and not self._expert_rotation_group_size:
            raise ValueError("model.params.expert_quantization_rotation='hadamard' requires expert_rotation_group_size > 0.")
        if self._expert_quantization_rotation == "learned" and not self._packed_expert_state_path:
            raise ValueError("model.params.expert_quantization_rotation='learned' requires a rotation-bearing packed expert artifact.")
        self._expert_pruning_plan_path = str(family.get("expert_pruning_plan_path", "")).strip()
        self._expert_consolidation_plan_path = str(family.get("expert_consolidation_plan_path", "")).strip()
        self._expert_shared_basis_rank = family.get("expert_shared_basis_rank", 0)
        self._expert_mixture_basis_rank = family.get("expert_mixture_basis_rank", 0)
        self._expert_mixture_basis_count = family.get("expert_mixture_basis_count", 4)
        self._expert_mixture_basis_steps = family.get("expert_mixture_basis_steps", 1000)
        self._expert_mixture_basis_down_format = family.get("expert_mixture_basis_down_format", "fp8")
        if type(self._expert_shared_basis_rank) is not int or self._expert_shared_basis_rank < 0:
            raise ValueError("MAGI-2 expert_shared_basis_rank must be a non-negative integer.")
        if type(self._expert_mixture_basis_rank) is not int or self._expert_mixture_basis_rank < 0:
            raise ValueError("MAGI-2 expert_mixture_basis_rank must be a non-negative integer.")
        if any(type(value) is not int or value < 1 for value in (self._expert_mixture_basis_count, self._expert_mixture_basis_steps)):
            raise ValueError("MAGI-2 mixture-basis count and steps must be positive integers.")
        if self._expert_mixture_basis_down_format not in MAGI2_PACKED_EXPERT_FORMATS:
            raise ValueError("MAGI-2 mixture-basis down format must be a supported packed expert format.")
        if self._expert_shared_basis_rank and self._expert_mixture_basis_rank:
            raise ValueError("Choose either shared-basis or mixture-basis expert storage.")
        self._expert_pruning_adapter_source_plan_path = str(
            family.get("expert_pruning_adapter_source_plan_path", "") or ""
        ).strip()
        if self._expert_pruning_adapter_source_plan_path and self._expert_pruning_plan_path:
            raise ValueError("Choose either pruning the MAGI-2 base or restoring a pruned adapter to the source base.")
        if self._expert_pruning_adapter_source_plan_path and (
            self._quantize_experts_on_load or self._packed_expert_state_path
        ):
            raise ValueError("MAGI-2 pruned-adapter source verification requires the dense checkpoint.")
        if self._expert_pruning_plan_path and self._expert_precision_plan_path and not self._quantizes_experts_on_load():
            raise ValueError("MAGI-2 pruning with a mixed precision plan requires quantize_experts_on_load.")
        if self._expert_consolidation_plan_path and (
            self._expert_pruning_plan_path or self._expert_pruning_adapter_source_plan_path
            or self._expert_precision_plan_path
            or (
                not self._quantizes_experts_on_load() and not self._packed_expert_state_path
                and self._frozen_weight_quantization not in {"", "none", "off", "disabled"}
            )
        ):
            raise ValueError("MAGI-2 hierarchical consolidation requires a dense source and no pruning plan.")
        if (self._expert_shared_basis_rank or self._expert_mixture_basis_rank) and (
            self._expert_pruning_plan_path or self._expert_pruning_adapter_source_plan_path
            or self._expert_consolidation_plan_path or self._expert_precision_plan_path
            or self._quantize_experts_on_load
            or self._frozen_weight_quantization not in {"", "none", "off", "disabled"}
        ):
            raise ValueError("MAGI-2 basis factorization requires an original dense checkpoint and no other expert storage policy.")
        default_config = (
            Path(__file__).resolve().parents[3]
            / "vendors"
            / "magi2_preview"
            / "configs"
            / "magi2_preview.json"
        )
        default_refiner_config = default_config.with_name("magi2_refiner.json")
        self.options = Magi2RuntimeOptions(
            config_path=str(family.get("config_path") or default_config),
            audio_tokens=family.get("audio_tokens", -1),
            refiner_config_path=str(
                family.get("refiner_config_path") or default_refiner_config
            ),
            refiner_subfolder=str(
                family.get("refiner_subfolder") or MAGI2_REFINER_SUBFOLDER
            ),
            refiner_attention_backend=normalize_refiner_attention_backend(
                family.get("refiner_attention_backend")
            ),
            refiner_query_chunk_size=int(family.get("refiner_query_chunk_size", 0)),
            refiner_head_chunk_size=family.get("refiner_head_chunk_size", 0),
            refiner_cpu_activations=family.get("refiner_cpu_activations", False),
            refiner_strict_parity=family.get("refiner_strict_parity", False),
            refiner_weight_quantization=str(family.get("refiner_weight_quantization", "none")).strip().lower(),
            refiner_cuda_graph=parse_refiner_cuda_graph_mode(
                family.get("refiner_cuda_graph", "off")
            ),
            refiner_block_swap_mode=str(
                family.get("refiner_block_swap_mode", "sync") or "sync"
            ).strip().lower(),
            vae_decode_chunk_size=int(family.get("vae_decode_chunk_size", 0) or 0),
            vae_decode_tile_size=int(family.get("vae_decode_tile_size", 0)),
            vae_decode_tile_overlap=int(family.get("vae_decode_tile_overlap", 4)),
        )
        self.runtime_config, self.transformer, self.data_proxy = self._build_model()
        self._configure_inference_decoupled_topk()
        # Routing telemetry is opt-in: with the gate off no observer, tracker, or
        # tap exists and the monitoring module is never imported.
        self._routing_collapse: Any | None = None
        self._last_diagnostics: dict[str, float] = {}
        if bool(getattr(model_config.params, "moe_routing_health", False)):
            self._enable_routing_collapse_telemetry()
        self._block_swap_manager: BlockSwapManager | None = None
        self._weight_residency_execution_mode = WeightResidencyExecutionMode.TRAINING
        self._block_hook_handles: list[Any] = []
        self._gradient_checkpointing = "off"
        self._adapter_configured = False
        self._last_audio_prediction: torch.Tensor | None = None
        self._compute_autocast_dtype = torch.bfloat16
        self._lora_scale = 1.0
        self._text_encoder: Any | None = None
        self._text_encoder_weight_quantization = "none"
        self._vae: nn.Module | None = None
        self._last_vae_decode_chunk_size = 0
        self._inference_device = "cpu"
        self._audio_noise_generator = self._build_audio_noise_generator(seed)
        self._maskdit_mask_ratio: float = 0.0
        self._maskdit_unmasked_tail_fraction: float = 0.15
        self._maskdit_progress: float | None = None
        self._maskdit_generator: torch.Generator = torch.Generator()
        self._maskdit_generator.manual_seed(int(0 if seed is None else seed) + 7919)
        self._last_token_mask_plan: Any | None = None
        self._refiner_generator_state: torch.Tensor | None = None
        self._refiner_context_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        # Refiner state stays absent until a refinement request is validated.
        self._refiner: Any | None = None
        self._refine_settings: Magi2RefineSettings | None = None
        self._residency_request: Magi2ResidencyRequest | None = None
        self._refiner_residency_request: Magi2ResidencyRequest | None = None
        if any((
            getattr(memory_config, "moe_packed_backward", "reference") != "reference",
            getattr(memory_config, "moe_activation_quant", "none") != "none",
            getattr(memory_config, "moe_capture_packed_compute_island", False),
        )):
            policy = MoEOptimizationPolicy.from_memory_config(memory_config)
            if self._expert_stores:
                self.configure_moe_optimization_policy(policy)
            elif not self._quantizes_experts_on_load() and self._frozen_weight_quantization in {"", "none", "off", "disabled"}:
                raise ValueError("The packed MoE execution policy requires packed MAGI-2 experts.")
            else:
                self._moe_optimization_policy = policy

    @staticmethod
    def _build_audio_noise_generator(seed: int | None) -> torch.Generator:
        """CPU generator owning the audio placeholder stream of one run."""
        generator = torch.Generator()
        generator.manual_seed(
            int(0 if seed is None else seed) + MAGI2_AUDIO_NOISE_SEED_OFFSET
        )
        return generator

    def capture_loss_spike_rollback_state(self) -> dict[str, Any]:
        """Capture family-owned RNG state required for provable pre-optimizer replay."""
        generator = getattr(self, "_audio_noise_generator", None)
        return {
            "audio_noise_rng_state": (
                None if generator is None else generator.get_state().clone()
            ),
        }

    def restore_loss_spike_rollback_state(self, state: dict[str, Any]) -> None:
        """Restore family-owned RNG state before replaying a spiked step."""
        if not isinstance(state, dict):
            raise ValueError("Invalid MAGI-2 loss-spike rollback state.")
        audio_state = state.get("audio_noise_rng_state")
        generator = getattr(self, "_audio_noise_generator", None)
        if audio_state is not None:
            if generator is None:
                raise RuntimeError("MAGI-2 audio noise generator missing during rollback.")
            generator.set_state(audio_state.clone())
        self.discard_optimizer_step()

    def refiner_noise_generator(
        self, *, seed: int, device: torch.device
    ) -> torch.Generator:
        """Continue the release pipeline's per-sample RNG stream.

        SandAI draws preview video noise, preview audio noise, and refiner noise
        from one CUDA generator in that order. The generic inference loop owns
        the generator, so the family snapshots its state after the preview draws
        and restores it here. Direct refiner calls without a preceding preview
        retain their deterministic seed fallback.
        """
        generator = torch.Generator(device=device)
        if self._refiner_generator_state is None:
            generator.manual_seed(int(seed))
        else:
            generator.set_state(self._refiner_generator_state)
        return generator

    @classmethod
    def from_training_config(cls, config: Any) -> "Magi2PreviewPipeline":
        from mirai.config.runtime_policy import (
            _INFERENCE_ONLY_ENTRYPOINTS,
            _SHARED_CONSTRUCTOR_ENTRYPOINT,
        )

        requested = str(getattr(config.model, "attention_backend", "auto")).strip().lower()
        if (
            requested == "sage2"
            and _SHARED_CONSTRUCTOR_ENTRYPOINT.get() not in _INFERENCE_ONLY_ENTRYPOINTS
        ):
            raise ValueError(
                "model.attention_backend='sage2' is inference-only for MAGI-2 "
                "and cannot be used for training."
            )
        pipeline = cls(
            config.model,
            config.memory,
            seed=int(config.training.seed),
            inference_config=config.inference,
        )
        if getattr(config.training, "activation_compression", False):
            pipeline.transformer.block.checkpoint_route_replay = True
        return pipeline

    def _pack_companions(self, transformer: nn.Module, checkpoint_dir: Path) -> set[str]:
        if self._companion_weight_quantization == "none":
            return set()
        from mirai.core.models.magi2_preview.companion_weights import stream_pack_magi2_companion_weights

        self._packed_companion_linears, keys = stream_pack_magi2_companion_weights(
            transformer, checkpoint_dir=str(checkpoint_dir), quant_format=self._companion_weight_quantization,
            blocksize=self._nf4_blocksize, skip_attention_gate=self._skip_attention_gate_packing,
        )
        return keys

    def _build_model(self) -> tuple[Any, nn.Module, Any]:
        try:
            from mirai.vendors.magi2_preview.common.magi2_config import load_config
            from mirai.vendors.magi2_preview.infra.checkpoint.magi2_checkpointing import (
                load_magi2_model_state_dict,
            )
            from mirai.vendors.magi2_preview.model.magi2_preview import Transformer
            from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "MAGI-2 execution requires Torch, Triton, pydantic-settings, and "
                "unfoldNd. Optional MagiAttention, MagiCompiler, and FlashAttention "
                "packages enable the accelerated inference path."
            ) from exc
        config = load_config(self.options.config_path)
        config.engine_config.cp_size = 1
        config.engine_config.ep_size = 1
        model_path = Path(str(self.model_config.path)).expanduser()
        checkpoint_dir = model_path / "preview" if (model_path / "preview").is_dir() else model_path
        config.engine_config.load = str(checkpoint_dir)
        packed_experts = self._quantizes_experts_on_load() or bool(self._packed_expert_state_path)
        pruning_plan_path = self._expert_pruning_plan_path
        consolidation_plan_path = getattr(self, "_expert_consolidation_plan_path", "")
        shared_basis_rank = getattr(self, "_expert_shared_basis_rank", 0)
        mixture_basis_rank = getattr(self, "_expert_mixture_basis_rank", 0)
        transformer = (
            Transformer(config.arch_config, ep_size=1, routed_weight_device="meta")
            if packed_experts or pruning_plan_path or consolidation_plan_path or shared_basis_rank or mixture_basis_rank
            else Transformer(config.arch_config, ep_size=1)
        )
        mixed_stream = self._quantizes_experts_on_load() and self._expert_precision_plan_path
        preloaded_keys = set()
        pruning_plan = None
        if pruning_plan_path:
            from mirai.core.models.magi2_preview.expert_pruning import Magi2ExpertPruningPlan

            pruning_plan = Magi2ExpertPruningPlan.load(pruning_plan_path)
        if shared_basis_rank:
            from mirai.core.models.magi2_preview.basis_experts import fingerprint_magi2_basis_checkpoint

            self._expert_basis_source_sha256 = fingerprint_magi2_basis_checkpoint(str(checkpoint_dir))
            if self._packed_expert_state_path:
                self._restore_packed_experts(transformer, shared_basis_rank=shared_basis_rank)
            else:
                from mirai.core.models.magi2_preview.basis_experts import stream_factorize_magi2_shared_basis_experts

                self._expert_stores = stream_factorize_magi2_shared_basis_experts(
                    transformer, checkpoint_dir=str(checkpoint_dir), rank=shared_basis_rank,
                )
        elif mixture_basis_rank:
            from mirai.core.models.magi2_preview.basis_experts import (
                fingerprint_magi2_basis_checkpoint, stream_factorize_magi2_mixture_basis_experts,
            )

            self._expert_basis_source_sha256 = fingerprint_magi2_basis_checkpoint(str(checkpoint_dir))
            if self._packed_expert_state_path:
                self._restore_packed_experts(transformer, mixture_basis=(
                    mixture_basis_rank, self._expert_mixture_basis_count, self._expert_mixture_basis_down_format,
                ))
            else:
                self._expert_stores = stream_factorize_magi2_mixture_basis_experts(
                    transformer, checkpoint_dir=str(checkpoint_dir), rank=mixture_basis_rank,
                    basis_count=self._expert_mixture_basis_count, optimization_steps=self._expert_mixture_basis_steps,
                    down_format=self._expert_mixture_basis_down_format, blocksize=self._nf4_blocksize,
                )
        elif consolidation_plan_path:
            from mirai.core.models.magi2_preview.expert_pruning import (
                Magi2ExpertConsolidationPlan,
                stream_merge_magi2_experts,
            )

            consolidation_plan = Magi2ExpertConsolidationPlan.load(consolidation_plan_path)
            restoring_packed = bool(self._packed_expert_state_path)
            preloaded_keys, self._expert_stores = stream_merge_magi2_experts(
                transformer, consolidation_plan, checkpoint_dir,
                quant_format=(
                    self._frozen_weight_quantization
                    if not restoring_packed and self._quantizes_experts_on_load() else None
                ),
                blocksize=self._nf4_blocksize,
                prepare_packed_restore=restoring_packed,
            )
            self._expert_pruning_digest = consolidation_plan.topology_digest()
            if restoring_packed:
                self._restore_packed_experts(transformer, consolidation_digest=self._expert_pruning_digest)
        elif mixed_stream:
            from mirai.core.models.magi2_preview.mixed_experts import stream_quantize_magi2_mixed_experts

            self._expert_stores, preloaded_keys = stream_quantize_magi2_mixed_experts(
                transformer, checkpoint_dir=str(checkpoint_dir), plan_path=self._expert_precision_plan_path,
                base_format=self._frozen_weight_quantization, blocksize=self._nf4_blocksize,
                rotation_group_size=self._expert_rotation_group_size, pruning_plan=pruning_plan,
                rotation_mode=self._configured_expert_rotation_mode(),
                fused_iq1=getattr(self, "_expert_fused_iq1", False),
            )
            self._applied_expert_precision_plan = self._expert_precision_plan_path
        elif pruning_plan is not None:
            from mirai.core.models.magi2_preview.expert_pruning import stream_prune_magi2_experts

            restoring_packed = bool(self._packed_expert_state_path)
            preloaded_keys, self._expert_stores = stream_prune_magi2_experts(
                transformer, pruning_plan, checkpoint_dir,
                quant_format=(
                    self._frozen_weight_quantization
                    if not restoring_packed and self._quantizes_experts_on_load() else None
                ),
                blocksize=getattr(self, "_nf4_blocksize", MAGI2_NF4_BLOCKSIZE),
                prepare_packed_restore=restoring_packed,
            )
            if restoring_packed:
                from mirai.core.models.magi2_preview.quantized_experts import install_magi2_nf4_expert_stores

                install_magi2_nf4_expert_stores(
                    transformer, blocksize=self._nf4_blocksize,
                    quant_format=self._frozen_weight_quantization,
                    fused_iq1=getattr(self, "_expert_fused_iq1", False),
                )
        elif packed_experts:
            # Remove the dense routed expert targets before reading checkpoint shards.
            from mirai.core.models.magi2_preview.quantized_experts import install_magi2_nf4_expert_stores

            install_magi2_nf4_expert_stores(
                transformer, blocksize=self._nf4_blocksize,
                quant_format=self._frozen_weight_quantization,
                native_nvfp4_layout=self._native_nvfp4_layout,
                nvfp4_scale_rule=self._nvfp4_scale_rule,
                fused_iq1=getattr(self, "_expert_fused_iq1", False),
            )
        if pruning_plan is not None:
            self._expert_pruning_digest = pruning_plan.topology_digest()
        preloaded_keys.update(self._pack_companions(transformer, checkpoint_dir))
        load_options = {"preloaded_keys": preloaded_keys} if preloaded_keys else {}
        state = load_magi2_model_state_dict(transformer, config.engine_config, **load_options)
        transformer.load_state_dict(state, strict=True)
        del state
        if getattr(self, "_norm_weight_quantization", "none") == "int8":
            from mirai.core.models.magi2_preview.companion_weights import pack_magi2_norm_weights

            self._packed_norms = pack_magi2_norm_weights(transformer)
        if (
            packed_experts and not mixed_stream and not consolidation_plan_path and not shared_basis_rank and not mixture_basis_rank
            and (not pruning_plan_path or self._packed_expert_state_path)
        ):
            if self._packed_expert_state_path:
                self._restore_packed_experts(
                    transformer, pruning_digest=self._expert_pruning_digest if pruning_plan_path else None,
                )
            else:
                from mirai.core.models.magi2_preview.quantized_experts import stream_quantize_magi2_experts

                self._expert_stores = stream_quantize_magi2_experts(
                    transformer,
                    checkpoint_dir=str(checkpoint_dir),
                    blocksize=self._nf4_blocksize,
                    quant_format=self._frozen_weight_quantization,
                    native_nvfp4_layout=self._native_nvfp4_layout,
                    nvfp4_scale_rule=self._nvfp4_scale_rule,
                    fused_iq1=getattr(self, "_expert_fused_iq1", False),
                )
        elif getattr(self, "_expert_pruning_adapter_source_plan_path", ""):
            from mirai.core.models.magi2_preview.expert_pruning import (
                Magi2ExpertPruningPlan,
                verify_magi2_pruning_source,
            )

            source_plan = Magi2ExpertPruningPlan.load(self._expert_pruning_adapter_source_plan_path)
            self._expert_pruning_digest = verify_magi2_pruning_source(transformer, source_plan)
        lookahead_depth = getattr(self, "_expert_prefetch_lookahead", 0)
        if lookahead_depth:
            from mirai.core.models.magi2_preview.expert_lookahead import attach_magi2_expert_lookahead
            from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore

            if not self._expert_stores or any(
                type(store) not in (Magi2Nf4ExpertStore, Magi2PackedExpertStore)
                for store in self._expert_stores.values()
            ):
                raise ValueError("MAGI-2 expert lookahead requires uniformly packed expert stores.")
            attach_magi2_expert_lookahead(transformer, depth=lookahead_depth, max_experts=8)
        backward_oracle_depth = int(getattr(self, "_packed_stream_backward_oracle_depth", 0))
        timestep_warmup_bins = int(getattr(self, "_packed_stream_timestep_warmup_bins", 0))
        online_lookahead_rank = int(getattr(self, "_packed_stream_online_lookahead_rank", 0))
        if any((
            backward_oracle_depth,
            timestep_warmup_bins,
            getattr(self, "_grouter_prefetch", False),
            online_lookahead_rank,
        )):
            from mirai.core.models.magi2_preview.expert_lookahead import attach_magi2_training_prefetch

            self._training_prefetch_runtime = attach_magi2_training_prefetch(
                transformer,
                oracle_depth=backward_oracle_depth,
                oracle_bytes=getattr(self, "_packed_backward_bytes", 0),
                timestep_bins=timestep_warmup_bins,
                grouter=getattr(self, "_grouter_prefetch", False),
                online_rank=online_lookahead_rank,
                contextual=getattr(self, "_expert_contextual_lookahead", False),
            )
        if getattr(self, "_expert_router_backend", "torch") == "triton":
            from .router_triton import attach_inference_router

            attach_inference_router(transformer)
        transformer.train()
        self._configure_attention_backend(transformer)
        return config, transformer, Magi2DataProxy(config.evaluation_config.data_proxy_config)

    def _configure_attention_backend(self, transformer: nn.Module) -> None:
        """Bind a configured attention implementation that supports MAGI-2 sinks."""
        from mirai.core.models.magi2_preview.flex_attention import (
            attach_flex_attention_backend,
            resolve_magi2_flex_attention,
            validate_flex_attention_support,
        )

        requested = str(getattr(self.model_config, "attention_backend", "auto")).strip().lower()
        if getattr(self, "_triton_rope", False):
            from .rotary import magi2_rotary

            for layer in transformer.block.layers:
                layer.attention._mirai_rotary = magi2_rotary
        tile_size = getattr(self, "_attention_tile_size", 0)
        window = getattr(self, "_training_attention_window", None)
        if window and not tile_size:
            raise ValueError("MAGI-2 training_attention_window requires attention_tile_size.")
        if tile_size:
            from .tiled_attention import Magi2TiledAttentionBackend

            if requested != "auto" or getattr(self, "_sampler_graph_mode", "off") != "off":
                raise ValueError("MAGI-2 attention_tile_size requires auto attention and sampler_graph off.")
            attach_flex_attention_backend(transformer, Magi2TiledAttentionBackend(tile_size))
            if window:
                from .basa import magi2_basa_layout

                transformer._mirai_training_layout_factory = magi2_basa_layout
                for index, layer in enumerate(transformer.block.layers):
                    layer.attention._mirai_training_window = (window, index)
            return
        if requested in {"sage", "flashinfer_nvfp4_sm120"}:
            raise ValueError("MAGI-2 attention requires sink logits, which the selected backend does not support.")
        backend = resolve_magi2_flex_attention(self.model_config)
        if requested == "flex":
            validate_flex_attention_support()
        attach_flex_attention_backend(transformer, backend)

    def get_video_latent_layout(self) -> VideoLatentLayout:
        """Latent geometry of the released MAGI-2 preview VAE pair.

        The transformer is positioned at temporal stride 8 on a 25 fps timeline,
        and the Wan2.2 encoder used at cache time compresses time by eight with
        a leading key frame, so ``T`` latent frames span ``8 * (T - 1) + 1``
        frames of that timeline and only counts congruent to 1 modulo 8 are
        representable. Requests are rejected rather than rounded: a rounded
        request produces a clip that is not the length the caller asked for.

        ``native_output_fps`` is 12.5 rather than 25 because the preview-only
        decode is half-rate: the Turbo VAE emits ``4 * (T - 1) + 1`` physical
        frames, which cover the requested duration only when played at 12.5 fps.
        Once a refinement request has been validated the layout reports 25
        instead: the refiner resamples the latent to ``2T - 1`` frames, which
        the same decoder expands to the full ``8 * (T - 1) + 1`` frames the
        request denotes. The rate is a property of the configured stage rather
        than of the request, so it is answered here rather than by the caller.
        """
        return VideoLatentLayout(
            latent_channels=48,
            temporal_downsample=8,
            spatial_downsample=16,
            layout="BCTHW",
            frame_count_modulus=8,
            frame_count_remainder=1,
            frame_count_rule="1 modulo 8 (8n+1)",
            request_spatial_multiple=16,
            native_output_fps=(
                MAGI2_REFINER_OUTPUT_FPS
                if self._refine_settings is not None
                else MAGI2_NATIVE_OUTPUT_FPS
            ),
        )

    def get_synthetic_batch_spec(self) -> SyntheticBatchSpec:
        """MAGI-2 rejects any batch outside its own conditioning contract.

        The forward pass requires ``[B, 48, T, H, W]`` latents and ``[B, S,
        5120]`` Qwen3.5 hidden states, so a synthetic batch carrying the generic
        placeholder widths cannot reach the denoiser.
        """
        return SyntheticBatchSpec(
            latent_channels=int(self.get_video_latent_layout().latent_channels),
            text_embed_width=MAGI2_TEXT_EMBED_WIDTH,
        )

    def preview_latent_geometry(
        self, *, frame_count: int, height: int, width: int
    ) -> tuple[int, int, int, int]:
        """Apply the 8n+1 layout rule and the sampling-path length envelope.

        The layout rule states what the VAE pair can represent; the envelope
        states what the preview-only sampling path can produce. A request
        outside it is rejected here rather than returning a clip the caller
        cannot use.
        """
        geometry = super().preview_latent_geometry(
            frame_count=frame_count, height=height, width=width
        )
        latent_frames = int(geometry[1])
        if latent_frames > MAGI2_MAX_SAMPLING_LATENT_FRAMES:
            raise ValueError(
                f"frame_count={int(frame_count)} maps to {latent_frames} latent "
                "frames, beyond the MAGI-2 Preview native horizon of "
                f"{MAGI2_MAX_SAMPLING_LATENT_FRAMES} latent frames "
                f"({_magi2_request_frames(MAGI2_MAX_SAMPLING_LATENT_FRAMES)} "
                f"frames at {MAGI2_REQUEST_FPS:g} fps, about 10 s), which is "
                "the full length the preview model is trained for. Latent "
                "lengths above it belong to the refiner stage, which resamples "
                "the preview latent in time; they are not a longer preview and "
                "sampling them on this path degenerates to flat output. The "
                "maximum supported request is "
                f"{_magi2_request_frames(MAGI2_MAX_SAMPLING_LATENT_FRAMES)} frames."
            )
        if latent_frames < MAGI2_MIN_SAMPLING_LATENT_FRAMES:
            raise ValueError(
                f"frame_count={int(frame_count)} maps to {latent_frames} latent "
                "frames, below the validated MAGI-2 Preview generation "
                f"envelope of {MAGI2_MIN_SAMPLING_LATENT_FRAMES} latent frames "
                f"({_magi2_request_frames(MAGI2_MIN_SAMPLING_LATENT_FRAMES)} "
                "frames, about 2.3 s). Short-horizon sampling below that "
                "degrades on this path and is unsupported; the bound is "
                "empirical."
            )
        return geometry

    def has_native_inference(self) -> bool:
        return True

    def resolve_flow_shift_for_latent_shape(self, latent_shape: tuple[int, ...]) -> float:
        _ = latent_shape
        return float(self.runtime_config.evaluation_config.shift)

    def _asset_root(self) -> Path:
        root = Path(str(self.model_config.path)).expanduser()
        return root.parent if root.name == "preview" else root

    def load_text_encoder(self, *, device: str) -> None:
        if self._text_encoder is None:
            from mirai.vendors.magi2_preview.model.qwen35 import Qwen35TextEncoder

            path = self._asset_root() / "text_encoder"
            if not path.is_dir():
                raise FileNotFoundError(
                    f"MAGI-2 text encoder assets are missing at {path}."
                )
            self._text_encoder = Qwen35TextEncoder(
                str(path),
                device=device,
                precision=torch.bfloat16,
                weight_quantization=self._text_encoder_weight_quantization,
            )
        else:
            self._text_encoder.to(device)
        self._inference_device = str(device)

    def encode_prompt(self, prompt: str, *, device: str) -> Any:
        if self._text_encoder is None:
            raise RuntimeError("load_text_encoder() must be called before encode_prompt().")
        if not str(prompt).strip() and bool(
            self.runtime_config.evaluation_config.use_negative_prompt
        ):
            from mirai.vendors.magi2_preview.pipeline.inference_engine import NEGATIVE_PROMPT

            prompt = NEGATIVE_PROMPT
        self._text_encoder.to(device)
        return self._text_encoder.encode(prompt).to(device=device, dtype=torch.float32)

    supports_staged_media_conditioning = True

    def prepare_inference_conditioning(
        self, request: InferenceConditioningRequest, *, device: str, generator: torch.Generator,
    ) -> PreparedInferenceConditioning:
        if request.task != IMAGE_TO_VIDEO:
            return super().prepare_inference_conditioning(request, device=device, generator=generator)
        prepared = PreparedInferenceConditioning.unconditioned(request)
        if request.input_audio is not None:
            raise ValueError("MAGI-2 image_to_video accepts one reference image without external audio.")
        prepared.prompt_media = encode_image_references(
            [request.input_image],
            vae_path=self._asset_root() / "vae" / "Wan2.2_VAE.pth",
            mode=self.runtime_config.evaluation_config.ref_image_type,
            long_edge=max(request.height, request.width),
            device=device,
        )
        return prepared

    def encode_conditioned_prompt_pair(
        self, prompt: str, negative_prompt: str, *,
        prepared: PreparedInferenceConditioning, device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        references = prepared.prompt_media
        if not isinstance(references, Magi2ImageReferences):
            return super().encode_conditioned_prompt_pair(
                prompt, negative_prompt, prepared=prepared, device=device,
            )
        prompt = references.augment_prompt(prompt)
        context = self.encode_prompt(prompt, device=device)
        figure_embeddings = []
        assert self._text_encoder is not None
        for label in references.figure_labels:
            indices = self._text_encoder.get_target_token_indices(prompt, label)
            if not indices:
                raise ValueError(f"The MAGI-2 prompt lost {label} during tokenization. Shorten the prompt.")
            figure_embeddings.append(context[0, indices].mean(dim=0))
        references.figure_embeddings = torch.stack(figure_embeddings).unsqueeze(0)
        return context, self.encode_prompt(negative_prompt, device=device)

    def offload_text_encoder(self) -> None:
        if self._text_encoder is not None:
            if self._text_encoder_weight_quantization == "none":
                self._text_encoder.to("cpu")
            else:
                self._text_encoder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def set_text_encoder_weight_quantization(self, mode: str) -> None:
        key = str(mode).strip().lower()
        if key not in {"none", "int8", "nf4"}:
            raise ValueError(
                "MAGI-2 text-encoder weight quantization must be 'none', "
                f"'int8', or 'nf4'; got '{mode}'."
            )
        if self._text_encoder is not None and key != self._text_encoder_weight_quantization:
            raise RuntimeError(
                "Text-encoder weight quantization cannot change while the encoder "
                "is loaded."
            )
        self._text_encoder_weight_quantization = key

    def load_vae(self, *, device: str) -> None:
        if self._vae is not None:
            self._vae.to(device)
            return
        from mirai.vendors.magi2_preview.model.turbo_vaed import get_turbo_vaed

        root = self._asset_root() / "turbo_vae"
        config_path = root / "TurboV3-Wan22-TinyShallow_7_7.json"
        checkpoint_path = root / "checkpoint.ckpt"
        missing = [str(path) for path in (config_path, checkpoint_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError("MAGI-2 VAE assets are missing: " + ", ".join(missing))
        self._vae = get_turbo_vaed(
            str(config_path), str(checkpoint_path), device=device, weight_dtype=torch.bfloat16
        )

    def _audio_enabled(self) -> bool:
        return bool(getattr(self, "_audio_vae_path", "")) or getattr(self, "_audio_vae", None) is not None

    def load_audio_vae(self) -> None:
        if getattr(self, "_audio_vae", None) is not None:
            if getattr(self, "_audio_restore_device", None) is not None:
                self._audio_vae.to(self._audio_restore_device)
                self._audio_restore_device = None
            return
        path = getattr(self, "_audio_vae_path", "")
        root = Path(path).expanduser() if path else Path(self.model_config.path).expanduser() / "audio_vae"
        for name in ("model_config.json", "model.safetensors"):
            if not (root / name).is_file():
                raise FileNotFoundError(f"MAGI-2 local audio_vae asset missing: {root / name}")
        from mirai.vendors.magi2_preview.pipeline.audio_decoder import SAAudioFeatureExtractor

        self._audio_vae = SAAudioFeatureExtractor(str(root))

    def unload_audio_vae(self) -> None:
        self._audio_vae = None
        self._audio_restore_device = None

    @torch.inference_mode()
    def decode_audio_latents(self, audio_latents: torch.Tensor) -> tuple[torch.Tensor, int]:
        if audio_latents.ndim not in (2, 3) or not audio_latents.numel() or audio_latents.shape[-1] != 64:
            raise ValueError("MAGI-2 audio requires nonempty [T,64] or [B,T,64] latents.")
        self.load_audio_vae()
        codec = self._audio_vae
        latent = audio_latents.reshape(-1, *audio_latents.shape[-2:]).transpose(1, 2)
        pcm = codec.decode(latent.to(device=codec.device, dtype=torch.float32).contiguous()).float().cpu()
        rate = int(codec.sample_rate)
        if pcm.ndim != 3 or pcm.size(0) != latent.size(0) or not pcm.numel() or rate <= 0:
            raise ValueError("Invalid MAGI-2 audio codec output.")
        pcm = pcm.nan_to_num(nan=0., posinf=0., neginf=0.)
        # SandAI inference_engine.decode_audio corrects the Stable Audio token clock.
        if rate == 44100 and getattr(codec, "downsampling_ratio", None) == 2048:
            from mirai.vendors.magi2_preview.pipeline.audio_decoder import resample_audio_sinc

            pcm = torch.from_numpy(resample_audio_sinc(pcm.movedim(-1, 0).numpy(), 441 / 512)).movedim(0, -1)
        pcm = pcm.float().clamp_(-1, 1).contiguous()
        return (pcm[0] if audio_latents.ndim == 2 else pcm), rate

    def decode_media_native(self, latents: Any) -> DecodedMedia:
        if not isinstance(latents, JointMediaLatents):
            return super().decode_media_native(latents)
        frames = self.decode_latents_native([latents.video])
        if not self._audio_enabled() or not latents.audio.numel():
            return DecodedMedia(frames=frames)
        audio, rate = self.decode_audio_latents(latents.audio)
        return DecodedMedia(frames=frames, audio=audio, sample_rate=rate)

    def decode_latents(self, latents: Any) -> Any:
        if isinstance(latents, JointMediaLatents):
            return self.decode_media_native(latents)
        return self.decode_latents_native(latents if isinstance(latents, list) else [latents])

    def configure_vae_tiling(self, *, enabled: bool, tile_size: int, tile_stride: int) -> None:
        size = overlap = 0
        if enabled:
            factor = self.get_video_latent_layout().spatial_downsample
            if tile_size % factor or tile_stride % factor:
                raise ValueError(f"MAGI-2 VAE tile size and stride must be multiples of {factor}.")
            size = tile_size // factor
            overlap = size - tile_stride // factor
            if not 0 <= overlap < size:
                raise ValueError("MAGI-2 VAE requires 0 <= overlap < tile size.")
        self.options = replace(self.options, vae_decode_tile_size=size, vae_decode_tile_overlap=overlap)

    def decode_latents_native(self, latents: list[Any] | JointMediaLatents) -> Any:
        if isinstance(latents, JointMediaLatents):
            return self.decode_media_native(latents)
        if len(latents) == 1 and isinstance(latents[0], JointMediaLatents):
            return self.decode_media_native(latents[0])
        if self._vae is None:
            raise RuntimeError("load_vae() must be called before decode_latents_native().")
        value = torch.stack([torch.as_tensor(item) for item in latents], dim=0)
        device = next(self._vae.parameters()).device
        tile_size = int(getattr(self.options, "vae_decode_tile_size", 0))
        tiled = 0 < tile_size < max(value.shape[-2:])
        released_first = int(self._vae.first_chunk_size)
        released_step = int(self._vae.step_size)
        chunk_size = resolve_magi2_vae_decode_chunk_size(
            latent_frames=int(value.shape[-3]),
            latent_height=int(min(value.shape[-2], tile_size) if tiled else value.shape[-2]),
            latent_width=int(min(value.shape[-1], tile_size) if tiled else value.shape[-1]),
            released_chunk_size=min(released_first, released_step),
            requested_chunk_size=int(self.options.vae_decode_chunk_size),
        )
        self._last_vae_decode_chunk_size = chunk_size
        self._vae.first_chunk_size = chunk_size
        self._vae.step_size = chunk_size
        try:
            def decode(tile: torch.Tensor):
                return self._vae.decode(
                    tile.to(device=device, dtype=torch.bfloat16), output_offload=True
                )

            if tiled:
                from mirai.core.models.magi2_preview.vae_tiling import decode_spatial_tiles

                decoded = decode_spatial_tiles(
                    value, decode, tile_size=tile_size,
                    overlap=self.options.vae_decode_tile_overlap,
                )
            else:
                decoded = decode(value)
        finally:
            self._vae.first_chunk_size = released_first
            self._vae.step_size = released_step
        if isinstance(decoded, list):
            decoded = torch.cat(decoded, dim=0)
        frames = decoded[0].detach().permute(1, 0, 2, 3).to(
            device="cpu", dtype=torch.float32, memory_format=torch.contiguous_format, copy=True
        )
        return frames.mul_(0.5).add_(0.5).clamp_(0.0, 1.0)

    def offload_vae(self) -> None:
        if self._vae is not None:
            self._vae.to("cpu")
        if getattr(self, "_audio_vae", None) is not None:
            if getattr(self, "_audio_restore_device", None) is None:
                self._audio_restore_device = self._audio_vae.device
            self._audio_vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _configure_inference_decoupled_topk(self) -> None:
        schedule = getattr(self, "_inference_decoupled_topk_schedule", None)
        if schedule is None or not schedule.enabled:
            return
        if getattr(self, "_sampler_graph_mode", "off") != "off":
            raise ValueError("MAGI-2 inference decoupled top-k is incompatible with Magi2PreparedTransformerGraph.")
        from mirai.core.models.magi2_preview.inference_topk import (
            Magi2InferenceTopKLayerTelemetry,
        )

        layers = tuple(iter_magi2_moe_layers(self.transformer))
        if not layers:
            raise ValueError("MAGI-2 inference decoupled top-k found no routed MoE layers.")
        telemetry: dict[str, Any] = {}
        for ordinal, (name, module) in enumerate(layers):
            match = re.search(r"(?:^|\.)block\.layers\.(\d+)(?:\.|$)", name)
            layer_index = int(match.group(1)) if match else ordinal
            layer_telemetry = Magi2InferenceTopKLayerTelemetry(
                layer_index=layer_index,
                module_name=name,
                total_experts=int(module.flatten_num_experts),
                num_heads=int(module.num_heads),
                head_experts=int(module.num_experts),
            )

            def topk_override(
                owner: Any,
                *,
                _layer_index: int = layer_index,
                _schedule: Any = schedule,
            ) -> tuple[int, int] | None:
                _ = owner
                return _schedule.resolve_inference_decoupled_topk(
                    _layer_index,
                    getattr(self, "_inference_decoupled_topk_timestep_bucket", None),
                )

            def topk_observer(
                topk_indices: torch.Tensor,
                k1: int,
                k2: int,
                k_train: int,
                *,
                _telemetry: Any = layer_telemetry,
            ) -> None:
                _telemetry.observe(topk_indices, k1, k2, k_train)

            module._mirai_inference_decoupled_topk = topk_override
            module._mirai_inference_topk_observer = topk_observer
            telemetry[name] = layer_telemetry
        self._inference_decoupled_topk_telemetry = telemetry

    def resolve_inference_decoupled_topk(
        self,
        layer_index: int,
        timestep_bucket: int | float | None = None,
    ) -> tuple[int, int] | None:
        schedule = getattr(self, "_inference_decoupled_topk_schedule", None)
        if schedule is None:
            return None
        return schedule.resolve_inference_decoupled_topk(layer_index, timestep_bucket)

    @contextmanager
    def _inference_decoupled_topk_timestep(self, timesteps: Any):
        if getattr(self, "_inference_decoupled_topk_schedule", None) is None:
            yield
            return
        values = torch.as_tensor(timesteps).detach().float()
        bucket = float(values.mean().cpu()) if values.numel() else 0.0
        previous = getattr(self, "_inference_decoupled_topk_timestep_bucket", None)
        self._inference_decoupled_topk_timestep_bucket = bucket
        try:
            yield
        finally:
            self._inference_decoupled_topk_timestep_bucket = previous

    def get_ready_surrogate_report(self):
        """Per-layer dispatch counts from the latest completed preview."""
        return {k: dict(v) for k, v in getattr(self, "_ready_surrogate_report", {}).items()}

    def get_inference_decoupled_topk_report(self) -> dict[str, Any]:
        telemetry = getattr(self, "_inference_decoupled_topk_telemetry", {}) or {}
        if getattr(self, "_inference_decoupled_topk_schedule", None) is None:
            return {"enabled": False}
        layers = {
            name: layer.report()
            for name, layer in telemetry.items()
        }
        unique = sum(int(item["unique_experts"]) for item in layers.values())
        total = sum(int(item["total_experts"]) for item in layers.values())
        readers: dict[str, dict[str, Any]] = {}
        stream_read_bytes = 0
        for name, store in getattr(self, "_expert_stores", {}).items():
            reader = getattr(store, "_packed_range_reader", None)
            snapshot = reader.snapshot() if reader is not None and callable(getattr(reader, "snapshot", None)) else None
            if not snapshot:
                continue
            readers[name] = dict(snapshot)
            stream_read_bytes += int(snapshot.get("read_bytes", 0))
        return {
            "enabled": True,
            "layers": layers,
            "overall": {
                "unique_experts": unique,
                "total_experts": total,
                "unique_experts_union_fraction": (unique / total) if total else 0.0,
            },
            "stream_disk": {
                "read_bytes": stream_read_bytes,
                "readers": readers,
            },
            "stream_disk_read_bytes": stream_read_bytes,
        }

    def get_model_extension_capabilities(self) -> ModelExtensionCapabilities:
        return ModelExtensionCapabilities(
            adapter_target_presets=True,
            adapter_runtime_controls=True,
            adapter_type_controls=True,
            inference_decoupled_topk=True,
        )

    def get_memory_feature_capabilities(self) -> MemoryFeatureCapabilities:
        return MemoryFeatureCapabilities(
            block_swap=True,
            quantized_frozen_weights=True,
            packed_frozen_weight_state=True,
            weight_residency_strategy=True,
            runtime_offload_flush=True,
            expert_tensor_specs=True,
            expert_weight_access_policy=True,
            quantize_experts_on_load=True,
            expert_on_load_formats=MAGI2_FROZEN_WEIGHT_QUANTIZATION_FORMATS,
            family_packed_weight_format=bool(
                getattr(self, "_expert_shared_basis_rank", 0) or getattr(self, "_expert_mixture_basis_rank", 0)
            ),
            router_quantization_policy=True,
            moe_kernel_backend=True,
        )

    def _configured_expert_rotation_mode(self) -> str:
        configured = getattr(self, "_expert_quantization_rotation", "off")
        if configured == "learned":
            return "learned"
        if configured == "hadamard" or getattr(self, "_expert_rotation_group_size", 0):
            return "hadamard"
        return "off"

    def _restore_packed_experts(
        self, transformer: nn.Module, *,
        pruning_digest: bytes | None = None, consolidation_digest: bytes | None = None,
        shared_basis_rank: int | None = None,
        mixture_basis: tuple[int, int, str] | None = None,
    ) -> None:
        from mirai.core.models.magi2_preview.packed_experts import load_magi2_nf4_packed_state

        expected_metadata = {
            "model_variant": str(self.model_config.params.variant),
            "denoiser_subfolder": str(getattr(self.model_config.params, "denoiser_subfolder", "transformer") or "transformer"),
        }
        quant_format = self._frozen_weight_quantization if shared_basis_rank is None and mixture_basis is None else (
            "shared_basis" if shared_basis_rank is not None else "mixture_basis"
        )
        if shared_basis_rank is not None or mixture_basis is not None:
            from mirai.core.models.magi2_preview.basis_experts import MAGI2_BASIS_SOURCE_METADATA

            expected_metadata[MAGI2_BASIS_SOURCE_METADATA] = self._expert_basis_source_sha256

        def validate_prefix(count: int, total: int) -> None:
            self._validate_packed_prefix(count, total, self._residency_request)

        self._expert_stores = load_magi2_nf4_packed_state(
            self._packed_expert_state_path, transformer, blocksize=self._nf4_blocksize,
            quant_format=quant_format,
            weight_residency_strategy="layer_pingpong" if getattr(self, "_layer_pingpong", False) else "disabled",
            pinned_host_layers=getattr(self, "_packed_pinned_host_layers", None),
            host_ring_slots=getattr(self, "_packed_host_ring_slots", 2),
            disk_backend=getattr(self, "_packed_stream_backend", "staged"),
            resident_layer_count=getattr(self, "_packed_vram_resident_layers", 0),
            packed_vram_budget_gib=getattr(self, "_packed_vram_budget_gib", 0.0),
            validate_resident_prefix=validate_prefix,
            expected_shared_basis_rank=shared_basis_rank,
            expected_mixture_basis=mixture_basis,
            retain_mapped_buffers=getattr(self, "_retain_mapped_expert_buffers", False),
            range_read_backend=(
                self._packed_stream_backend
                if getattr(self, "_stream_expert_artifact", False) and self._packed_stream_backend in {"staged", "direct_io", "io_uring", "gds"}
                else None
            ),
            stream_cache_bytes=getattr(self, "_packed_stream_cache_bytes", 0),
            stream_staging_bytes=getattr(self, "_packed_stream_staging_bytes", None),
            stream_prefetch_depth=getattr(self, "_packed_stream_prefetch_depth", 0),
            stream_overlap_telemetry=getattr(self, "_packed_stream_overlap_telemetry", False),
            stream_persistent_wave_arena=getattr(self, "_packed_stream_persistent_wave_arena", False),
            stream_readv_slot_bank=getattr(self, "_packed_stream_readv_slot_bank", False),
            stream_native_victim_select=getattr(self, "_packed_stream_native_victim_select", False),
            stream_zero_copy_reads=getattr(self, "_packed_stream_zero_copy_reads", False),
            stream_cache_eviction=getattr(self, "_packed_stream_cache_eviction", "lru"),
            expert_read_gap_bytes=getattr(self, "_expert_read_gap_bytes", 0),
            stream_cache_pin_layers=getattr(self, "_packed_stream_cache_pin_layers", 0),
            stream_cache_pinned_fraction=getattr(self, "_packed_stream_cache_pinned_fraction", 0.0),
            stream_lossless_pages=getattr(self, "_packed_lossless_pages", False),
            stream_adaptive_backward=getattr(self, "_packed_adaptive_backward", False),
            stream_cache_exclusive_vram=getattr(self, "_packed_stream_cache_exclusive_vram", False),
            stream_share_host_runs=getattr(self, "_packed_share_host_runs", False),
            stream_gds_batch_depth=getattr(self, "_packed_stream_gds_batch_depth", 0),
            stream_gds_vram_lookahead_slots=getattr(self, "_packed_stream_gds_vram_lookahead_slots", 0),
            stream_gds_allow_compat=getattr(self, "_packed_stream_gds_allow_compat", False),
            stream_io_uring_flags=getattr(self, "_packed_stream_io_uring_flags", ()),
            stream_write_combined_staging=getattr(self, "_packed_stream_write_combined_staging", False),
            stream_cuda_batch_copy=getattr(self, "_packed_stream_cuda_batch_copy", False),
            require_native_nvfp4_layout=getattr(self, "_native_nvfp4_layout", False),
            nvfp4_scale_rule=getattr(self, "_nvfp4_scale_rule", "standard"),
            rotation_selection=getattr(self, "_expert_quantization_rotation", "off"),
            fused_iq1=getattr(self, "_expert_fused_iq1", False),
            expected_pruning_digest=pruning_digest, expected_consolidation_digest=consolidation_digest,
            expected_metadata=expected_metadata,
        )
        self._mirai_layer_residency = getattr(transformer, "_mirai_layer_residency", None)
        self._resolved_packed_vram_resident_layers = sum(
            getattr(store, "_packed_range_reader", None) is None and getattr(store, "_layer_residency", None) is None
            for store in self._expert_stores.values()
        )
        expected_mode = self._configured_expert_rotation_mode()
        configured_rotation = getattr(self, "_expert_quantization_rotation", "off")
        rotation_group_size = getattr(self, "_expert_rotation_group_size", 0)
        for store in self._expert_stores.values():
            store_mode = getattr(store, "rotation_mode", "off")
            if configured_rotation == "learned":
                if store_mode != "learned" or not getattr(store, "learned_rotation_fingerprint", ""):
                    raise ValueError("MAGI-2 packed artifact is missing learned expert rotation lineage.")
            elif store_mode == "learned":
                raise ValueError("MAGI-2 packed artifact contains learned rotations without the learned rotation selection.")
            elif store_mode == "hadamard" and not rotation_group_size:
                raise ValueError("MAGI-2 packed artifact contains Hadamard rotations without expert_rotation_group_size.")
        if rotation_group_size and expected_mode == "hadamard" and any(
            getattr(store, "rotation_group_size", 0) != rotation_group_size
            for store in self._expert_stores.values()
        ):
            raise ValueError("MAGI-2 packed artifact does not match the requested expert rotation.")
        self._configure_overlap_telemetry_hooks(transformer)

    def _clear_overlap_telemetry_hooks(self) -> None:
        handles = getattr(self, "_overlap_telemetry_hooks", ())
        for handle in handles:
            handle.remove()
        self._overlap_telemetry_hooks = ()
        self._drain_active_overlap_scopes()

    def _drain_active_overlap_scopes(self) -> None:
        active_scopes = getattr(self, "_active_overlap_scopes", None)
        if active_scopes:
            while active_scopes:
                entry = active_scopes.pop()
                scope = entry[1] if isinstance(entry, tuple) else entry
                if scope is None:
                    continue
                try:
                    scope.__exit__(None, None, None)
                except Exception:
                    pass
        self._overlap_block_forward_depth = 0

    def _drain_active_block_swap_indices(self) -> None:
        active = getattr(self, "_active_block_swap_indices", None)
        manager = getattr(self, "_block_swap_manager", None)
        if active:
            while active:
                idx = active.pop()
                if manager is not None:
                    try:
                        manager.after_block(idx)
                    except Exception:
                        pass

    @contextmanager
    def _runtime_forward_scope(self):
        try:
            yield
        finally:
            self._drain_active_overlap_scopes()
            self._drain_active_block_swap_indices()

    def _configure_overlap_telemetry_hooks(self, transformer: Any) -> None:
        self._clear_overlap_telemetry_hooks()
        if not getattr(self, "_packed_stream_overlap_telemetry", False):
            return
        telemetry = None
        for store in self._expert_stores.values():
            view = getattr(store, "_packed_range_reader", None)
            reader = getattr(view, "reader", None)
            candidate = getattr(reader, "overlap_telemetry", None)
            if candidate is not None:
                telemetry = candidate
                break
        block = getattr(transformer, "block", None)
        layers = getattr(block, "layers", None)
        if telemetry is None or layers is None:
            return
        active_scopes: list[Any] = []
        self._active_overlap_scopes = active_scopes
        self._overlap_block_forward_depth = 0
        handles = []

        def _block_pre_hook(_mod: Any, _inputs: tuple[Any, ...]) -> None:
            self._overlap_block_forward_depth = int(getattr(self, "_overlap_block_forward_depth", 0)) + 1

        def _block_post_hook(_mod: Any, _inputs: tuple[Any, ...], _output: Any) -> None:
            self._overlap_block_forward_depth = max(0, int(getattr(self, "_overlap_block_forward_depth", 0)) - 1)

        handles.append(block.register_forward_pre_hook(_block_pre_hook))
        handles.append(block.register_forward_hook(_block_post_hook))
        for idx, layer in enumerate(layers):
            block_id = f"block.layers.{idx}"

            def _pre_hook(_mod: Any, inputs: tuple[Any, ...], _bid: str = block_id) -> None:
                # Skip gradient-checkpointing backward recomputation passes so
                # block compute time is never double-counted per forward pass.
                if bool(getattr(block, "gradient_checkpointing", False)) and int(
                    getattr(self, "_overlap_block_forward_depth", 0)
                ) <= 0:
                    return
                if telemetry._active_compute_block.get() == _bid:
                    return
                first = inputs[0] if inputs else None
                stream = (
                    torch.cuda.current_stream(first.device)
                    if torch.is_tensor(first) and first.is_cuda
                    else None
                )
                scope = telemetry.block_compute_scope(_bid, stream=stream)
                scope.__enter__()
                active_scopes.append((_bid, scope))

            def _post_hook(
                _mod: Any, _inputs: tuple[Any, ...], _output: Any, _bid: str = block_id
            ) -> None:
                if active_scopes and active_scopes[-1][0] == _bid:
                    _, scope = active_scopes.pop()
                    scope.__exit__(None, None, None)

            handles.append(layer.register_forward_pre_hook(_pre_hook))
            handles.append(layer.register_forward_hook(_post_hook))
        self._overlap_telemetry_hooks = tuple(handles)

    def save_packed_frozen_weight_state(
        self,
        path: Any,
        *,
        metadata: dict[str, str] | None = None,
    ) -> Any:
        from mirai.core.models.compressed_weights.packed.packed_storage_alignment import GDS_STORAGE_ALIGNMENT_BYTES
        from mirai.core.models.magi2_preview.packed_experts import (
            save_magi2_nf4_packed_state,
        )

        if getattr(self, "_expert_shared_basis_rank", 0) or getattr(self, "_expert_mixture_basis_rank", 0):
            from mirai.core.models.magi2_preview.basis_experts import MAGI2_BASIS_SOURCE_METADATA

            metadata = {**(metadata or {}), MAGI2_BASIS_SOURCE_METADATA: self._expert_basis_source_sha256}
        return save_magi2_nf4_packed_state(
            path, self.transformer, metadata=metadata,
            storage_alignment_bytes=(
                GDS_STORAGE_ALIGNMENT_BYTES if getattr(self, "_packed_stream_backend", "auto") in {"direct_io", "io_uring", "gds"} else 0
            ),
            pruning_digest=self._expert_pruning_digest if self._expert_pruning_plan_path else None,
            consolidation_digest=(
                self._expert_pruning_digest if getattr(self, "_expert_consolidation_plan_path", "") else None
            ),
            fuse_gate_up=(getattr(self.model_config.params, "family_params", None) or {}).get(
                "nf4_fuse_gate_up", False
            ),
        )

    def _quantizes_experts_on_load(self) -> bool:
        """Whether the checkpoint load itself packs the routed expert stack."""
        return bool(
            self._quantize_experts_on_load
            and self._frozen_weight_quantization
            in MAGI2_FROZEN_WEIGHT_QUANTIZATION_FORMATS
        )

    def _transformer_device(self) -> torch.device | None:
        for parameter in self.transformer.parameters():
            return parameter.device
        return None

    def packed_grouped_gemm_warmup_problems(self, row_buckets, *, dtype):
        from mirai.core.moe.runtime.autotune_warmup import (
            PACKED_GROUPED_GEMM_FORMATS,
            PackedGroupedGemmWarmupProblem,
        )

        from .quantized_experts import MAGI2_FUSED_GATE_UP

        problems = {}
        for _, module in iter_magi2_moe_layers(self.transformer):
            store = magi2_expert_store(module)
            if store is None or store.quant_format not in PACKED_GROUPED_GEMM_FORMATS:
                continue
            if store.quant_format == "fp8" and not getattr(self, "_fused_fp8_experts", False):
                continue
            span = store.cuda_arena_group_span(dtype)
            group_counts = {span, store.num_groups % span} - {0}
            if getattr(module, "_mirai_expert_lora", None) is not None:
                group_counts = {1}
            keys = (MAGI2_FUSED_GATE_UP, "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
            for key in keys:
                _, width_in, width_out = store.expert_weight_shape(key)
                for groups in sorted(group_counts):
                    problem = PackedGroupedGemmWarmupProblem(
                        store.quant_format, groups, width_in, width_out, row_buckets,
                        transposed_storage=store.has_native_fp4_layout,
                    )
                    problems[problem] = None
        return tuple(problems)

    def get_expert_tensor_specs(self) -> list[ExpertTensorSpec]:
        """Declare the router projection and the three routed tensors per layer.

        Everything else in a MAGI-2 MoE layer -- the expert bias buffer, the two
        shared experts, the hyper-connection state, and the norms -- is outside
        the routed expert stack and is not described here, because none of it is
        addressable on the packed ``head * num_experts + expert`` axis.
        """
        specs: list[ExpertTensorSpec] = []
        for module_name, module in iter_magi2_moe_layers(self.transformer):
            store = magi2_expert_store(module)
            packed_gate = getattr(module, "_mirai_router_weight_int8", None)
            gate = module.gate if packed_gate is None else packed_gate
            specs.append(
                ExpertTensorSpec(
                    name=f"{module_name}.gate",
                    owner_module=module_name,
                    tensor_name="gate",
                    role="router",
                    layout=("out", "in"),
                    shape=tuple(int(dim) for dim in gate.shape),
                    dtype=str(gate.dtype),
                    quantizable=True,
                    adapter_targetable=True,
                    routed=False,
                    router=True,
                )
            )
            for tensor_name, role in MAGI2_ROUTED_EXPERT_TENSORS:
                if store is not None:
                    shape = store.expert_weight_shape(tensor_name)
                    dtype = store.quant_format
                else:
                    tensor = getattr(module, tensor_name)
                    shape = tuple(int(dim) for dim in tensor.shape)
                    dtype = str(tensor.dtype)
                specs.append(
                    ExpertTensorSpec(
                        name=f"{module_name}.{tensor_name}",
                        owner_module=module_name,
                        tensor_name=tensor_name,
                        role=role,
                        layout=("expert", "out", "in"),
                        shape=tuple(int(dim) for dim in shape),
                        dtype=dtype,
                        quantizable=True,
                        # The shipped LoRA presets target attention and the
                        # router only; the packed expert axis carries no adapter.
                        adapter_targetable=False,
                        routed=True,
                    )
                )
        return list(validate_expert_tensor_specs(specs))

    def configure_moe_optimization_policy(self, policy: Any) -> None:
        if getattr(policy, "flashinfer_graph_max_tokens", 0):
            raise ValueError("MAGI-2 does not support memory.flashinfer_graph_max_tokens.")
        profile = None
        cpu_fp8 = None
        if getattr(policy, "expert_cpu_offload_policy", "static_tokens") == "roofline":
            if self._cpu_expert_max_tokens:
                raise ValueError("MAGI-2 roofline scheduling requires expert_cpu_max_tokens=0.")
            if (
                not self._stream_expert_artifact or not self._packed_expert_state_path
                or self._packed_stream_backend not in {"staged", "direct_io", "io_uring"}
            ):
                raise ValueError("MAGI-2 roofline scheduling requires a host-backed packed stream.")
            from mirai.core.moe.runtime.hetero_cpu_gpu_balance import (
                hetero_checkpoint_source, load_hetero_expert_profile,
            )

            profile = load_hetero_expert_profile(policy.expert_cpu_roofline_profile_path)
            configured_rank = getattr(self, "_configured_lora_rank", None)
            if configured_rank is not None and getattr(profile, "training_lora_rank", configured_rank) != configured_rank:
                raise ValueError("MAGI-2 training profile rank does not match adapter.rank.")
            source = hetero_checkpoint_source(profile.protocol)
            if source is not None:
                from mirai.core.models.magi2_preview.packed_experts import verify_magi2_fp8_checkpoint_group

                verify_magi2_fp8_checkpoint_group(
                    self.transformer, self._expert_stores, layer=source.layer, group=source.physical_group,
                    manifest_sha256=source.manifest_sha256, group_payload_sha256=source.group_payload_sha256,
                )
            if getattr(policy, "expert_cpu_fp8_library_path", ""):
                if profile.expert_format != "fp8":
                    raise ValueError("The FP8 CPU lane requires an FP8 expert profile.")
                from mirai.core.models.compressed_weights.execution.fp8_cpu import NativeCpuFp8

                cpu_fp8 = NativeCpuFp8(policy.expert_cpu_fp8_library_path)
        router_mode = str(getattr(policy, "router_quantization", "disabled"))
        if self._router_int8_enabled and router_mode != "int8_per_channel":
            raise ValueError("Changing MAGI-2 router storage requires reloading the source model.")
        if router_mode == "int8_per_channel":
            params = self.model_config.params
            if getattr(params, "router_fp32_master", False):
                raise ValueError("MAGI-2 INT8 router storage is incompatible with an FP32 router master.")
            if str(getattr(params, "expert_precision_calibration", "off")).strip().lower() in {"imatrix", "alphaq"}:
                raise ValueError("MAGI-2 precision calibration requires the original router weights.")
        self._cpu_roofline_profile = profile
        self._cpu_fp8 = cpu_fp8
        self._moe_optimization_policy = policy
        self._attach_moe_execution()

    def configure_moe_token_chunking(self, policy: Any) -> None:
        """Apply a bounded token schedule to grouped expert execution."""

        self._moe_token_chunk_policy = (
            policy if int(getattr(policy, "token_chunk_size", 0)) > 0 else None
        )
        self._attach_moe_execution()

    def configure_expert_feature_cache(self, cache: Any) -> None:
        """Arm (or clear) cross-timestep expert-branch reuse on the MoE seam."""
        self._expert_feature_cache = cache if getattr(cache, "enabled", False) else None
        self._attach_moe_execution()

    def _attach_moe_execution(self) -> None:
        """Resolve and bind the expert-execution seam for the current storage.

        Called both when the policy arrives and after quantization replaces the
        dense expert parameters, because the storage format decides which
        execution paths the policy can resolve to.
        """
        from mirai.core.models.magi2_preview.grouped_moe import (
            Magi2GroupedMoEBackend,
            Magi2GroupedMoEPolicyError,
            Magi2QuantizedGroupedMoEBackend,
            attach_grouped_moe_backend,
            resolve_magi2_moe_execution,
            validate_grouped_moe_backend_support,
        )

        quantized = bool(self._expert_stores)
        policy = self._moe_optimization_policy
        token_chunk_size = int(
            getattr(getattr(self, "_moe_token_chunk_policy", None), "token_chunk_size", 0)
        )
        plan = resolve_magi2_moe_execution(
            policy,
            quantized_experts=quantized,
            # A configured stream can have an empty suffix when the prefix fits.
            packed_stream_bound=quantized and (
                getattr(self, "_layer_pingpong", False)
                or bool(getattr(self, "_packed_vram_resident_layers", 0) or getattr(self, "_packed_vram_budget_gib", 0))
                or all(getattr(store, "_packed_range_reader", None) is not None
                       for store in self._expert_stores.values())
            ),
        )
        if getattr(self, "_shared_expert_overlap", False) and (plan is None or not quantized):
            raise Magi2GroupedMoEPolicyError("MAGI-2 shared_expert_overlap requires grouped packed experts.")
        if plan is not None:
            validate_grouped_moe_backend_support(
                plan, device=self._transformer_device()
            )
        if plan is None:
            backend = None
        elif quantized:
            self._bind_quantized_expert_runtime_policy()
            backend = Magi2QuantizedGroupedMoEBackend(
                plan,
                token_chunk_size=token_chunk_size,
                expert_autograd=str(
                    getattr(policy, "moe_expert_autograd", "standard")
                ),
                activation_backend=str(
                    getattr(policy, "moe_activation_backend", "torch")
                ),
                cpu_expert_max_tokens=getattr(self, "_cpu_expert_max_tokens", 0),
                cpu_roofline_profile=getattr(self, "_cpu_roofline_profile", None),
                cpu_fp8=getattr(self, "_cpu_fp8", None),
                int8_expert_checkpoint=getattr(self, "_int8_expert_checkpoint", False),
                int8_expert_checkpoint_offload=getattr(self, "_int8_expert_checkpoint_offload", False),
                int8_expert_checkpoint_lz4=getattr(self, "_int8_expert_checkpoint_lz4", False),
                int8_expert_checkpoint_bitpack=getattr(self, "_int8_expert_checkpoint_bitpack", False),
                expert_lora_overlap=getattr(self, "_expert_lora_overlap", False),
                shared_expert_overlap=getattr(self, "_shared_expert_overlap", False),
                expert_lora_group_size=getattr(self, "_expert_lora_group_size", 0),
                expert_lora_fused_add=getattr(self, "_expert_lora_fused_add", False),
                expert_lora_padding_percent=getattr(self, "_expert_lora_padding_percent", 0),
                fused_fp4=getattr(self, "_fused_fp4_experts", False),
                fused_gguf=getattr(self, "_fused_gguf_experts", False),
                fused_int4=getattr(self, "_fused_int4_experts", False),
                fused_fp8=getattr(self, "_fused_fp8_experts", False),
                fused_nf4=getattr(self, "_fused_nf4_experts", False),
                persistent_packed=getattr(self, "_persistent_packed_experts", False),
                packed_graph_cache_size=getattr(self, "_packed_graph_cache_size", 0),
                paged_graph_provider=getattr(self, "_paged_expert_binding", None),
                device_group_offsets=getattr(self, "_moe_device_group_offsets", False),
            )
        else:
            backend = Magi2GroupedMoEBackend(
                plan,
                token_chunk_size=token_chunk_size,
                expert_autograd=str(getattr(policy, "moe_expert_autograd", "standard")),
                activation_backend=str(
                    getattr(policy, "moe_activation_backend", "torch")
                ),
                device_group_offsets=getattr(self, "_moe_device_group_offsets", False),
            )
        cache = getattr(self, "_expert_feature_cache", None)
        if cache is not None and getattr(cache, "enabled", False):
            if getattr(self, "_shared_expert_overlap", False):
                raise Magi2GroupedMoEPolicyError("shared_expert_overlap cannot use the inference expert feature cache.")
            if getattr(policy, "moe_expert_autograd", "standard") == "relay_per_expert":
                raise Magi2GroupedMoEPolicyError("Relay does not support expert feature caching.")
            from mirai.core.moe.runtime.expert_feature_cache import (
                CachedExpertExecution,
            )

            if backend is None:
                raise Magi2GroupedMoEPolicyError(
                    "inference.expert_feature_cache needs the grouped "
                    "expert-execution seam to expose per-branch features; set "
                    "memory.moe_kernel_backend='grouped'."
                )
            backend = CachedExpertExecution(inner=backend, cache=cache)
        if (
            getattr(policy, "router_quantization", "disabled") == "int8_per_channel"
            and not self._router_int8_enabled
            and (quantized or not getattr(self, "_expert_precision_plan_path", ""))
        ):
            from mirai.core.models.magi2_preview.router_weights import pack_magi2_router_weights

            pack_magi2_router_weights(self.transformer)
            self._router_int8_enabled = True
        attach_grouped_moe_backend(self.transformer, backend)
        # The grouped attach rebinds the execution seam this family's routing
        # telemetry rides on, so the tap is re-wrapped around whatever backend
        # the policy just selected.
        self._reattach_routing_collapse_tap()

    def _enable_routing_collapse_telemetry(self) -> None:
        """Arm the opt-in routing-collapse telemetry for this family.

        MAGI-2 carries no balance loss and no router statistic of its own, so
        the metrics come from a monitoring tap on the expert-execution seam.
        """
        from mirai.core.models.magi2_preview.routing_collapse import (
            Magi2RoutingCollapseState,
            attach_routing_collapse_tap,
        )

        state = Magi2RoutingCollapseState.create()
        attach_routing_collapse_tap(self.transformer, state.observer)
        self._routing_collapse = state

    def _reattach_routing_collapse_tap(self) -> None:
        """Re-wrap the execution seam after a backend change; no-op when off."""
        state = getattr(self, "_routing_collapse", None)
        if state is None:
            return
        from mirai.core.models.magi2_preview.routing_collapse import (
            attach_routing_collapse_tap,
        )

        attach_routing_collapse_tap(self.transformer, state.observer)

    def _bind_quantized_expert_runtime_policy(self) -> None:
        """Push the configured dequantization granularity onto every store."""
        policy = self._moe_optimization_policy
        for store in self._expert_stores.values():
            store.expert_ready_window = getattr(self, "_expert_ready_window", 0)
            store.set_expert_weight_access_policy(
                expert_weight_access=getattr(policy, "expert_weight_access", "auto"),
                expert_dequant_chunk_size=int(
                    getattr(policy, "expert_dequant_chunk_size", 0)
                ),
            )

    def enable_quantized_frozen_weights(self, quant_type: str, **kwargs: Any) -> None:
        """Store the routed expert stack in a packed frozen format.

        With ``memory.quantize_experts_on_load`` the packing already happened
        while the checkpoint was read and this call only rebinds the runtime
        policy; without it the dense stack is converted layer by layer here,
        which requires the released BF16 experts to have been loaded first.
        """
        scheme = str(quant_type).strip().lower()
        if scheme not in MAGI2_FROZEN_WEIGHT_QUANTIZATION_FORMATS:
            raise ValueError(
                "MAGI-2 Preview implements memory.frozen_weight_quantization="
                + " or ".join(
                    f"'{value}'" for value in MAGI2_FROZEN_WEIGHT_QUANTIZATION_FORMATS
                )
                + f"; got '{scheme}'."
            )
        strategy = str(kwargs.pop("strategy", "auto")).strip().lower()
        if strategy not in {"", "auto", "disabled", "none", "compressed_weights"}:
            raise ValueError(
                "MAGI-2 frozen-weight quantization strategy must be 'auto' or "
                "'compressed_weights'."
            )
        block_size = int(kwargs.pop("block_size", self._nf4_blocksize))
        precision_plan_path = str(kwargs.pop("precision_plan_path", "") or "").strip()
        if kwargs:
            raise ValueError(
                "Unsupported MAGI-2 frozen-weight quantization options: "
                + ", ".join(sorted(kwargs))
                + "."
            )
        if self._expert_stores and any(store.quant_format != scheme for store in self._expert_stores.values()):
            raise ValueError("MAGI-2 expert storage already contains a different packed format.")
        self._frozen_weight_quantization = scheme
        self._nf4_blocksize = block_size
        if precision_plan_path:
            if getattr(self, "_nvfp4_scale_rule", "standard") != "standard":
                raise ValueError("MAGI-2 adaptive NVFP4 scaling does not support precision plans.")
            from mirai.core.models.magi2_preview.mixed_experts import (
                Magi2MixedExpertStore,
                quantize_magi2_mixed_experts,
            )

            if not self._expert_stores:
                self._expert_stores = quantize_magi2_mixed_experts(
                    self.transformer, plan_path=precision_plan_path, base_format=scheme,
                    blocksize=block_size,
                    rotation_group_size=self._expert_rotation_group_size,
                    rotation_mode=self._configured_expert_rotation_mode(),
                fused_iq1=getattr(self, "_expert_fused_iq1", False),
                )
            elif (
                self._applied_expert_precision_plan != precision_plan_path
                or not all(isinstance(store, Magi2MixedExpertStore) for store in self._expert_stores.values())
            ):
                raise ValueError("A MAGI-2 precision plan cannot replace an existing packed store.")
            self._applied_expert_precision_plan = precision_plan_path
        elif not self._expert_stores:
            from mirai.core.models.magi2_preview.quantized_experts import (
                quantize_magi2_experts_in_place,
            )

            self._expert_stores = quantize_magi2_experts_in_place(
                self.transformer, blocksize=block_size, quant_format=scheme,
                native_nvfp4_layout=getattr(self, "_native_nvfp4_layout", False),
                nvfp4_scale_rule=getattr(self, "_nvfp4_scale_rule", "standard"),
                fused_iq1=getattr(self, "_expert_fused_iq1", False),
            )
        self._attach_moe_execution()

    def has_quantized_frozen_weights(self) -> bool:
        return bool(self._expert_stores or self._packed_companion_linears or self._packed_norms or self._router_int8_enabled)

    def get_quantized_frozen_weight_report(self) -> dict[str, Any] | None:
        if not self.has_quantized_frozen_weights():
            return None
        stores = list(self._expert_stores.values())
        companion_projections = [
            projection
            for module in self._packed_companion_linears
            for projection in module._mirai_companion_projections
        ]
        companion_bytes = sum(
            buffer.numel() * buffer.element_size()
            for projection in companion_projections for buffer in projection.buffers()
        )
        routers = [
            module for _, module in iter_magi2_moe_layers(self.transformer)
            if hasattr(module, "_mirai_router_weight_int8")
        ] if self._router_int8_enabled else []
        router_numel = sum(module._mirai_router_weight_int8.numel() for module in routers)
        router_bytes = router_numel + sum(
            module._mirai_router_weight_scale.numel() * module._mirai_router_weight_scale.element_size()
            for module in routers
        )
        norm_numel = sum(module._mirai_norm_weight_int8.numel() for module in self._packed_norms)
        norm_bytes = norm_numel + sum(
            module._mirai_norm_weight_scale.numel() * module._mirai_norm_weight_scale.element_size()
            for module in self._packed_norms
        )
        return {
            "strategy": "compressed_weights",
            "quant_format": (
                stores[0].quant_format if stores else
                self._companion_weight_quantization if companion_projections else "int8"
            ),
            "companion_quant_format": self._companion_weight_quantization,
            "mixed_precision": bool(stores and getattr(stores[0], "is_mixed_precision", False)),
            "linear_modules": len(self._packed_companion_linears),
            "grouped_expert_modules": len(stores),
            "router_modules": len(routers),
            "norm_modules": len(self._packed_norms),
            "router_quantization": "int8_per_channel" if routers else "disabled",
            "quantized_tensors": (
                len(MAGI2_ROUTED_EXPERT_TENSORS) * len(stores)
                + len(companion_projections) + len(routers) + len(self._packed_norms)
            ),
            "quantized_numel": router_numel + norm_numel + sum(store.quantized_numel() for store in stores) + sum(
                projection.frozen_quantized_numel() for projection in companion_projections
            ),
            "packed_bytes": sum(store.payload_bytes() for store in stores) + companion_bytes + router_bytes + norm_bytes,
            "expert_weight_access": stores[0].expert_weight_access if stores else None,
            "expert_dequant_chunk_size": stores[0].expert_dequant_chunk_size if stores else None,
        }

    def preserves_native_parameter_dtypes(self) -> bool:
        return True

    def casts_trainable_tensors_for_quantized_base(self) -> bool:
        return bool(self._expert_stores or self._packed_companion_linears)

    def get_sparse_moe_capabilities(self) -> SparseMoECapabilities:
        arch = self.runtime_config.arch_config
        return SparseMoECapabilities(
            is_sparse_moe=True,
            architecture="MAGI-2 multi-head sparse MoE flow transformer",
            routing="per-head sigmoid top-k with learned expert bias",
            routing_granularity="token-per-head",
            num_routed_experts=int(arch.moe_config.num_experts),
            num_shared_experts=2,
            num_activated_experts=int(arch.moe_config.top_k),
            # The family emits no router statistic of its own; the opt-in
            # routing-collapse tap is what makes routing observable here.
            emits_router_metrics=getattr(self, "_routing_collapse", None) is not None,
        )

    def get_adapter_target_presets(self) -> dict[str, list[str]]:
        return {key: list(value) for key, value in MAGI2_TARGET_PRESETS.items()}

    def set_adapter_config(self, adapter_config: Any) -> None:
        if str(getattr(adapter_config, "type", "lora")).strip().lower() != "lora":
            raise ValueError("MAGI-2 Preview currently supports adapter.type='lora'.")
        ladder_side_enabled = bool(getattr(adapter_config, "ladder_side_enabled", False))
        ladder_side_mode = str(getattr(adapter_config, "ladder_side_mode", "standalone")).strip().lower()
        if ladder_side_enabled:
            if ladder_side_mode not in {"standalone", "combined"}:
                raise ValueError(
                    f"MAGI-2 adapter.ladder_side_mode must be 'standalone' or 'combined', got {ladder_side_mode!r}."
                )
            if bool(getattr(adapter_config, "perft_e_enabled", False)):
                raise ValueError("MAGI-2 Ladder Side-Tuning cannot be combined with PERFT-E.")
            if str(getattr(adapter_config, "expert_selection", "all")).strip().lower() != "all":
                raise ValueError("MAGI-2 Ladder Side-Tuning cannot be combined with selected_expert LoRA.")
            if ladder_side_mode == "standalone" and bool(getattr(adapter_config, "sparse_expert_export", False)):
                raise ValueError("MAGI-2 standalone Ladder Side-Tuning cannot be combined with sparse_expert_export.")
        preset = str(getattr(adapter_config, "target_preset", "attn_only")).strip()
        if (
            getattr(self, "_expert_pruning_plan_path", "")
            or getattr(self, "_expert_pruning_digest", None) is not None
        ) and preset != "attn_only":
            raise ValueError("MAGI-2 pruning lineage requires adapter.target_preset='attn_only'.")
        if preset not in MAGI2_TARGET_PRESETS:
            raise ValueError(
                f"Unsupported MAGI-2 adapter target preset '{preset}'; expected one of "
                + ", ".join(sorted(MAGI2_TARGET_PRESETS))
            )
        rank = int(getattr(adapter_config, "rank", 0))
        alpha = float(getattr(adapter_config, "alpha", rank))
        if rank <= 0:
            raise ValueError("adapter.rank must be > 0 for MAGI-2.")
        if getattr(getattr(self, "_cpu_roofline_profile", None), "training_lora_rank", rank) != rank:
            raise ValueError("MAGI-2 training profile rank does not match adapter.rank.")
        expert_targets = preset == "attn_router_routed_experts"
        basis = getattr(self, "_expert_lora_basis", "independent")
        basis_mode = getattr(adapter_config, "moe_adapter_basis_mode", "per_expert")
        if expert_targets and basis_mode == "shared_a":
            if basis not in ("independent", "shared"):
                raise ValueError("shared_a requires a trainable expert basis.")
            basis = "shared"
        interval = getattr(self, "_expert_lora_update_interval", 1)
        if (basis != "independent" or interval != 1) and not expert_targets:
            raise ValueError("MAGI-2 expert LoRA basis and update interval require routed expert LoRA.")
        if getattr(self, "_expert_lora_overlap", False) and not expert_targets:
            raise ValueError("MAGI-2 expert_lora_overlap requires routed expert LoRA.")
        if getattr(self, "_expert_lora_group_size", 0) and not expert_targets:
            raise ValueError("MAGI-2 expert_lora_group_size requires routed expert LoRA.")
        if expert_targets and (
            not self._expert_stores or getattr(self, "_expert_consolidation_plan_path", "")
        ):
            raise ValueError("MAGI-2 routed expert LoRA requires fully packed, unconsolidated experts.")
        expert_selection = str(getattr(adapter_config, "expert_selection", "all")).strip().lower()
        if expert_selection not in {"all", "routing_topk", "moe_sieve", "esft_gate", "esft_token"}:
            raise ValueError("MAGI-2 expert_selection must be all, routing_topk, moe_sieve, esft_gate, or esft_token.")
        selected_expert_lora = expert_selection in {"routing_topk", "moe_sieve", "esft_gate", "esft_token"}
        if expert_selection == "moe_sieve":
            self._compact_expert_lora = True
        if selected_expert_lora and not expert_targets:
            raise ValueError("MAGI-2 expert selection requires adapter.target_preset='attn_router_routed_experts'.")
        sparse_export = bool(getattr(adapter_config, "sparse_expert_export", False))
        if self.requires_pre_optimizer_expert_selection() and (
            not expert_targets or not sparse_export or not selected_expert_lora
        ):
            raise ValueError("MAGI-2 expert_compact_lora requires routed expert LoRA, expert selection, and sparse_expert_export.")
        if sparse_export and not expert_targets:
            raise ValueError("MAGI-2 sparse expert export requires routed expert LoRA.")
        for parameter in self.transformer.parameters():
            parameter.requires_grad_(False)
        targets = MAGI2_TARGET_PRESETS[preset]
        matched: list[str] = []
        skip_base_lora = ladder_side_enabled and ladder_side_mode == "standalone"
        if not skip_base_lora:
            for name, module in self.transformer.named_modules():
                for tensor_name, parameter in tuple(module._parameters.items()):
                    if parameter is None:
                        continue
                    full_name = f"{name}.{tensor_name}" if name else tensor_name
                    owner_name = f".{name}" if name else ""
                    if not any(
                        (tensor_name == "weight" and owner_name.endswith(target)) or full_name.endswith(target)
                        for target in targets
                    ):
                        continue
                    if parametrize.is_parametrized(module, tensor_name):
                        continue
                    packed_linear = tensor_name == "weight" and hasattr(module, "_mirai_companion_projections")
                    packed_router = tensor_name == "gate" and hasattr(module, "_mirai_router_weight_int8")
                    if packed_linear:
                        shape = (module.num_experts * module.out_features, module.in_features)
                    elif packed_router:
                        shape = tuple(module._mirai_router_weight_int8.shape)
                    else:
                        shape = tuple(parameter.shape)
                    parameter.requires_grad_(False)
                    parametrize.register_parametrization(
                        module,
                        tensor_name,
                        LowRankWeight(shape, rank=rank, alpha=alpha),
                        unsafe=packed_linear or packed_router,
                    )
                    module.parametrizations[tensor_name].original.requires_grad_(False)
                    from mirai.core.models.magi2_preview.lora_execution import (
                        attach_magi2_lora_executor,
                    )

                    attach_magi2_lora_executor(module, tensor_name)
                    matched.append(full_name)
        if expert_targets and not skip_base_lora:
            from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA

            for name, module in iter_magi2_moe_layers(self.transformer):
                store = self._expert_stores[name]
                adapters = nn.ModuleDict()
                for key, _role in MAGI2_ROUTED_EXPERT_TENSORS:
                    groups, inputs, outputs = store.expert_weight_shape(key)
                    adapters[key] = Magi2ExpertLoRA(
                        adapter_name=f"{name}.{key}", num_experts=groups, in_features=inputs,
                        out_features=outputs, rank=rank, alpha=alpha, basis=basis,
                        moe_adapter_basis_mode=basis_mode,
                    )
                module._mirai_expert_lora = adapters
                matched.append(name)
        if bool(getattr(adapter_config, "perft_e_enabled", False)):
            from mirai.core.moe.adaptation.perft_e import PerftEAdapter

            for name, module in iter_magi2_moe_layers(self.transformer):
                device = torch.device("cpu")
                dtype = torch.float32
                for tensor in (*tuple(module.parameters()), *tuple(module.buffers())):
                    if tensor.device.type != "meta":
                        device = tensor.device
                        dtype = tensor.dtype
                        break
                module._mirai_perft_e = PerftEAdapter(
                    moe_adapter_basis_mode=basis_mode,
                    hidden_size=int(module.num_heads * module.d_head),
                    num_experts=int(adapter_config.perft_e_experts),
                    top_k=int(adapter_config.perft_e_top_k),
                    rank=int(adapter_config.perft_e_rank),
                    alpha=alpha,
                    device=device,
                    dtype=dtype,
                )
                matched.append(f"{name}._mirai_perft_e")
        if ladder_side_enabled:
            from mirai.core.moe.adaptation.ladder_side import (
                LadderSideConfig,
                LadderSideNetwork,
            )

            block = getattr(self.transformer, "block", None)
            if block is None or not hasattr(block, "layers"):
                raise ValueError("MAGI-2 transformer does not expose block.layers for Ladder Side-Tuning.")
            arch = self.runtime_config.arch_config
            raw_hidden = getattr(arch, "hidden_size", None)
            hidden_size = int(
                raw_hidden
                if raw_hidden is not None
                else arch.num_heads * arch.d_head
            )
            side_cfg = LadderSideConfig(
                num_layers=len(block.layers),
                hidden_size=hidden_size,
                side_dim=int(getattr(adapter_config, "ladder_side_dim", 256)),
                stride=int(getattr(adapter_config, "ladder_side_stride", 1)),
                dropout=float(getattr(adapter_config, "ladder_side_dropout", 0.0)),
            )
            side_net = LadderSideNetwork(side_cfg)
            device = torch.device("cpu")
            for tensor in (*tuple(block.parameters()), *tuple(block.buffers())):
                if tensor.device.type != "meta":
                    device = tensor.device
                    break
            side_net.to(device=device, dtype=torch.float32)
            block._mirai_ladder_side = side_net
            block._mirai_ladder_side_mode = ladder_side_mode
            self._ladder_side_mode = ladder_side_mode
            matched.append("block._mirai_ladder_side")
        if not matched:
            raise ValueError(f"MAGI-2 LoRA preset '{preset}' matched no parameters.")
        self._sparse_expert_export = sparse_export
        self._configured_lora_rank = rank
        self._adapter_configured = True

    def set_expert_lora_training_step(self, *, step: int) -> None:
        interval = getattr(self, "_expert_lora_update_interval", 1)
        if interval == 1:
            return
        enabled = step % interval == 0
        for _, module in iter_magi2_moe_layers(self.transformer):
            for adapter in getattr(module, "_mirai_expert_lora", {}).values():
                adapter.update_enabled = enabled

    def expert_selection_layers(self):
        from mirai.core.moe.calibration.selection import ExpertSelectionLayer

        return tuple(
            ExpertSelectionLayer(name, module.local_flatten_num_experts, tuple(adapters.values()))
            for name, module in iter_magi2_moe_layers(self.transformer)
            if (adapters := getattr(module, "_mirai_expert_lora", None)) is not None
        )

    def requires_pre_optimizer_expert_selection(self) -> bool:
        return getattr(self, "_compact_expert_lora", False)

    def prepare_compact_expert_lora(self, state=None) -> None:
        from mirai.core.models.adapters.sparse_expert_export import SPARSE_IDS_SUFFIX

        pending = []
        for name, module in self.transformer.named_modules():
            if "._mirai_expert_lora." not in name or not hasattr(module, "compact_selected_experts"):
                continue
            if state is None:
                ids = module.active_expert_ids()
            else:
                stored = state.get(f"{name}{SPARSE_IDS_SUFFIX}")
                if not isinstance(stored, torch.Tensor) or stored.dtype != torch.long or stored.ndim != 1:
                    raise ValueError(f"MAGI-2 compact resume has no selected expert IDs for '{name}'.")
                ids = stored.tolist()
            pending.append((module, ids))
        if not pending:
            raise ValueError("MAGI-2 compact expert LoRA has no routed expert adapters to bind.")
        for module, ids in pending:
            module.compact_selected_experts(ids)

    def set_selected_expert_plan(
        self,
        plan: Mapping[str, Iterable[int]],
        *,
        compact: bool | None = None,
    ) -> None:
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("MAGI-2 selected expert plan must be a non-empty mapping.")
        layers = {
            name: module
            for name, module in iter_magi2_moe_layers(self.transformer)
            if getattr(module, "_mirai_expert_lora", None) is not None
        }
        if not layers or set(plan) != set(layers):
            missing = sorted(set(layers) - set(plan))
            extra = sorted(set(plan) - set(layers))
            raise ValueError(
                "MAGI-2 selected expert plan must cover every routed expert LoRA layer "
                f"exactly (missing={missing[:4]}, extra={extra[:4]})."
            )
        compact_rows = self.requires_pre_optimizer_expert_selection() if compact is None else bool(compact)
        normalized: dict[str, tuple[int, ...]] = {}
        for name, values in sorted(plan.items()):
            ids = tuple(sorted({int(value) for value in values}))
            num_experts = int(layers[name].local_flatten_num_experts)
            if not ids or ids[0] < 0 or ids[-1] >= num_experts:
                raise ValueError(
                    f"MAGI-2 selected expert plan for {name!r} is empty or outside "
                    f"the [0, {num_experts}) expert axis."
                )
            normalized[name] = ids
        for name, ids in normalized.items():
            for adapter in layers[name]._mirai_expert_lora.values():
                adapter.set_active_experts(ids)
                if compact_rows:
                    adapter.compact_selected_experts(list(ids))
        self._selected_expert_plan = normalized
        for _, module in iter_magi2_moe_layers(self.transformer):
            module.last_top_indices = None
            module.last_top_scores = None

    @contextmanager
    def expert_selection_context(self, accumulator):
        from mirai.core.moe.calibration.selection import add_expert_selection_counts

        previous = []
        try:
            for name, module in iter_magi2_moe_layers(self.transformer):
                if getattr(module, "_mirai_expert_lora", None) is None:
                    continue
                previous.append((module, getattr(module, "_mirai_expert_selection_observer", None)))

                def observe(indices, layer_name=name, layer=module):
                    heads = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
                    flat_ids = indices + heads * layer.num_experts
                    add_expert_selection_counts(accumulator, layer_name, flat_ids, layer.local_flatten_num_experts)

                module._mirai_expert_selection_observer = observe
            yield
        finally:
            for module, observer in previous:
                module._mirai_expert_selection_observer = observer

    def set_adapter_type(self, adapter_type: str) -> None:
        if str(adapter_type).strip().lower() != "lora":
            raise ValueError("MAGI-2 Preview supports only LoRA adapters.")

    def get_adapter_type(self) -> str:
        return "lora"

    def set_adapter_runtime(self, *, rank_dropout: float, lora_parameter_dropout: float) -> None:
        if float(rank_dropout) != 0.0 or float(lora_parameter_dropout) != 0.0:
            raise ValueError("MAGI-2 packed-weight LoRA does not yet support adapter dropout.")

    def set_lora_scale(self, scale: float) -> None:
        value = float(scale)
        self._lora_scale = value
        for module in self.transformer.modules():
            experts = getattr(module, "_mirai_expert_lora", None)
            if experts is not None:
                for adapter in experts.values():
                    adapter.set_lora_scale(value)
            perft_e = getattr(module, "_mirai_perft_e", None)
            if perft_e is not None:
                perft_e.set_lora_scale(value)
            side_net = getattr(module, "_mirai_ladder_side", None)
            if side_net is not None:
                side_net.set_lora_scale(value)
            for parametrizations in module.parametrizations.values() if parametrize.is_parametrized(module) else ():
                for item in parametrizations:
                    if isinstance(item, LowRankWeight):
                        item.runtime_scale = value

    def get_lora_scale(self) -> float:
        return float(self._lora_scale)

    def load_adapter_state(self, state: dict[str, Any]) -> None:
        payload = state.get("adapter_state") if isinstance(state, dict) else None
        if isinstance(payload, dict):
            state = payload
        if not isinstance(state, dict):
            raise TypeError("MAGI-2 adapter state must be a mapping.")
        expected = set(self._full_adapter_state())
        portable_alphas = {
            key for key in state
            if key.endswith(".lora_alpha") and key not in expected
            and key.removesuffix(".lora_alpha") + ".lora_a" in expected
        }
        for key in portable_alphas:
            alpha = state[key]
            adapter = self.transformer.get_submodule(key.removesuffix(".lora_alpha"))
            expected_alpha = torch.tensor(adapter.scale * adapter.rank, dtype=torch.float32)
            if not isinstance(alpha, torch.Tensor) or alpha.numel() != 1 or not torch.isclose(
                alpha.detach().cpu().float().reshape(()), expected_alpha,
            ):
                raise ValueError(f"MAGI-2 adapter alpha does not match the configured scale for {key!r}.")
        if portable_alphas:
            state = {key: value for key, value in state.items() if key not in portable_alphas}
        self.load_state_dict(state, strict=True)

    def validate_adapter_payload(self, payload: dict[str, Any]) -> None:
        state = payload.get("adapter_state", payload)
        supplied = state.get("__mirai_magi2_pruning_digest__")
        expected = getattr(self, "_expert_pruning_digest", None)
        if expected is None and supplied is None:
            return
        if (
            expected is None or not isinstance(supplied, torch.Tensor)
            or supplied.dtype != torch.uint8 or supplied.shape != (len(expected),)
            or bytes(supplied.detach().cpu().tolist()) != expected
        ):
            raise ValueError("MAGI-2 adapter expert pruning topology differs from the configured base.")

    def set_gradient_checkpointing(self, enabled: bool | str) -> None:
        mode = str(enabled).strip().lower()
        if mode in MAGI2_GRADIENT_CHECKPOINTING_OFF or mode == "moe_only":
            active = False
        elif mode in MAGI2_GRADIENT_CHECKPOINTING_ON:
            active = True
        else:
            raise ValueError(
                f"MAGI-2 Preview does not implement gradient_checkpointing='{mode}'. "
                "Use off, standard or moe_only."
            )
        if mode == "moe_only" or getattr(self, "_gradient_checkpointing", None) == "moe_only":
            from mirai.core.training.residency.selective_checkpoint import checkpoint_moe

            for layer in self.transformer.block.layers:
                if hasattr(layer.mlp, "moe_mlp"):
                    layer._checkpoint_moe = checkpoint_moe if mode == "moe_only" else None
        self._gradient_checkpointing = mode
        self.transformer.block.gradient_checkpointing = active

    def supports_router_subset_progress(self) -> bool:
        return self._expert_working_set.fraction < 1

    def set_router_subset_progress(self, *, step: int, seed: int) -> None:
        policy = self._expert_working_set
        if policy.fraction == 1:
            return
        window = (step // policy.hold_steps, seed)
        if self._expert_working_set_window == window:
            return
        for index, layer in self.get_block_swap_units():
            experts = getattr(layer.mlp, "moe_mlp", None)
            if experts is None:
                continue
            heads = experts.router.expert_bias.numel() // experts.num_experts
            candidates = policy.candidates(
                step=step, seed=seed, layer=index, heads=heads,
                experts=experts.num_experts, top_k=experts.topk,
            )
            experts._mirai_router_candidates = (
                candidates.to(experts.router.expert_bias.device) if candidates is not None else None
            )
        self._expert_working_set_window = window

    _inference_stage_profiler: _InferenceStageProfiler | None = None

    def set_inference_stage_profiler(self, enabled: bool) -> None:
        """Enable after placement. Each swap call covers both callbacks for one block."""
        profiler = self._inference_stage_profiler
        if enabled and profiler is None:
            self._inference_stage_profiler = _InferenceStageProfiler(
                self._transformer_device(), self.get_block_swap_units(),
            )
        elif not enabled and profiler is not None:
            profiler.close()
            self._inference_stage_profiler = None

    def reset_inference_stage_profile(self) -> None:
        if self._inference_stage_profiler is not None:
            self._inference_stage_profiler.reset()

    def inference_stage_profile_snapshot(self) -> dict[str, Any]:
        """Return submitted calls and elapsed times for completed intervals only."""
        if self._inference_stage_profiler is not None:
            return self._inference_stage_profiler.snapshot()
        return dict(enabled=False, backend="cpu_perf_counter", layer_count=0,
                    attention_seconds=0.0, moe_seconds=0.0, block_swap_seconds=0.0,
                    attention_calls=0, moe_calls=0, block_swap_calls=0)

    def get_block_swap_units(self) -> list[tuple[int, Any]]:
        return list(enumerate(self.transformer.block.layers))

    def get_compilation_regions(self) -> list[CompilationRegion]:
        # The layer call and its residency hooks stay eager. Packed attention
        # and routed experts own their dispatch and synchronization boundaries.
        return [
            CompilationRegion(
                name=f"transformer.block.layers.{index}.{method}",
                owner=layer,
                attribute=method,
            )
            for index, layer in self.get_block_swap_units()
            for method in (
                "_forward_mhc_pre_attn",
                "_forward_mhc_attn_to_mlp",
                "_forward_mhc_post_mlp",
            )
        ]

    @staticmethod
    def _validate_packed_prefix(count: int, total: int, request: Magi2ResidencyRequest | None) -> None:
        if not (0 < count < total and request and request.enabled):
            return
        if (
            request.block_residency_priority.strip().lower() != "index"
            or request.block_swap_adaptive_budget
            or count > total - request.blocks_to_swap
        ):
            raise ValueError(
                "Hybrid packed VRAM residency requires block_residency_priority='index', "
                "block_swap_adaptive_budget=False and K <= N - blocks_to_swap. "
                "routing_hot, adaptive swapping or excessive swaps could move pinned experts to CPU."
            )

    def set_weight_residency_strategy(
        self,
        *,
        strategy: str,
        blocks_to_swap: int,
        mode: str,
        block_swap_backward: bool = True,
        offload_dir: str | None = None,
        block_residency_planner: str = "uniform",
        block_swap_prefetch_depth: int = 1,
        block_residency_priority: str = "index",
        block_swap_transfer_strategy: str = "per_tensor",
        block_swap_adaptive_budget: bool = False,
        block_swap_adaptive_target_free_gib: float = 0.0,
        residency_exclusive_vram_ram: bool = False,
        execution_mode: WeightResidencyExecutionMode | str = (
            WeightResidencyExecutionMode.TRAINING
        ),
        keep_blocks_resident: bool = False,
    ) -> None:
        phase = WeightResidencyExecutionMode.coerce(execution_mode)
        resolved = str(strategy).strip().lower()
        count = len(self.transformer.block.layers)
        requested_swap_count = int(blocks_to_swap)
        if resolved == "stream_disk" and requested_swap_count <= 0:
            requested_swap_count = 0 if keep_blocks_resident else count
        swap_count = max(0, min(count, requested_swap_count))
        enabled = resolved != "disabled" and swap_count > 0
        resolved_offload_dir = (
            str(offload_dir).strip()
            if resolved == "stream_disk" and offload_dir is not None
            else None
        )
        if resolved == "stream_disk" and (enabled or not keep_blocks_resident) and not resolved_offload_dir:
            raise ValueError("MAGI-2 stream_disk requires a non-empty offload_dir.")
        if enabled and getattr(self, "_packed_graph_cache_size", 0):
            raise ValueError("MAGI-2 packed expert CUDA Graphs require resident layers without block swapping.")
        # The adapter is what keeps the streamed base frozen under a training
        # backward; an inference forward has no backward to protect.
        if (
            enabled
            and phase is WeightResidencyExecutionMode.TRAINING
            and not self._adapter_configured
        ):
            raise ValueError("MAGI-2 block residency requires a configured adapter.")
        request = Magi2ResidencyRequest(
            enabled=enabled,
            blocks_to_swap=swap_count,
            mode=str(mode),
            block_residency_planner=str(block_residency_planner),
            block_swap_prefetch_depth=int(block_swap_prefetch_depth),
            block_residency_priority=str(block_residency_priority),
            block_swap_transfer_strategy=str(block_swap_transfer_strategy),
            offload_dir=resolved_offload_dir,
            block_swap_adaptive_budget=bool(block_swap_adaptive_budget),
            block_swap_adaptive_target_free_gib=float(block_swap_adaptive_target_free_gib),
            residency_exclusive_vram_ram=bool(residency_exclusive_vram_ram),
        )
        self._validate_packed_prefix(
            getattr(self, "_resolved_packed_vram_resident_layers", 0),
            len(getattr(self, "_expert_stores", {})) or count, request,
        )
        manager = BlockSwapManager(
            total_blocks=count,
            blocks_to_swap=swap_count,
            mode=mode,
            block_swap_backward=block_swap_backward,
            block_residency_planner=block_residency_planner,
            block_swap_prefetch_depth=block_swap_prefetch_depth,
            block_residency_priority=block_residency_priority,
            block_swap_transfer_strategy=block_swap_transfer_strategy,
            disk_offload_dir=resolved_offload_dir,
            adaptive_swap=bool(block_swap_adaptive_budget),
            adaptive_target_free_vram_bytes=int(round(float(block_swap_adaptive_target_free_gib) * (1024 ** 3))),
            exclusive_vram_ram=bool(residency_exclusive_vram_ram),
        ) if enabled else None
        self._release_block_swap_binding()
        self._weight_residency_execution_mode = phase
        self._residency_request = request
        self._block_swap_manager = manager
        self._packed_stream_cache_exclusive_vram = bool(residency_exclusive_vram_ram)
        seen_readers: set[int] = set()
        for store in getattr(self, "_expert_stores", {}).values():
            view = getattr(store, "_packed_range_reader", None)
            reader = getattr(view, "reader", view) if view is not None else None
            setter = getattr(reader, "set_exclusive_vram", None)
            if callable(setter) and id(reader) not in seen_readers:
                seen_readers.add(id(reader))
                setter(bool(residency_exclusive_vram_ram))

    def _release_block_swap_binding(self) -> None:
        handles = getattr(self, "_block_hook_handles", None)
        if handles is not None:
            for handle in handles:
                handle.remove()
            handles.clear()
        manager = getattr(self, "_block_swap_manager", None)
        if manager is not None:
            manager.release_device()

    def prepare_inference_paged_experts(self, *, device: Any, arena_bytes: int,
                                        residency_bytes: int, direct_fp4: bool = False) -> None:
        """Validate host-backed expert fields and bind one shared graph arena."""
        from importlib import import_module

        from .packed_mlp_graph import Magi2PackedPageBinding
        from mirai.core.training.residency.device_residency import DeviceResidencyPlanner

        if self._moe_optimization_policy.moe_activation_quant != "none":
            raise ValueError("Paged MAGI graphs require moe_activation_quant='none'.")
        if type(direct_fp4) is not bool:
            raise ValueError("MAGI-2 direct_fp4 must be a boolean.")
        if direct_fp4 and getattr(self, "_sampler_graph_mode", "off") == "required":
            raise ValueError(
                "Direct paged FP4 cannot be combined with required sampler capture, which uses sequential staging."
            )
        target = torch.device(device)
        if target.type != "cuda" or target.index is None:
            raise ValueError("Paged MAGI experts require an explicit CUDA device index.")
        if getattr(self, "_paged_expert_binding", None) is not None:
            if self._paged_expert_binding.device != target:
                raise ValueError("Paged MAGI experts cannot change devices while bound.")
            if self._paged_expert_binding.direct_fp4 != direct_fp4:
                raise ValueError("Paged MAGI direct FP4 mode cannot change while the expert binding is active.")
            return
        if self.transformer.training or getattr(self, "_block_swap_manager", None) is not None:
            raise ValueError("Paged MAGI experts require eval mode and no block swapping.")
        try:
            import_module("mirai.core.models.compressed_weights.quantization.grouped_fp4_triton")
        except ImportError as exc:
            raise ValueError("Paged MAGI experts require the Triton packed projection backend.") from exc
        if (not self._persistent_packed_experts or self._packed_graph_cache_size
                or getattr(self, "_expert_feature_cache", None) is not None):
            raise ValueError("Paged MAGI experts require persistent packed execution without other expert caches.")
        layers = tuple(iter_magi2_moe_layers(self.transformer))
        if not layers or len(layers) != len(self._expert_stores):
            raise ValueError("Paged MAGI experts require one packed store for every routed layer.")
        if direct_fp4 and not self._fused_fp4_experts:
            raise ValueError("Direct paged MAGI FP4 requires fused NVFP4 or MXFP4 expert weights.")
        expected_format = ("nvfp4", "mxfp4") if (direct_fp4 or self._fused_fp4_experts) else (
            MAGI2_FUSED_GGUF_FORMATS if self._fused_gguf_experts else
            (("int4",) if self._fused_int4_experts else ())
        )
        layout = None
        for name, module in layers:
            store = magi2_expert_store(module)
            if store is not self._expert_stores.get(name) or getattr(store, "quant_format", None) not in expected_format:
                raise ValueError("Paged MAGI experts require the selected uniform fused packed format.")
            if (getattr(module, "_mirai_expert_lora", None) is not None
                    or getattr(module, "_mirai_expert_alias_indices", None) is not None
                    or getattr(module, "_mirai_expert_aliases", None) is not None):
                raise ValueError("Paged MAGI experts do not support expert adapters or aliases.")
            current, tensors = Magi2PackedPageBinding._describe(store)
            if direct_fp4 and layout is None:
                Magi2PackedPageBinding._validate_direct_layout(current)
            gate, up, down = current.weight_shapes
            if (gate != up or down != (gate[0], gate[2], gate[1])
                    or any(dtype not in (torch.float16, torch.bfloat16) for dtype in current.weight_dtypes)):
                raise ValueError("Paged MAGI experts require compatible FP16 or BF16 projection shapes and dtypes.")
            if len({(id(tensor), tensor.data_ptr(), tensor._version) for tensor in tensors}) != len(tensors):
                raise ValueError("Paged MAGI expert fields must have distinct tensor identities.")
            if layout is not None and current != layout:
                raise ValueError("Paged MAGI layers must share the captured codec and field layout.")
            layout = current
        page_bytes = 64 * 1024
        spare_pages = getattr(self, "_paged_graph_input_workspace_pages", 0)
        required = Magi2PackedPageBinding.required_arena_bytes(
            layout, page_bytes, spare_pages, direct_fp4=direct_fp4,
        )
        if required > arena_bytes or required > residency_bytes:
            raise MemoryError(f"Paged MAGI arena requires {required} bytes, exceeding its configured budget.")
        binding = Magi2PackedPageBinding(
            planner=DeviceResidencyPlanner(residency_bytes), owner="magi2-paged-experts",
            max_arena_bytes=arena_bytes, page_bytes=page_bytes, device=target,
            spare_pages=spare_pages, pool_graph_inputs=spare_pages > 0,
            activation_backend=str(getattr(self._moe_optimization_policy, "moe_activation_backend", "torch")),
            direct_fp4=direct_fp4,
        )
        self._paged_expert_binding = binding
        try:
            self._attach_moe_execution()
        except BaseException:
            self._paged_expert_binding = None
            binding.close()
            raise

    def release_inference_paged_experts(self) -> None:
        binding = getattr(self, "_paged_expert_binding", None)
        if binding is not None:
            binding.close()
            self._paged_expert_binding = None

    def place_resident_modules(self, *, device: Any) -> None:
        if getattr(self, "_paged_expert_binding", None) is None:
            if torch.device(device).type == "cuda":
                # Replace each store's CPU buffers before moving the enclosing model.
                for store in getattr(self, "_expert_stores", {}).values():
                    if getattr(store, "_packed_range_reader", None) is None:
                        store.to(device=device)
            self.transformer.to(device=device)
            return
        move_tensors_outside_modules(
            self.transformer, excluded_modules=list(self._expert_stores.values()), device=device,
        )

    def validate_device_placement(self, *, device: Any) -> None:
        profile_path = str(
            self._moe_optimization_policy.expert_transfer_profile_path
        ).strip()
        if not profile_path:
            return
        resolved = torch.device(device)
        if resolved.type != "cuda" or not torch.cuda.is_available():
            raise ValueError(
                "memory.expert_transfer_profile_path requires CUDA placement."
            )
        index = resolved.index
        if index is None:
            index = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(index)
        quantization = str(self._frozen_weight_quantization).strip().lower()
        validate_expert_transfer_profile_identity(
            load_expert_transfer_profile(profile_path),
            device=index, volume_path=getattr(self, "_packed_expert_state_path", None),
            gpu_name=torch.cuda.get_device_name(index),
            compute_capability=f"{capability[0]}.{capability[1]}",
            expert_format=(
                "bf16"
                if quantization in {"", "none", "off", "disabled"}
                else quantization
            ),
        )

    def place_offloaded_modules(self, *, device: Any, strategy: str) -> None:
        manager = self._block_swap_manager
        inference_phase = (
            self._weight_residency_execution_mode
            is WeightResidencyExecutionMode.INFERENCE
        )
        if inference_phase and manager is not None and bool(self.transformer.training):
            raise RuntimeError(
                "Inference-mode MAGI-2 block residency requires the denoiser in "
                "eval(); a training-mode forward retains evicted block weights "
                "in the autograd graph."
            )
        if (
            manager is not None
            and not inference_phase
            and manager.block_swap_backward
            and str(self._gradient_checkpointing).strip().lower()
            not in MAGI2_GRADIENT_CHECKPOINTING_ON
        ):
            # A swapped block is released when its forward returns, so backward
            # reaches device weights only where the forward is recomputed.
            raise ValueError(
                "MAGI-2 block residency with training.block_swap_backward=true "
                "requires training.gradient_checkpointing='standard'; without "
                "recompute the backward pass reads host-resident block weights."
            )
        if manager is None:
            self.place_resident_modules(device=device)
            return
        units = self.get_block_swap_units()
        routed = None
        if manager is not None and manager.uses_intra_block_split:
            if torch.device(device).type != "cuda":
                strategy_name = manager.snapshot()["block_swap_transfer_strategy"]
                raise ValueError(f"{strategy_name} block swap requires CUDA.")
            routed = {
                index: RoutedSwapRegion(experts, experts)
                for index, layer in units
                if (experts := getattr(layer.mlp, "moe_mlp", None)) is not None
            }
            manager.estimate_device_residency_reservations(units, routed_units=routed)
        excluded = (
            [region.weights for region in routed.values()]
            if manager is not None and manager.uses_routed_experts and routed is not None
            else [module for _, module in units]
        )
        move_trainable_tensors(self.transformer, device=device)
        move_tensors_outside_modules(self.transformer, excluded_modules=excluded, device=device)
        manager.bind(units, device=device, routed_units=routed)
        for handle in self._block_hook_handles:
            handle.remove()
        self._block_hook_handles.clear()
        active_swaps: list[int] = []
        self._active_block_swap_indices = active_swaps
        for index, layer in units:
            def _swap_pre(_module: Any, _args: Any, idx: int = index) -> None:
                profiler = self._inference_stage_profiler
                if profiler is not None:
                    start = profiler.clock()
                self._block_swap_manager.before_block(idx)
                if profiler is not None:
                    profiler.finish("block_swap", start)
                active_swaps.append(idx)

            def _swap_post(_module: Any, _args: Any, output: Any, idx: int = index) -> Any:
                if active_swaps and active_swaps[-1] == idx:
                    active_swaps.pop()
                profiler = self._inference_stage_profiler
                if profiler is not None:
                    start = profiler.clock()
                self._block_swap_manager.after_block(idx)
                if profiler is not None:
                    profiler.finish("block_swap", start, count=False)
                return output

            self._block_hook_handles.append(layer.register_forward_pre_hook(_swap_pre))
            self._block_hook_handles.append(layer.register_forward_hook(_swap_post))

    def flush_runtime_offloads(self) -> None:
        self._drain_active_overlap_scopes()
        self._drain_active_block_swap_indices()
        if self._block_swap_manager is not None:
            self._block_swap_manager.finish_backward()

    def _stream_cache_churn_rate(self) -> float:
        mapping = getattr(self, "_stream_mapping", None)
        cache = getattr(mapping, "_cache", None) if mapping is not None else None
        if cache is None:
            return 0.0
        hits = int(getattr(cache, "hits", 0))
        misses = int(getattr(cache, "misses", 0))
        evictions = int(getattr(cache, "evictions", 0))
        total = hits + misses
        return float(evictions) / float(total) if total > 0 else 0.0

    def finish_backward_offloads(self) -> None:
        self.flush_runtime_offloads()
        manager = self._block_swap_manager
        if manager is not None and getattr(manager, "adaptive_swap", False):
            manager.maybe_adapt_swap_budget(churn_rate=self._stream_cache_churn_rate())

    def get_block_swap_state(self) -> dict[str, Any]:
        if self._block_swap_manager is None:
            return {"enabled": False}
        offload_dir = (
            self._residency_request.offload_dir
            if self._residency_request is not None
            else None
        )
        strategy = "stream_disk" if offload_dir else "block_swap"
        req = self._residency_request
        return {
            "enabled": True,
            "weight_residency_strategy": strategy,
            "weight_residency_execution_mode": self._weight_residency_execution_mode.value,
            "disk_offload_dir": offload_dir,
            "block_swap_adaptive_budget": bool(req.block_swap_adaptive_budget) if req is not None else False,
            "block_swap_adaptive_target_free_gib": float(req.block_swap_adaptive_target_free_gib) if req is not None else 0.0,
            "residency_exclusive_vram_ram": bool(req.residency_exclusive_vram_ram) if req is not None else False,
            **self._block_swap_manager.snapshot(),
        }

    def apply_noise(self, clean_latents: Any, noise: Any, timesteps: Any) -> Any:
        sigma = torch.as_tensor(timesteps, device=clean_latents.device, dtype=clean_latents.dtype)
        while sigma.ndim < clean_latents.ndim:
            sigma = sigma.unsqueeze(-1)
        return clean_latents * (1.0 - sigma) + noise * sigma

    def compute_target(self, noise: Any, clean_latents: Any, timesteps: Any) -> Any:
        _ = timesteps
        return noise - clean_latents

    def _text_features(self, text_embeds: Any, *, batch: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value = text_embeds
        mask = None
        if isinstance(text_embeds, dict):
            value = text_embeds.get("magi2", text_embeds.get("qwen", text_embeds.get("t5")))
            mask = text_embeds.get("text_mask", text_embeds.get("attention_mask"))
        if value is None:
            raise ValueError(
                "MAGI-2 requires Qwen3.5 text embeddings of width "
                f"{MAGI2_TEXT_EMBED_WIDTH}; the batch carried none under "
                "'magi2', 'qwen', or 't5'. Unconditional conditioning is a "
                "real encode of the empty prompt, not an absent embedding."
            )
        value = torch.as_tensor(value, device=like.device, dtype=torch.float32)
        if value.ndim == 2:
            value = value.unsqueeze(1)
        if value.ndim != 3 or int(value.shape[-1]) != MAGI2_TEXT_EMBED_WIDTH:
            raise ValueError(
                "MAGI-2 text embeddings must be [B, S, "
                f"{MAGI2_TEXT_EMBED_WIDTH}] Qwen3.5 hidden states; got "
                f"{tuple(value.shape)}. A different width means the latent cache "
                "was written by another text encoder, so its lineage does not "
                "match this model."
            )
        if int(value.shape[0]) != batch:
            raise ValueError(
                "MAGI-2 text embeddings must cover the latent batch: got "
                f"{int(value.shape[0])} rows for {batch} latents."
            )
        lengths = (
            torch.as_tensor(mask, device=like.device).long().sum(dim=1)
            if mask is not None
            else torch.full((batch,), value.shape[1], device=like.device, dtype=torch.long)
        )
        return value, lengths

    def observe_routing_profile(self):
        from .routing_profile import observe_magi2_expert_ids

        return observe_magi2_expert_ids(self.transformer)

    def build_sage_alignment_runtime(self, *, config: Any, split_factor: int, epsilon: float):
        from .sage_runtime import Magi2SageRuntime

        return Magi2SageRuntime(self, config=config, split_factor=split_factor, epsilon=epsilon)

    def build_layerwise_microbatch_adapter(self, trainer: Any) -> Any:
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import KvikioGdsReader
        from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter
        from mirai.core.training.objectives.base import TrainingObjective
        from mirai.core.training.training_policy import TrainingPolicy

        if getattr(self, "_paged_expert_binding", None) is not None:
            raise ValueError("Layer-wise MAGI-2 does not support paged expert residency.")
        for store in self._expert_stores.values():
            view = getattr(store, "_packed_range_reader", None)
            reader = getattr(view, "reader", view)
            if (
                isinstance(reader, KvikioGdsReader)
                or getattr(reader, "stream_backend", None) == "gds"
                or getattr(reader, "_gds", None) is not None
            ):
                raise ValueError("Layer-wise MAGI-2 does not support GDS expert streaming.")
        if getattr(self, "_sampler_graph_mode", "off") != "off":
            raise ValueError("Layer-wise MAGI-2 does not support sampler graph mode.")
        objective = getattr(trainer, "objective", None)
        if isinstance(objective, TrainingObjective) and type(objective).predict is not TrainingObjective.predict:
            raise ValueError("Layer-wise MAGI-2 requires a single prediction from the prepared microbatch.")
        policies = getattr(getattr(trainer, "training_policies", None), "_policies", ())
        for policy in policies:
            if (
                policy.claims_prediction()
                or type(policy).before_forward is not TrainingPolicy.before_forward
                or type(policy).prepared_loss is not TrainingPolicy.prepared_loss
            ):
                raise ValueError(f"Layer-wise MAGI-2 does not support training policy {policy.name!r}.")
        return Magi2LayerwiseAdapter(self, trainer)

    def configure_maskdit(
        self,
        *,
        mask_ratio: float,
        unmasked_tail_fraction: float = 0.15,
        seed: int | None = None,
    ) -> None:
        from mirai.core.training.masking import validate_maskdit_params

        ratio, tail = validate_maskdit_params(
            mask_ratio=mask_ratio,
            unmasked_tail_fraction=unmasked_tail_fraction,
        )
        self._maskdit_mask_ratio = ratio
        self._maskdit_unmasked_tail_fraction = tail
        if seed is not None:
            self._maskdit_generator = torch.Generator()
            self._maskdit_generator.manual_seed(int(seed) + 7919)

    def set_maskdit_progress(self, progress: float | None) -> None:
        self._maskdit_progress = None if progress is None else max(0.0, min(1.0, float(progress)))

    def get_maskdit_rng_state(self) -> torch.Tensor | None:
        gen = getattr(self, "_maskdit_generator", None)
        return gen.get_state() if gen is not None else None

    def set_maskdit_rng_state(self, state: torch.Tensor | None) -> None:
        gen = getattr(self, "_maskdit_generator", None)
        if gen is not None and state is not None:
            gen.set_state(state)

    def compute_token_masked_per_sample_loss(
        self,
        *,
        prediction: torch.Tensor,
        target: torch.Tensor,
        inputs: Any,
        loss_fn: Any,
    ) -> torch.Tensor | None:
        plan = getattr(self, "_last_token_mask_plan", None)
        if plan is None or not plan.active:
            return None
        return plan.compute_masked_per_sample_loss(
            prediction=prediction,
            target=target,
            loss_fn=loss_fn,
            base_loss_mask=getattr(inputs, "loss_mask", None),
        )

    @staticmethod
    def _apply_token_masking_to_packed(
        *,
        packed: tuple[Any, ...],
        simple_packed: Any,
        pad_size: int,
        plan: Any,
        data_proxy: Any,
    ) -> tuple[tuple[Any, ...], list[int], int]:
        token_sequence, coords_mapping, modality_mapping, varlen_handler, time_token_sequence = packed
        if pad_size > 0:
            token_sequence = token_sequence[:-pad_size]
            coords_mapping = coords_mapping[:-pad_size]
            modality_mapping = modality_mapping[:-pad_size]
            time_token_sequence = time_token_sequence[:-pad_size]

        device = token_sequence.device
        keep_parts: list[torch.Tensor] = []
        new_lens: list[int] = []
        offset = 0
        for idx, item in enumerate(simple_packed.items):
            n_video = int(item.video_token_num)
            total_len = int(item.total_token_num)
            keep_video = plan.keep_indices[idx].to(device=device, dtype=torch.long) + offset
            cond_start = offset + n_video
            cond_end = offset + total_len
            if cond_end > cond_start:
                cond_idx = torch.arange(cond_start, cond_end, device=device, dtype=torch.long)
                item_keep = torch.cat((keep_video, cond_idx), dim=0)
            else:
                item_keep = keep_video
            keep_parts.append(item_keep)
            new_lens.append(int(item_keep.numel()))
            offset = cond_end

        all_keep = torch.cat(keep_parts, dim=0)
        masked_tokens = token_sequence.index_select(0, all_keep)
        masked_coords = coords_mapping.index_select(0, all_keep)
        masked_modality = modality_mapping.index_select(0, all_keep)
        masked_time = time_token_sequence.index_select(0, all_keep)

        offsets = tuple(accumulate(new_lens, initial=0))
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
        max_seqlen = max(new_lens)
        varlen_cls = type(varlen_handler)
        masked_varlen = varlen_cls(
            **({"host_offsets": offsets} if hasattr(varlen_handler, "host_offsets") else {}),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
        )
        pad_helper = getattr(data_proxy, "_pad_for_ep_cp", None)
        if callable(pad_helper):
            (
                masked_tokens,
                masked_coords,
                masked_modality,
                masked_time,
                masked_varlen,
                new_pad_size,
            ) = pad_helper(
                masked_tokens,
                masked_coords,
                masked_modality,
                masked_time,
                masked_varlen,
            )
        else:
            new_pad_size = 0
        return (
            (masked_tokens, masked_coords, masked_modality, masked_varlen, masked_time),
            new_lens,
            int(new_pad_size),
        )

    @staticmethod
    def _depack_masked_output(
        *,
        prediction: torch.Tensor,
        simple_packed: Any,
        new_lens: list[int],
        pad_size: int,
        plan: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pad_size > 0:
            prediction = prediction[:-pad_size]
        kept_videos: list[torch.Tensor] = []
        audios: list[torch.Tensor] = []
        kept_count = int(plan.num_kept_tokens)
        for item, token_slice in zip(simple_packed.items, torch.split(prediction, new_lens, dim=0)):
            kept_videos.append(token_slice[:kept_count, : int(item.video_channel)])
            audio = torch.zeros(
                int(item.origin_audio_feat_len),
                int(item.audio_channel),
                device=prediction.device,
                dtype=prediction.dtype,
            )
            audio_len = int(item.audio_feat_len)
            if audio_len > 0:
                audio[:audio_len] = token_slice[
                    kept_count : kept_count + audio_len,
                    : int(item.audio_channel),
                ]
            audios.append(audio)
        scattered = plan.scatter_tokens(torch.stack(kept_videos, dim=0), fill_value=0.0)
        videos: list[torch.Tensor] = []
        for idx, item in enumerate(simple_packed.items):
            pt = int(item.t_patch_size)
            ph = int(item.patch_size)
            pw = int(item.patch_size)
            gt = int(item.t) // pt
            gh = int(item.h) // ph
            gw = int(item.w) // pw
            c_out = int(item.video_channel) // (pt * ph * pw)
            video = (
                scattered[idx]
                .reshape(gt, gh, gw, pt, ph, pw, c_out)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(c_out, gt * pt, gh * ph, gw * pw)
                .contiguous()
            )
            videos.append(video)
        return torch.stack(videos, dim=0), torch.stack(audios, dim=0)

    def forward(self, noisy_latents: Any, timesteps: Any, text_embeds: Any, **kwargs: Any) -> Any:
        if getattr(self, "_sampler_graph_mode", "off") != "off":
            raise ValueError("MAGI sampler graph requires the native batched preview sampler.")
        loss_mask_input = kwargs.pop("loss_mask", None)
        _ = kwargs
        self._last_token_mask_plan = None
        from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import ModelInput
        latents = torch.as_tensor(noisy_latents).float()
        if latents.ndim != 5 or latents.shape[1] != 48:
            raise ValueError("MAGI-2 noisy_latents must have shape [B, 48, T, H, W].")
        batch = int(latents.shape[0])
        text, text_lengths = self._text_features(text_embeds, batch=batch, like=latents)
        audio_tokens = resolve_magi2_audio_tokens(self.options.audio_tokens, int(latents.shape[2]))
        # MAGI-2 ships without an audio encoder, so the audio track carries no
        # user signal; the reference engine feeds it Gaussian noise
        # (`pipeline/inference_engine.py`), once per generation. Those tokens
        # take part in attention and MoE routing, so this training forward draws
        # them fresh on every call rather than freezing one hidden sample - the
        # deliberate difference from the per-generation inference draw in
        # ``sample_native_preview``. The draw comes from the run-seeded family
        # generator, so a training step is reproducible under its seed and the
        # audio track length never perturbs the process RNG stream.
        audio = torch.randn(
            batch,
            audio_tokens,
            64,
            generator=self._audio_noise_generator,
            dtype=latents.dtype,
        ).to(device=latents.device)
        timestep = torch.as_tensor(timesteps, device=latents.device).reshape(batch)
        model_input = ModelInput(
            x_t=latents,
            audio_x_t=audio,
            audio_feat_len=torch.full((batch,), audio_tokens, device=latents.device, dtype=torch.long),
            txt_feat=text,
            txt_feat_len=text_lengths,
            t=timestep,
            per_token_video_t=timestep.to(latents.dtype).view(batch, 1, 1, 1, 1).expand(
                batch, 1, *latents.shape[2:]
            ),
            per_token_audio_t=timestep.to(latents.dtype).view(batch, 1, 1).expand(
                batch, audio_tokens, 1
            ),
        )
        packed = self.data_proxy.process_input(model_input)
        active_mask_plan = None
        masked_new_lens: list[int] | None = None
        masked_pad_size = 0
        mask_ratio_cfg = float(getattr(self, "_maskdit_mask_ratio", 0.0))
        if mask_ratio_cfg > 0.0 and bool(self.transformer.training):
            from mirai.core.training.masking import (
                build_token_mask_plan,
                derive_patch_masks_from_latent_loss_mask,
                effective_maskdit_mask_ratio,
            )

            eff_ratio = effective_maskdit_mask_ratio(
                mask_ratio_cfg,
                progress=getattr(self, "_maskdit_progress", None),
                unmasked_tail_fraction=float(getattr(self, "_maskdit_unmasked_tail_fraction", 0.15)),
            )
            if eff_ratio > 0.0:
                simple_packed = self.data_proxy.get_saved_data("simple_packed_data")
                orig_pad_size = int(self.data_proxy.get_saved_data("pad_size"))
                first_item = simple_packed.items[0]
                pt = int(first_item.t_patch_size)
                ph = int(first_item.patch_size)
                pw = int(first_item.patch_size)
                grid_shape = (
                    int(first_item.t) // pt,
                    int(first_item.h) // ph,
                    int(first_item.w) // pw,
                )
                protected_mask = None
                supervised_mask = None
                if isinstance(loss_mask_input, torch.Tensor) and loss_mask_input.ndim == 5:
                    protected_mask, supervised_mask = derive_patch_masks_from_latent_loss_mask(
                        loss_mask_input,
                        grid_shape=grid_shape,
                        patch_size=(pt, ph, pw),
                    )
                cond_counts = {
                    "audio": sum(int(it.audio_feat_len) for it in simple_packed.items),
                    "text": sum(int(it.txt_feat_len) for it in simple_packed.items),
                }
                gen = getattr(self, "_maskdit_generator", None)
                active_mask_plan = build_token_mask_plan(
                    batch_size=batch,
                    grid_shape=grid_shape,
                    patch_size=(pt, ph, pw),
                    mask_ratio=eff_ratio,
                    protected_token_mask=protected_mask,
                    supervised_token_mask=supervised_mask,
                    conditioning_token_counts=cond_counts,
                    generator=gen,
                    device=latents.device,
                )
                if active_mask_plan.active:
                    packed, masked_new_lens, masked_pad_size = self._apply_token_masking_to_packed(
                        packed=packed,
                        simple_packed=simple_packed,
                        pad_size=orig_pad_size,
                        plan=active_mask_plan,
                        data_proxy=self.data_proxy,
                    )
                    self._last_token_mask_plan = active_mask_plan
                else:
                    active_mask_plan = None
        runtime = getattr(self, "_training_prefetch_runtime", None)
        timestep_bin = None
        prefetch_active = (
            runtime is not None and bool(self.transformer.training) and torch.is_grad_enabled()
        )
        if prefetch_active and runtime.planner is not None:
            timestep_bin = runtime.planner.bin_for_timestep(float(timestep.detach().float().mean().cpu()), 1.0)
        step_started = False
        try:
            if prefetch_active:
                if getattr(self, "_expert_contextual_lookahead", False):
                    runtime.begin_step(timestep_bin, metadata=(packed[1], packed[2], timestep, packed[3].cu_seqlens_q))
                else:
                    runtime.begin_step(timestep_bin)
                step_started = True
            with self._runtime_forward_scope(), self._inference_decoupled_topk_timestep(timestep):
                prediction = self.transformer(*packed)
        finally:
            if step_started:
                runtime.finish_step(timestep_bin)
        if active_mask_plan is not None and masked_new_lens is not None:
            simple_packed = self.data_proxy.get_saved_data("simple_packed_data")
            video, audio_prediction = self._depack_masked_output(
                prediction=prediction,
                simple_packed=simple_packed,
                new_lens=masked_new_lens,
                pad_size=masked_pad_size,
                plan=active_mask_plan,
            )
        else:
            video, audio_prediction = self.data_proxy.process_output(prediction)
        self._last_audio_prediction = audio_prediction
        self._collect_routing_diagnostics()
        return video

    def _collect_routing_diagnostics(self) -> None:
        """Fold this forward's routing observations into the step diagnostics.

        Cross-step collapse state advances on training forwards only, so an
        inference denoise loop neither pays for the reduction nor perturbs the
        streak counters.
        """
        state = getattr(self, "_routing_collapse", None)
        if state is None:
            return
        if not bool(self.transformer.training):
            state.observer.clear()
            self._last_diagnostics = {}
            return
        self._last_diagnostics = state.collect()

    @torch.inference_mode()
    def sample_native_conditioned_media(
        self, *, request: InferenceConditioningRequest, prepared: PreparedInferenceConditioning,
        **sampling: Any,
    ) -> torch.Tensor | None:
        if request.task == TEXT_TO_VIDEO:
            return None
        references = prepared.prompt_media
        if not isinstance(references, Magi2ImageReferences) or references.figure_embeddings is None:
            raise ValueError("MAGI-2 image conditioning requires encoded images and figure embeddings.")
        return self.sample_native_preview(image_references=references, **sampling)

    @torch.inference_mode()
    def sample_native_preview(
        self,
        *,
        noise: torch.Tensor,
        context: torch.Tensor,
        context_null: torch.Tensor,
        denoise_steps: int,
        guidance_scale: float,
        generator: torch.Generator,
        solver_name: str = MAGI2_NATIVE_SOLVER,
        cfg_mode: str = MAGI2_NATIVE_CFG_MODE,
        cfg_schedule: CfgSchedule | None = None,
        diffusion_cache: DiffusionPredictionCache | None = None,
        block_sparse_run: Any = None,
        sampling_geometry: tuple[int, int, int] | None = None,
        image_references: Magi2ImageReferences | None = None,
    ) -> torch.Tensor | JointMediaLatents:
        """Run the shipping joint video/audio Flow-UniPC sampler.

        Both CFG layouts use the same Flow-UniPC schedule and guidance blend.
        """
        requested_solver = str(solver_name).strip().lower()
        if requested_solver != MAGI2_NATIVE_SOLVER:
            raise ValueError(
                f"MAGI-2 Preview implements the '{MAGI2_NATIVE_SOLVER}' solver only; "
                f"got '{requested_solver}'. The native sampler is the vendored "
                "Flow-UniPC multistep scheduler and has no other schedule."
            )
        requested_cfg_mode = str(cfg_mode).strip().lower()
        if getattr(self, "_layer_pingpong", False) and (
            requested_cfg_mode == "paired" or getattr(self, "_sampler_graph_mode", "off") != "off"
        ):
            raise ValueError("layer_pingpong requires batched CFG without CUDA graph capture")
        if requested_cfg_mode not in {MAGI2_NATIVE_CFG_MODE, "paired"}:
            raise ValueError(
                f"MAGI-2 Preview requires batched or paired CFG; got '{requested_cfg_mode}'."
            )
        graph_required = getattr(self, "_sampler_graph_mode", "off") == "required"
        transformer = getattr(self, "transformer", None)
        configured_sparse = getattr(transformer, "_mirai_block_sparse_policy", None) is not None
        active_sparse = getattr(transformer, "_mirai_block_sparse_run", None)
        if configured_sparse or block_sparse_run is not None:
            if (not configured_sparse or block_sparse_run is None or active_sparse is not block_sparse_run
                    or requested_cfg_mode != "batched" or graph_required
                    or (cfg_schedule is not None and cfg_schedule.enabled) or diffusion_cache is not None
                    or getattr(self, "_expert_feature_cache", None) is not None
                    or getattr(self, "_refine_settings", None) is not None):
                raise ValueError("MAGI-2 block-sparse preview requires its clip-scoped run, batched CFG, and caches, graph and refiner off.")
        if graph_required and getattr(self, "_inference_decoupled_topk_schedule", None) is not None:
            raise ValueError("MAGI-2 inference decoupled top-k is incompatible with Magi2PreparedTransformerGraph.")
        if graph_required and (
            requested_cfg_mode != MAGI2_NATIVE_CFG_MODE
            or int(denoise_steps) < 1
            or diffusion_cache is not None
            or getattr(self, "_expert_feature_cache", None) is not None
        ):
            raise ValueError("MAGI sampler graph requires batched CFG without caches.")
        if requested_cfg_mode == "paired" and getattr(self, "_expert_feature_cache", None) is not None:
            raise ValueError("Paired MAGI-2 CFG requires inference.expert_feature_cache='off'.")
        if diffusion_cache is not None and (
            (cfg_schedule is not None and cfg_schedule.enabled)
            or getattr(self, "_expert_feature_cache", None) is not None
        ):
            raise ValueError("Diffusion caching requires default CFG scheduling and expert-feature caching off.")
        replay_range = getattr(self, "_block_residual_cache", None)
        surrogate = getattr(self, "_ready_surrogate", None)
        surrogate_scope = nullcontext()
        if surrogate is not None:
            from .grouped_moe import ready_surrogate_scope

            if (graph_required or diffusion_cache is not None or requested_cfg_mode != "batched"
                    or getattr(self, "_expert_feature_cache", None) is not None
                    or getattr(self, "_paged_expert_binding", None) is not None):
                raise ValueError("Ready surrogates require batched CFG without prediction caches or graphs.")
            self._ready_surrogate_report = {}
            surrogate_scope = ready_surrogate_scope(transformer, surrogate, self._ready_surrogate_report)
        replay = None
        if replay_range is not None:
            if (requested_cfg_mode != "batched" or type(diffusion_cache) is not DiffusionPredictionCache
                    or getattr(self, "_inference_decoupled_topk_schedule", None) is not None):
                raise ValueError("MAGI-2 block residual cache requires batched CFG, fixed diffusion cache and fixed top-k.")
            replay = BlockResidualReplay(diffusion_cache, replay_range, layers=len(transformer.block.layers),
                                         steps=int(denoise_steps))
        from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import (
            CFGConfig,
            SamplerInput,
        )
        from mirai.vendors.magi2_preview.pipeline.sampler import (
            FlowUniPCMultistepScheduler,
            Magi2PreviewSampler,
        )

        device = noise.device
        latent = noise.unsqueeze(0)
        audio_tokens = resolve_magi2_audio_tokens(self.options.audio_tokens, int(noise.shape[1]))
        audio_latent = torch.randn(
            1,
            audio_tokens,
            64,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        self._refiner_generator_state = generator.get_state().detach().cpu().clone()
        video_scheduler = FlowUniPCMultistepScheduler()
        audio_scheduler = FlowUniPCMultistepScheduler()
        shift = float(self.runtime_config.evaluation_config.shift)
        video_scheduler.set_timesteps(int(denoise_steps), device=device, shift=shift)
        audio_scheduler.set_timesteps(int(denoise_steps), device=device, shift=shift)
        if block_sparse_run is not None and getattr(block_sparse_run, "requires_sampling_lineage", False):
            if sampling_geometry is None:
                raise ValueError("WEST MAGI-2 inference requires an explicit text-to-video geometry.")
            block_sparse_run.configure_sampling(sampler=requested_solver, geometry=sampling_geometry,
                                                cfg_scale=float(guidance_scale), solver=video_scheduler)
        if block_sparse_run is not None and block_sparse_run.selector is not None:
            from mirai.core.models.magi2_preview.basa import configure_magi2_selector_schedule

            configure_magi2_selector_schedule(block_sparse_run, video_scheduler, audio_scheduler, int(denoise_steps))
        evaluation = self.runtime_config.evaluation_config
        cfg = CFGConfig(
            use_cfg_trick=bool(evaluation.use_cfg_trick),
            cfg_trick_start_frame=int(evaluation.cfg_trick_start_frame),
            cfg_trick_value=float(evaluation.cfg_trick_value),
            use_dynamic_cfg=bool(evaluation.use_dynamic_cfg),
            dynamic_cfg_start_t=int(evaluation.dynamic_cfg_start_t),
            dynamic_cfg_cutoff_value=float(evaluation.dynamic_cfg_cutoff_value),
            video_txt_guidance_scale=float(guidance_scale),
            audio_txt_guidance_scale=float(evaluation.audio_txt_guidance_scale),
            use_ref_for_uncond=bool(evaluation.use_ref_for_uncond),
            use_skimmed_cfg_linear=bool(evaluation.use_skimmed_cfg_linear),
            skimmed_cfg_scale=float(evaluation.skimmed_cfg_scale),
            cfg_rescale=float(evaluation.cfg_rescale),
        )
        sampler = Magi2PreviewSampler(
            model=self.transformer,
            data_proxy=self.data_proxy,
            device=str(device),
            dtype=torch.bfloat16,
        )

        def resident_forward(model_input):
            packed = self.data_proxy.process_input(model_input)
            with self._runtime_forward_scope(), self._inference_decoupled_topk_timestep(model_input.t):
                if replay is not None:
                    replay.begin_step(model_input.t)
                    output = self.transformer(*packed, residual_replay=replay)
                else:
                    output = self.transformer(*packed)
            return self.data_proxy.process_output(output)

        if requested_cfg_mode == "paired":
            first_proxy = type(self.data_proxy)(self.data_proxy.config)
            second_proxy = type(self.data_proxy)(self.data_proxy.config)
            sampler.forward = lambda model_input: self._paired_preview_forward(
                model_input, first_proxy, second_proxy
            )
        else:
            sampler.forward = resident_forward
        if block_sparse_run is not None:
            first_proxy = type(self.data_proxy)(self.data_proxy.config)
            second_proxy = type(self.data_proxy)(self.data_proxy.config)
            sampler.prediction_step = self._block_sparse_preview_prediction(
                block_sparse_run, first_proxy, second_proxy
            )
        if diffusion_cache is not None and replay is None:
            diffusion_cache.set_schedule(int(denoise_steps))
            sampler.forward = self._cached_preview_prediction(diffusion_cache, sampler.forward)
        schedule_enabled = cfg_schedule is not None and cfg_schedule.enabled
        if schedule_enabled and getattr(self, "_expert_feature_cache", None) is not None:
            raise ValueError("Scheduled MAGI-2 CFG requires inference.expert_feature_cache='off'.")
        sampler.step_callback = self.flush_runtime_offloads
        graph_scope = nullcontext(None)
        if graph_required:
            from .sampler_graph import Magi2SamplerGraph

            graph_scope = Magi2SamplerGraph(
                self, max_pinned_bytes=self._sampler_graph_pinned_bytes,
                allow_conditional=schedule_enabled,
            )
        with graph_scope as graph_forward, (replay if replay is not None else nullcontext()), surrogate_scope:
            if graph_forward is not None:
                sampler.forward = graph_forward.pair_forward
                pair_forward = graph_forward.pair_forward
                single_forward = graph_forward.conditional_forward
            else:
                pair_forward = sampler.forward
                single_forward = resident_forward
            if schedule_enabled:
                sampler.prediction_step = self._scheduled_preview_prediction(
                    cfg_schedule, len(video_scheduler.timesteps), pair_forward, single_forward
                )
            sampled_video, _sampled_audio = sampler.sample(SamplerInput(
                video_t_list=video_scheduler.timesteps,
                audio_t_list=audio_scheduler.timesteps,
                latent=latent,
                audio_latent=audio_latent,
                txt_feat=context,
                null_txt_feat=context_null,
                ref_audio_feat=torch.zeros(1, 0, 64, device=device),
                ref_video_feat=None,
                video_scheduler=video_scheduler,
                audio_scheduler=audio_scheduler,
                cfg_config=cfg,
                ref_image_feat=image_references.features if image_references else None,
                ref_image_feat_len=image_references.sizes if image_references else None,
                ref_image_special_token_embedding=(
                    image_references.figure_embeddings if image_references else None
                ),
            ))
            if graph_forward is not None and not graph_forward.has_capture:
                raise RuntimeError("MAGI sampler graph did not capture a transformer forward.")
        self._refiner_context_pair = (
            context.detach().to(device="cpu"),
            context_null.detach().to(device="cpu"),
        )
        if self._audio_enabled() and _sampled_audio is not None and _sampled_audio.numel():
            return JointMediaLatents(video=sampled_video[0], audio=_sampled_audio[0])
        return sampled_video[0]

    @staticmethod
    def _cached_preview_prediction(cache, forward):
        def predict(model_input):
            inputs = (model_input.x_t[:1], model_input.audio_x_t[:1], model_input.t[:1])
            reused = cache.lookup(inputs)
            if reused is not None:
                return reused
            prediction = forward(model_input)
            cache.store(inputs, prediction)
            return prediction

        return predict

    @staticmethod
    def _preview_branch_input(model_input, index):
        return replace(model_input, **{
            field.name: value[index : index + 1]
            for field in fields(model_input)
            if (value := getattr(model_input, field.name)) is not None
        })

    def _scheduled_preview_prediction(self, policy, steps, pair_forward, single_forward):
        cached = None
        last_step = -1

        def predict(index, model_input):
            nonlocal cached, last_step
            if not policy.applies(index, steps):
                cached = None
                return single_forward(self._preview_branch_input(model_input, 0)), True
            if cached is None or index - last_step >= policy.uncond_reuse_stride:
                predictions = pair_forward(model_input)
                if policy.uncond_reuse_stride > 1:
                    cached = tuple(value[1:2].clone() for value in predictions)
                    last_step = index
                return predictions, False
            conditional = single_forward(self._preview_branch_input(model_input, 0))
            return tuple(
                torch.cat((cond, uncond)) for cond, uncond in zip(conditional, cached, strict=True)
            ), False

        return predict

    def _block_sparse_preview_prediction(self, run, first_proxy, second_proxy):
        def predict(index, model_input):
            values = [getattr(model_input, field.name) for field in fields(model_input)]
            if (any(value is not None and (not isinstance(value, torch.Tensor)
                                           or value.ndim == 0 or value.shape[0] != 2)
                    for value in values)
                    or any(getattr(model_input, name) is not None for name in (
                        "ref_image_feat", "ref_image_feat_len", "ref_image_special_token_embedding"))
                    or any(value is not None and bool((value != 0).any()) for value in (
                        model_input.ref_audio_feat_len, model_input.ref_video_feat_len))):
                raise ValueError("MAGI-2 block-sparse preview requires two text-only CFG samples without reference media.")
            outputs = []
            with self._inference_decoupled_topk_timestep(model_input.t):
                for sample, branch, proxy in ((0, "cond", first_proxy), (1, "uncond", second_proxy)):
                    run.begin_branch(index, branch)
                    try:
                        packed = proxy.process_input(self._preview_branch_input(model_input, sample))
                        with self._runtime_forward_scope():
                            output = proxy.process_output(self.transformer(*packed))
                    finally:
                        run.end_branch()
                    if len(output) != 2 or any(value.ndim < 1 or value.shape[0] != 1 for value in output):
                        raise ValueError("MAGI-2 block-sparse preview requires one video and audio output per CFG branch.")
                    outputs.append(output)
            return tuple(torch.cat((outputs[0][i], outputs[1][i]), dim=0) for i in range(2)), False

        return predict

    def _paired_preview_forward(self, model_input, first_proxy, second_proxy):
        scope_ctx_fn = getattr(self, "_runtime_forward_scope", None)
        scope_ctx = scope_ctx_fn() if callable(scope_ctx_fn) else nullcontext()
        timestep_ctx_fn = getattr(self, "_inference_decoupled_topk_timestep", None)
        timestep_ctx = timestep_ctx_fn(model_input.t) if callable(timestep_ctx_fn) else nullcontext()
        with scope_ctx, timestep_ctx:
            first, second = self.transformer.forward_pair(
                first_proxy.process_input(Magi2PreviewPipeline._preview_branch_input(model_input, 0)),
                second_proxy.process_input(Magi2PreviewPipeline._preview_branch_input(model_input, 1)),
            )
        first_video, first_audio = first_proxy.process_output(first)
        second_video, second_audio = second_proxy.process_output(second)
        return torch.cat((first_video, second_video)), torch.cat((first_audio, second_audio))

    # -- refiner stage -----------------------------------------------------
    def _refiner_assets(self) -> Any:
        if self._refiner is None:
            from mirai.core.models.magi2_preview.refiner import Magi2Refiner

            self._refiner = Magi2Refiner(
                self.model_config,
                config_path=self.options.refiner_config_path,
                subfolder=self.options.refiner_subfolder,
                attention_backend=self.options.refiner_attention_backend,
                query_chunk_size=self.options.refiner_query_chunk_size,
                head_chunk_size=self.options.refiner_head_chunk_size,
                cpu_activations=self.options.refiner_cpu_activations,
                weight_quantization=self.options.refiner_weight_quantization,
                cuda_graph=self.options.refiner_cuda_graph,
                graph_host_limits=getattr(self, "_refiner_graph_host_limits", (12.0, 0.0)),
            )
        return self._refiner

    def supports_refiner(self) -> bool:
        """MAGI-2 implements the refiner stage; assets are checked separately."""
        return True

    def has_refiner_weights(self) -> bool:
        return bool(self._refiner_assets().has_weights())

    def refiner_residency_request(self) -> Any:
        """Resolve the refiner's stage-specific block-transfer schedule."""

        request = self._refiner_residency_request
        if request is None:
            request = self._residency_request
        if request is None:
            return None
        mode = str(getattr(self.options, "refiner_block_swap_mode", "sync"))
        transfer = request.block_swap_transfer_strategy
        if transfer.strip().lower() in {"routed_experts", "split_block"}:
            transfer = "per_tensor"
        return replace(request, mode=mode, block_swap_transfer_strategy=transfer)

    def set_refiner_weight_residency_strategy(
        self,
        *,
        strategy: str,
        blocks_to_swap: int,
        mode: str,
        offload_dir: str | None,
        block_swap_prefetch_depth: int,
        block_residency_priority: str,
        block_swap_transfer_strategy: str,
    ) -> None:
        """Configure the separately loaded refiner without arming base swapping."""

        resolved = str(strategy).strip().lower()
        enabled = resolved not in {"", "disabled", "none", "off"} and int(blocks_to_swap) > 0
        self._refiner_residency_request = Magi2ResidencyRequest(
            enabled=enabled,
            blocks_to_swap=max(0, int(blocks_to_swap)),
            mode=str(mode),
            block_residency_planner="uniform",
            block_swap_prefetch_depth=int(block_swap_prefetch_depth),
            block_residency_priority=str(block_residency_priority),
            block_swap_transfer_strategy=str(block_swap_transfer_strategy),
            offload_dir=str(offload_dir) if resolved == "stream_disk" and offload_dir else None,
        )

    def discard_refiner_context(self) -> None:
        """Drop prompt embeddings retained only for the adjacent refiner stage."""

        self._refiner_context_pair = None
        self._refine_settings = None
        self._refiner_generator_state = None

    def take_refiner_context(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Consume preview prompt embeddings so refinement need not re-encode."""

        pair = self._refiner_context_pair
        self._refiner_context_pair = None
        return pair

    def load_refiner(self, *, device: str) -> None:
        if getattr(self.transformer, "_mirai_basa_layout_factory", None) is not None:
            raise ValueError("BASA sparse attention does not support the MAGI-2 refiner.")
        self._refiner_assets().load(
            device=device, residency=self.refiner_residency_request()
        )

    def release_refiner(self) -> None:
        if self._refiner is not None:
            self._refiner.release()

    def refiner_cuda_graph_memory_report(self) -> dict[str, int | None]:
        """Exact/measured memory terms for the current or most recent graph owner."""
        if self._refiner is None:
            return {}
        return self._refiner.cuda_graph_memory_report()

    def packed_stream_telemetry(self):
        controller = getattr(self, "_mirai_layer_residency", None)
        return controller.snapshot() if controller is not None else {}

    def reset_packed_stream_telemetry(self):
        controller = getattr(self, "_mirai_layer_residency", None)
        if controller is not None:
            controller.reset_telemetry()

    def close_packed_streams(self) -> None:
        """Release shared readers once, including their host caches and workers."""
        from .quantized_experts import PackedExpertRangeView

        controller = getattr(self, "_mirai_layer_residency", None)
        if controller is not None:
            controller.close()
        readers = {}
        for root in getattr(self, "_expert_stores", {}).values():
            for store in root.modules() if isinstance(root, nn.Module) else (root,):
                view = getattr(store, "_packed_range_reader", None)
                if view is None:
                    continue
                reader = getattr(view, "reader", view)
                while isinstance(reader, PackedExpertRangeView):
                    reader = reader.reader
                readers[id(reader)] = reader
                store._packed_range_reader = None
        mapping = getattr(self, "_stream_mapping", None)
        if mapping is not None:
            readers[id(mapping)] = mapping
            self._stream_mapping = None
        with ExitStack() as cleanup:
            for reader in readers.values():
                close = getattr(reader, "close", None)
                if callable(close):
                    cleanup.callback(close)

    def release_base_transformer(self) -> None:
        """Move the preview transformer off the compute device for the refiner.

        The preview transformer stays on CPU, so refinement terminates the
        current sampling session; the owning session restores its placement
        before the next generation.
        """
        self.set_inference_stage_profiler(False)
        self.release_inference_paged_experts()
        self._release_block_swap_binding()
        self.transformer.to(device=torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def validate_refinement_request(
        self,
        request: dict[str, Any],
        *,
        frames: int,
        height: int,
        width: int,
    ) -> dict[str, Any]:
        """Resolve a refinement request against the released refiner profile.

        Absent values take the release profile, so ``--refine`` alone runs the
        shipped refinement. Keys that describe another family's mechanism are
        rejected rather than ignored: MAGI-2 enters the refiner at a fixed index
        into a zero-terminal-SNR table, not at a rectified-flow ``t_thresh``.

        Resolving here also arms the stage, which is what makes the latent
        layout report the refined output rate.
        """
        latent_frames = int(self.preview_latent_geometry(
            frame_count=int(frames), height=int(height), width=int(width)
        )[1])
        if latent_frames < 2:
            raise RuntimeError(
                "MAGI-2 refinement resamples the preview latent in time and "
                f"needs at least two latent frames; frames={int(frames)} maps to "
                f"{latent_frames}."
            )
        unsupported = sorted(
            key
            for key in ("t_thresh", "sigma_tail_steps")
            if request.get(key) is not None
        )
        if unsupported:
            raise RuntimeError(
                "The MAGI-2 refiner does not implement "
                + ", ".join(f"--refiner-{key.replace('_', '-')}" for key in unsupported)
                + ". It re-noises once at magi2_refiner_noise_value of the "
                "zero-terminal-SNR table declared by the refiner profile; change "
                "the profile through "
                "model.params.family_params.refiner_config_path instead."
            )
        refiner = self._refiner_assets()
        if not refiner.has_weights():
            raise RuntimeError(
                "MAGI-2 refinement requires a separate checkpoint under "
                f"'{refiner.checkpoint_dir()}' holding "
                "model.safetensors.index.json and its shards."
            )
        settings = refiner.settings(
            steps=request.get("steps"),
            cfg_scale=request.get("cfg_scale"),
            shift=request.get("shift"),
            height=request.get("height"),
            width=request.get("width"),
            preview_height=int(height),
            preview_width=int(width),
            scheduler=str(request.get("scheduler") or MAGI2_NATIVE_SOLVER),
        )
        self._refine_settings = settings
        return settings.as_request()

    def refine_inference_latent(
        self,
        *,
        base_latent: Any,
        request: dict[str, Any],
        prompt: str,
        negative_prompt: str,
        seed: int,
        device: str,
        dtype: Any | None,
        conditioning: Any | None = None,
    ) -> Any:
        from mirai.core.models.magi2_preview.refiner import run_refine

        if self._refine_settings is None:
            raise RuntimeError(
                "MAGI-2 refinement must be validated before it runs; "
                "validate_refinement_request() resolves the release profile."
            )
        # The released refiner takes the Preview video latent and the same text
        # pair. Reference image tokens belong to the Preview transformer.
        _ = request, conditioning, dtype
        joint = isinstance(base_latent, JointMediaLatents)
        refined = run_refine(
            pipeline=self,
            refiner=self._refiner_assets(),
            base_latent=torch.as_tensor(base_latent.video if joint else base_latent),
            settings=self._refine_settings,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=int(seed),
            device=str(device),
        )

        return replace(base_latent, video=refined) if joint else refined

    def refiner_forward(self, latents: Any, context: Any) -> Any:
        """One velocity forward through the loaded refiner transformer.

        The refiner takes no timestep: it is entered at one fixed corruption
        level, and the solver alone advances the state. Its audio track is empty
        by design — the released profile sets
        ``magi2_refiner_audio_noise_scale = -1``, the sentinel for "no audio
        tokens at all" — so the audio velocity comes back empty and is dropped.
        """
        from mirai.vendors.magi2_preview.pipeline.inference_engine import EvalInput

        refiner = self._refiner_assets()
        if not refiner.loaded:
            raise RuntimeError("MAGI-2 refiner is not loaded; call load_refiner() first.")
        video = torch.as_tensor(latents)
        device = video.device
        audio_channels = int(
            refiner.runtime_config().magi2_refiner_arch_config.audio_in_channels
        )
        empty_audio = torch.zeros(1, 0, audio_channels, dtype=torch.float32, device=device)
        text = torch.as_tensor(context).to(device=device, dtype=torch.float32)
        packed = refiner.data_proxy.process_input(
            EvalInput(
                x_t=video,
                audio_x_t=empty_audio,
                audio_feat_len=torch.tensor([0], device=device),
                txt_feat=text,
                txt_feat_len=torch.tensor([int(text.shape[1])], device=device),
                ref_audio_feat=empty_audio,
                ref_audio_feat_len=torch.tensor([0], device=device),
                ref_video_feat=torch.empty_like(video),
                ref_video_feat_len=torch.tensor([0], device=device),
            ),
            compact=True,
        )
        prediction = refiner.forward(packed)
        video_velocity, audio_velocity = refiner.data_proxy.process_output(prediction)
        if audio_velocity is not None and audio_velocity.numel() > 0:
            raise RuntimeError(
                "The MAGI-2 refiner returned audio velocity for an empty audio "
                "track, so the configured refiner profile does not match the "
                "released audio-free refinement."
            )
        return video_velocity

    def refiner_cfg_forward(
        self, latents: Any, context: Any, context_null: Any
    ) -> tuple[Any, Any]:
        """Evaluate both CFG branches with one refiner layer-residency pass."""
        from mirai.vendors.magi2_preview.pipeline.inference_engine import EvalInput

        refiner = self._refiner_assets()
        if not refiner.loaded:
            raise RuntimeError("MAGI-2 refiner is not loaded; call load_refiner() first.")
        video = torch.as_tensor(latents)
        device = video.device
        audio_channels = int(
            refiner.runtime_config().magi2_refiner_arch_config.audio_in_channels
        )
        empty_audio = torch.zeros(1, 0, audio_channels, dtype=torch.float32, device=device)

        def pack(value: Any) -> tuple[tuple[Any, Any, Any, Any, Any], Any]:
            text = torch.as_tensor(value).to(device=device, dtype=torch.float32)
            packed = refiner.data_proxy.process_input(
                EvalInput(
                    x_t=video,
                    audio_x_t=empty_audio,
                    audio_feat_len=torch.tensor([0], device=device),
                    txt_feat=text,
                    txt_feat_len=torch.tensor([int(text.shape[1])], device=device),
                    ref_audio_feat=empty_audio,
                    ref_audio_feat_len=torch.tensor([0], device=device),
                    ref_video_feat=torch.empty_like(video),
                    ref_video_feat_len=torch.tensor([0], device=device),
                ),
                compact=True,
            )
            return packed, refiner.data_proxy.output_layout()

        cond_packed, cond_layout = pack(context)
        null_packed, null_layout = pack(context_null)
        cond_prediction, null_prediction = refiner.forward_pair(
            cond_packed, null_packed
        )
        cond_video, cond_audio = refiner.data_proxy.process_output(
            cond_prediction, layout=cond_layout
        )
        null_video, null_audio = refiner.data_proxy.process_output(
            null_prediction, layout=null_layout
        )
        for audio_velocity in (cond_audio, null_audio):
            if audio_velocity is not None and audio_velocity.numel() > 0:
                raise RuntimeError(
                    "The MAGI-2 refiner returned audio velocity for an empty audio track."
                )
        return cond_video, null_video

    def validate_config(self, config: Any) -> list[str]:
        errors: list[str] = []
        if str(config.model.type).strip().lower() not in {"magi2-preview", "magi-2-preview"}:
            errors.append("MAGI-2 pipeline requires model.type='magi2-preview'.")
        return errors

    def get_trainable_parameters(self):
        return [parameter for parameter in self.transformer.parameters() if parameter.requires_grad]

    def get_named_trainable_parameters(self):
        return [(name, parameter) for name, parameter in self.transformer.named_parameters() if parameter.requires_grad]

    def get_training_model(self) -> Any:
        return self.transformer

    def get_training_diagnostics(self) -> dict[str, Any]:
        diagnostics = dict(getattr(self, "_last_diagnostics", {}))
        if getattr(self, "_mirai_layer_residency", None) is not None:
            diagnostics["packed_expert_stream"] = self.packed_stream_telemetry()
        for store in self._expert_stores.values():
            reader = getattr(store, "_packed_range_reader", None)
            if reader is not None:
                diagnostics["packed_expert_stream"] = reader.snapshot()
                break
        return diagnostics

    def train(self, mode: bool = True):
        self.transformer.train(mode)
        state = getattr(self, "_routing_collapse", None)
        if state is not None:
            state.observer.set_enabled(bool(mode))
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        state = self._full_adapter_state(*args, **kwargs)
        if getattr(self, "_sparse_expert_export", False):
            from mirai.core.models.adapters.sparse_expert_export import SparseExpertExportPolicy

            policy = SparseExpertExportPolicy(enabled=True)
            prefix = kwargs.get("prefix", "")
            for name, module in self.transformer.named_modules():
                if "._mirai_expert_lora." in name and policy.write_module_state(state, name=prefix + name, module=module):
                    del state[f"{prefix}{name}.lora_a"], state[f"{prefix}{name}.lora_b"]
        return state

    def _full_adapter_state(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        full = self.transformer.state_dict(*args, **kwargs)
        adapter = {
            key: value for key, value in full.items()
            if ("parametrizations." in key and key.endswith(("lora_a", "lora_b")))
            or ("._mirai_expert_lora." in key and key.endswith(
                (".lora_a", ".lora_b", ".lora_alpha", ".active_expert_mask")
            ))
            or ("._mirai_perft_e." in key and key.endswith(
                (".router_weight", ".lora_a", ".lora_b", ".perft_e_top_k", ".perft_e_alpha")
            ))
        }
        digest = getattr(self, "_expert_pruning_digest", None)
        if digest is not None:
            adapter["__mirai_magi2_pruning_digest__"] = torch.tensor(list(digest), dtype=torch.uint8)
        block = getattr(self.transformer, "block", None)
        side_net = getattr(block, "_mirai_ladder_side", None) if block is not None else None
        if side_net is not None:
            adapter.update(side_net.export_structural_state())
        return adapter

    def load_state_dict(self, state: dict[str, Any], strict: bool = True):
        """Load the adapter surface reported by :meth:`state_dict`.

        The payload is applied to the wrapped transformer non-strictly because it
        never carries the frozen base tensors. ``strict`` is enforced against the
        adapter surface itself: a payload that does not cover exactly the
        configured LoRA parameters is a lineage mismatch and fails.
        """
        self.validate_adapter_payload(state)
        from mirai.core.models.adapters.sparse_expert_export import (
            MASK_SUFFIX,
            SPARSE_A_SUFFIX,
            SPARSE_B_SUFFIX,
            SPARSE_IDS_SUFFIX,
            load_compact_expert_adapter,
        )

        layout = self._full_adapter_state()
        expected = set(layout)
        supplied = set(state)
        for key in expected & supplied:
            if "._mirai_expert_lora." in key and key.endswith((".lora_a", ".lora_b")):
                if not isinstance(state[key], torch.Tensor) or state[key].shape != layout[key].shape:
                    raise ValueError(f"Incompatible MAGI-2 expert LoRA factor shape for '{key}'.")
        compact_suffixes = (SPARSE_A_SUFFIX, SPARSE_B_SUFFIX, SPARSE_IDS_SUFFIX)
        compact_names = {key.rsplit(".", 1)[0] for key in supplied if key.endswith(compact_suffixes)}
        compact_modules = {}
        compact_keys = set()
        for name in sorted(compact_names):
            a_key, b_key = f"{name}.lora_a", f"{name}.lora_b"
            keys = {f"{name}{suffix}" for suffix in (*compact_suffixes, MASK_SUFFIX, ".lora_alpha")}
            if a_key not in expected or "._mirai_expert_lora." not in name or not keys <= supplied or {a_key, b_key} & supplied:
                raise ValueError(f"Invalid compact MAGI-2 expert adapter '{name}'.")
            module = self.transformer.get_submodule(name)
            ids = state[f"{name}{SPARSE_IDS_SUFFIX}"]
            mask = state[f"{name}{MASK_SUFFIX}"]
            if (
                not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.ndim != 1
                or not isinstance(mask, torch.Tensor) or mask.shape != module.active_expert_mask.shape
                or not bool(((mask == 0) | (mask == 1)).all())
                or not torch.equal(ids.cpu(), mask.nonzero().flatten().cpu())
                or (module.compact_expert_ids() is not None and tuple(ids.tolist()) != module.compact_expert_ids())
            ):
                raise ValueError(f"Invalid selected expert IDs or mask for '{name}'.")
            for suffix, parameter in ((SPARSE_A_SUFFIX, module.lora_a), (SPARSE_B_SUFFIX, module.lora_b)):
                value = state[f"{name}{suffix}"]
                shared = suffix == SPARSE_A_SUFFIX and module.shared_lora_a
                shape = parameter.shape if shared else (ids.numel(), *parameter.shape[1:])
                if not isinstance(value, torch.Tensor) or value.shape != shape:
                    raise ValueError(f"Invalid compact MAGI-2 expert adapter shape for '{name}{suffix}'.")
            alpha = state[f"{name}.lora_alpha"]
            if not isinstance(alpha, torch.Tensor) or alpha.numel() != 1:
                raise ValueError(f"Invalid compact MAGI-2 expert adapter alpha for '{name}'.")
            expected.difference_update({a_key, b_key})
            expected.update(keys)
            compact_keys.update(keys)
            compact_modules[name] = module
        if strict or getattr(self, "_expert_pruning_digest", None) is not None:
            missing = sorted(expected - supplied) if strict else []
            unexpected = sorted(supplied - expected)
            if missing or unexpected:
                raise ValueError(
                    "MAGI-2 adapter state does not match the configured LoRA "
                    f"targets (missing={missing[:4]}, unexpected={unexpected[:4]})."
                )
        result = self.transformer.load_state_dict(
            {key: value for key, value in state.items()
             if key not in compact_keys
             and key != "__mirai_magi2_pruning_digest__"
             and not str(key).startswith("ladder_side.")},
            strict=False,
        )
        block = getattr(self.transformer, "block", None)
        side_net = getattr(block, "_mirai_ladder_side", None) if block is not None else None
        side_state = {key: value for key, value in state.items() if str(key).startswith("ladder_side.")}
        if side_net is not None:
            side_net.load_structural_state(side_state, strict=strict)
        elif side_state:
            raise ValueError(
                "Checkpoint contains ladder_side.* structural adapter state, "
                "but this pipeline has no attached ladder side network."
            )
        with torch.no_grad():
            for name, module in compact_modules.items():
                load_compact_expert_adapter(module, name, state)
        return result


class Magi2PreviewModelFamilyProvider(ModelFamilyProvider):
    _ALLOWED_FAMILY_PARAMS = {
        "nf4_fuse_gate_up",
        "expert_cpu_max_tokens",
        "expert_read_gap_bytes",
        "expert_ready_window",
        "inference_ready_surrogate",
        "expert_contextual_lookahead",
        "expert_prefetch_lookahead",
        "expert_router_backend",
        "expert_pinned_staging_gib",
        "expert_compact_lora",
        "expert_lora_basis",
        "expert_lora_update_interval",
        "expert_lora_overlap",
        "shared_expert_overlap",
        "expert_lora_group_size",
        "expert_segment_window_mib",
        "expert_lora_fused_add",
        "expert_lora_padding_percent",
        "expert_int8_checkpoint",
        "expert_int8_checkpoint_offload",
        "expert_int8_checkpoint_lz4",
        "expert_int8_checkpoint_bitpack",
        "expert_fused_fp4",
        "expert_fused_gguf",
        "expert_fused_int4",
        "expert_fused_fp8",
        "expert_fused_nf4",
        "expert_persistent_packed",
        "expert_packed_graph_cache_size",
        "sampler_graph",
        "block_residual_cache",
        "triton_rope",
        "attention_tile_size",
        "training_attention_window",
        "sampler_graph_pinned_gib",
        "paged_graph_input_workspace_pages",
        "expert_nvfp4_native_layout",
        "expert_pruning_plan_path",
        "expert_consolidation_plan_path",
        "expert_shared_basis_rank",
        "expert_mixture_basis_rank",
        "expert_mixture_basis_count",
        "expert_mixture_basis_steps",
        "expert_mixture_basis_down_format",
        "expert_pruning_adapter_source_plan_path",
        "expert_rotation_group_size",
        "expert_working_set_fraction",
        "expert_working_set_hold_steps",
        "expert_working_set_anneal_steps",
        "companion_weight_quantization",
        "norm_weight_quantization",
        "config_path",
        "audio_tokens",
        "audio_vae_path",
        "refiner_config_path",
        "refiner_subfolder",
        "refiner_attention_backend",
        "refiner_query_chunk_size",
        "refiner_head_chunk_size",
        "refiner_cpu_activations",
        "refiner_strict_parity",
        "refiner_weight_quantization",
        "refiner_cuda_graph",
        "refiner_block_swap_mode",
        "vae_decode_chunk_size",
        "vae_decode_tile_size",
        "vae_decode_tile_overlap",
    }

    def __init__(self, model_type: str = "magi2-preview") -> None:
        super().__init__(
            model_type=model_type,
            sage_checkpointing=True,
            sage_layer_pingpong=True,
            native=True,
            sparse_moe=True,
            strict_native_assets_by_default=True,
            batched_cfg_inference=True,
            paired_cfg_inference=True,
            inference_decoupled_topk=True,
            expert_pruning_calibration=True,
            diet_calibration_dense_source=True,
            prototype_calibration_dense_source=True,
            diet_calibration_cfg_mode="paired",
            expert_precision_calibration=True,
            esft_expert_selection=True,
            perft_e_adapter=True,
            ladder_side_tuning=True,
            # Raw media is encoded by the family-owned Qwen3.5/Wan2.2 encoder
            # returned from build_native_cache_encoder(); no generic pixel
            # projection is a valid MAGI-2 latent.
            native_cache_encoding=True,
            config_defaults_name="magi2_preview",
            inference_tasks=(TEXT_TO_VIDEO, IMAGE_TO_VIDEO),
            inference_prompt_rewriters=("magi2_structured",),
            dataset_caption_formats=("raw",),
            pipeline_type=Magi2PreviewPipeline,
        )

    def supports_moe_sieve(self, cfg: Any) -> bool:
        return self.supports_esft_expert_selection(cfg)

    def supports_esft_expert_selection(self, cfg: Any = None) -> bool:
        return cfg is None or (
            str(cfg.adapter.type).strip().lower() == "lora"
            and str(cfg.adapter.target_preset).strip().lower() == "attn_router_routed_experts"
        )

    expert_prefetch_predictor_modes = ("residual", "online", "grouter")

    def validate_expert_prefetch(self, cfg: Any) -> None:
        if cfg.training.grad_accum_schedule == "layerwise":
            raise ValueError("expert_prefetch_predictor_mode requires a full forward pass, incompatible with layerwise.")
        family = cfg.model.params.family_params or {}
        for key in ("expert_prefetch_lookahead", "expert_contextual_lookahead"):
            if family.get(key):
                raise ValueError(f"expert_prefetch_predictor_mode conflicts with {key}.")
        memory = cfg.memory
        host = memory.packed_stream_backend in ("staged", "direct_io", "io_uring") and memory.packed_stream_cache_gib > 0
        gds = (memory.expert_prefetch_predictor_mode == "residual" and memory.packed_stream_backend == "gds"
               and memory.packed_stream_gds_vram_lookahead_slots > 0)
        if (memory.weight_residency_strategy != "stream_disk" or not memory.frozen_weight_packed_state_path
                or not (host or gds)):
            raise ValueError("expert_prefetch_predictor_mode requires packed streaming with a supported cache.")

    def supports_token_masking(self, cfg: Any = None) -> bool:
        _ = cfg
        return True

    def adapter_disable_is_exact(self, cfg: Any = None) -> bool:
        if cfg is None:
            return False
        adapter = getattr(cfg, "adapter", None)
        if adapter is None:
            return False
        adapter_type = str(getattr(adapter, "type", "lora")).strip().lower()
        if adapter_type != "lora":
            return False
        if bool(getattr(adapter, "perft_e_enabled", False)):
            return False
        if str(getattr(adapter, "expert_selection", "all")).strip().lower() != "all":
            return False
        if bool(getattr(adapter, "use_dora", False)):
            return False
        if str(getattr(adapter, "timestep_rank_schedule", "none")).strip().lower() != "none":
            return False
        if int(getattr(adapter, "condenser_rank", 0)) > 0:
            return False
        if bool(getattr(adapter, "ladder_side_enabled", False)):
            return False
        return True

    def supports_feature_tap(self, cfg: Any = None) -> bool:
        _ = cfg
        return False

    def supports_paired_batches(self, cfg: Any = None) -> bool:
        _ = cfg
        return False

    def build_esft_calibration_targets(self, pipeline: Any) -> dict[str, Any]:
        from mirai.core.moe.calibration.esft import ESFTCalibrationTarget

        targets: dict[str, ESFTCalibrationTarget] = {}
        for name, module in iter_magi2_moe_layers(pipeline.transformer):
            if getattr(module, "_mirai_expert_lora", None) is None:
                continue
            target = ESFTCalibrationTarget(
                name=name,
                router=module,
                num_experts=int(module.local_flatten_num_experts),
            ).validate()
            targets[target.name] = target
        if not targets:
            raise ValueError("MAGI-2 ESFT calibration found no routed expert LoRA layers.")
        return targets

    def validate_inference_prompt_rewriter(self, name: str) -> None:
        super().validate_inference_prompt_rewriter(name)
        if name.strip().lower() == "magi2_structured":
            from . import prompt_enhancer  # noqa: F401  # Registers the opt-in rewriter.

    def build_diet_calibration_targets(self, pipeline: Any):
        from mirai.core.models.magi2_preview.expert_pruning import build_magi2_diet_calibration_targets

        return build_magi2_diet_calibration_targets(pipeline.transformer)

    def supports_prototype_calibration(self, cfg: Any = None) -> bool:
        return cfg is not None and str(cfg.model.params.expert_consolidation).strip().lower() == "hierarchical_output"

    def build_prototype_calibration_targets(self, pipeline: Any):
        from mirai.core.models.magi2_preview.expert_pruning import build_magi2_hierarchical_calibration_targets

        return build_magi2_hierarchical_calibration_targets(pipeline.transformer)

    def prototype_dense_source_fingerprint(self, pipeline: Any) -> str:
        return "sha256:" + self.diet_dense_source_fingerprint(pipeline)

    def diet_dense_source_fingerprint(self, pipeline: Any) -> str:
        from mirai.core.models.magi2_preview.expert_pruning import magi2_diet_source_fingerprint

        return magi2_diet_source_fingerprint(pipeline.transformer)

    def build_expert_pruning_calibration_targets(self, pipeline: Any):
        from mirai.core.models.magi2_preview.expert_pruning import build_magi2_pruning_calibration_targets

        return build_magi2_pruning_calibration_targets(pipeline.transformer)

    def build_expert_precision_calibration_targets(self, pipeline: Any):
        from mirai.core.models.magi2_preview.mixed_experts import build_magi2_precision_calibration_targets

        return build_magi2_precision_calibration_targets(
            pipeline.transformer, blocksize=pipeline._nf4_blocksize,
            audio_noise_generator=pipeline._audio_noise_generator,
            rotation_group_size=pipeline._expert_rotation_group_size,
            rotation_mode=pipeline._configured_expert_rotation_mode(),
        )

    def expert_precision_candidate_formats(self) -> tuple[str, ...]:
        from mirai.core.models.compressed_weights.quantization.peak_quant import PEAK_BITS

        return (*MAGI2_PACKED_EXPERT_FORMATS, *PEAK_BITS, "bf16")

    def validate_family_params(self, params: dict[str, Any]) -> list[str]:
        from mirai.core.models.magi2_preview.companion_weights import MAGI2_COMPANION_FORMATS, MAGI2_NORM_FORMATS
        from mirai.core.models.magi2_preview.mixed_experts import MAGI2_EXPERT_ROTATION_SIZES

        unknown = sorted(set(params) - self._ALLOWED_FAMILY_PARAMS)
        errors = [f"Unknown MAGI-2 family parameter '{name}'." for name in unknown]
        graph_input_pages = params.get("paged_graph_input_workspace_pages", 0)
        if type(graph_input_pages) is not int or graph_input_pages < 0:
            errors.append("MAGI-2 paged_graph_input_workspace_pages must be a non-negative integer.")
        graph_mode = params.get("sampler_graph", "off")
        try:
            if residual_cache_range(params.get("block_residual_cache")) and graph_mode != "off":
                errors.append("MAGI-2 block_residual_cache requires sampler_graph off.")
        except ValueError as exc:
            errors.append(str(exc))
        if type(params.get("triton_rope", False)) is not bool:
            errors.append("MAGI-2 triton_rope must be a boolean.")
        tile_size = params.get("attention_tile_size", 0)
        try:
            if training_window(params.get("training_attention_window")) and not tile_size:
                errors.append("MAGI-2 training_attention_window requires attention_tile_size.")
        except ValueError as exc:
            errors.append(str(exc))
        if type(tile_size) is not int or not 0 <= tile_size <= 1024:
            errors.append("MAGI-2 attention_tile_size must be an integer in [0, 1024].")
        elif tile_size and graph_mode != "off":
            errors.append("MAGI-2 attention_tile_size requires sampler_graph off.")
        graph_pinned = params.get("sampler_graph_pinned_gib", 0.0)
        if graph_mode not in ("off", "required"):
            errors.append("MAGI-2 sampler_graph must be 'off' or 'required'.")
        if (type(graph_pinned) not in (int, float) or not math.isfinite(graph_pinned)
                or graph_pinned < 0 or (graph_mode == "required") != (graph_pinned > 0)):
            errors.append("MAGI-2 sampler_graph requires a positive sampler_graph_pinned_gib budget.")
        lookahead = params.get("expert_prefetch_lookahead", 0)
        if params.get("expert_router_backend", "torch") not in ("torch", "triton"):
            errors.append("MAGI-2 expert_router_backend must be 'torch' or 'triton'.")
        if type(lookahead) is not int or lookahead not in (0, 1, 2):
            errors.append("MAGI-2 expert_prefetch_lookahead must be 0, 1, or 2.")
        staging_gib = params.get("expert_pinned_staging_gib")
        if staging_gib is not None and (type(staging_gib) not in {int, float} or not 0 <= staging_gib <= 6):
            errors.append("MAGI-2 expert_pinned_staging_gib must be between 0 and 6.")
        from .expert_lora import expert_lora_options

        try:
            expert_lora_options(params)
        except ValueError as exc:
            errors.append(str(exc))
        if type(params.get("expert_compact_lora", False)) is not bool:
            errors.append("MAGI-2 expert_compact_lora must be a boolean.")
        if type(params.get("expert_lora_overlap", False)) is not bool:
            errors.append("MAGI-2 expert_lora_overlap must be a boolean.")
        if type(params.get("shared_expert_overlap", False)) is not bool:
            errors.append("MAGI-2 shared_expert_overlap must be a boolean.")
        group_size = params.get("expert_lora_group_size", 0)
        if type(group_size) is not int or group_size not in (0, *range(2, 33)):
            errors.append("MAGI-2 expert_lora_group_size must be 0 or an integer in [2, 32].")
        window = params.get("expert_segment_window_mib", 0)
        if type(window) is not int or not 0 <= window <= 65536:
            errors.append("MAGI-2 expert_segment_window_mib must be an integer in [0, 65536].")
        if type(params.get("expert_lora_fused_add", False)) is not bool:
            errors.append("MAGI-2 expert_lora_fused_add must be a boolean.")
        elif params.get("expert_lora_fused_add") and (not group_size or not any(
            params.get(key) is True for key in ("expert_fused_fp4", "expert_fused_gguf", "expert_fused_int4", "expert_fused_fp8")
        )):
            errors.append("MAGI-2 expert_lora_fused_add requires grouped LoRA and a fused packed kernel.")
        padding = params.get("expert_lora_padding_percent", 0)
        if type(padding) is not int or not 0 <= padding <= 100:
            errors.append("MAGI-2 expert_lora_padding_percent must be an integer in [0, 100].")
        elif padding and not group_size:
            errors.append("MAGI-2 expert_lora_padding_percent requires expert_lora_group_size.")
        if type(params.get("expert_int8_checkpoint", False)) is not bool:
            errors.append("MAGI-2 expert_int8_checkpoint must be a boolean.")
        if type(params.get("expert_int8_checkpoint_offload", False)) is not bool:
            errors.append("MAGI-2 expert_int8_checkpoint_offload must be a boolean.")
        elif params.get("expert_int8_checkpoint_offload") and params.get("expert_int8_checkpoint") is not True:
            errors.append("MAGI-2 expert_int8_checkpoint_offload requires expert_int8_checkpoint.")
        if type(params.get("expert_int8_checkpoint_lz4", False)) is not bool:
            errors.append("MAGI-2 expert_int8_checkpoint_lz4 must be a boolean.")
        elif params.get("expert_int8_checkpoint_lz4") and params.get("expert_int8_checkpoint_offload") is not True:
            errors.append("MAGI-2 expert_int8_checkpoint_lz4 requires expert_int8_checkpoint_offload.")
        if type(params.get("expert_int8_checkpoint_bitpack", False)) is not bool:
            errors.append("MAGI-2 expert_int8_checkpoint_bitpack must be a boolean.")
        elif params.get("expert_int8_checkpoint_bitpack") and (
            params.get("expert_int8_checkpoint_lz4") or params.get("expert_int8_checkpoint_offload") is not True
        ):
            errors.append("MAGI-2 expert_int8_checkpoint_bitpack requires checkpoint offload without LZ4.")
        if type(params.get("expert_fused_fp4", False)) is not bool:
            errors.append("MAGI-2 expert_fused_fp4 must be a boolean.")
        if type(params.get("expert_fused_gguf", False)) is not bool:
            errors.append("MAGI-2 expert_fused_gguf must be a boolean.")
        if type(params.get("expert_fused_nf4", False)) is not bool:
            errors.append("MAGI-2 expert_fused_nf4 must be a boolean.")
        if type(params.get("expert_fused_fp8", False)) is not bool:
            errors.append("MAGI-2 expert_fused_fp8 must be a boolean.")
        if type(params.get("expert_fused_int4", False)) is not bool:
            errors.append("MAGI-2 expert_fused_int4 must be a boolean.")
        if type(params.get("expert_persistent_packed", False)) is not bool:
            errors.append("MAGI-2 expert_persistent_packed must be a boolean.")
        elif params.get("expert_persistent_packed") and not any(
            params.get(key) is True for key in ("expert_fused_fp4", "expert_fused_gguf", "expert_fused_int4", "expert_fused_fp8")
        ):
            errors.append("MAGI-2 expert_persistent_packed requires a fused packed expert mode.")
        graph_size = params.get("expert_packed_graph_cache_size", 0)
        if type(graph_size) is not int or not 0 <= graph_size <= 8:
            errors.append("MAGI-2 expert_packed_graph_cache_size must be an integer in [0, 8].")
        elif graph_size and params.get("expert_persistent_packed") is not True:
            errors.append("MAGI-2 expert_packed_graph_cache_size requires expert_persistent_packed.")
        cpu_max = params.get("expert_cpu_max_tokens", 0)
        gap = params.get("expert_read_gap_bytes", 0)
        window = params.get("expert_ready_window", 0)
        if params.get("inference_ready_surrogate") is not None:
            from .grouped_moe import ready_surrogate_policy

            try:
                ready_surrogate_policy(params["inference_ready_surrogate"])
            except ValueError as exc:
                errors.append(str(exc))
            if graph_mode != "off":
                errors.append("MAGI-2 inference_ready_surrogate requires sampler_graph off.")
        if type(params.get("expert_contextual_lookahead", False)) is not bool:
            errors.append("MAGI-2 expert_contextual_lookahead must be a boolean.")
        if type(window) is not int or window not in (0, *range(2, 33)):
            errors.append("MAGI-2 expert_ready_window must be 0 or an integer in [2, 32].")
        if type(gap) is not int or not 0 <= gap <= 32 * 1024**2:
            errors.append("MAGI-2 expert_read_gap_bytes must be an integer in [0, 33554432].")
        if type(cpu_max) is not int or not 0 <= cpu_max <= 10:
            errors.append("MAGI-2 expert_cpu_max_tokens must be an integer in [0, 10].")
        if type(params.get("expert_nvfp4_native_layout", False)) is not bool:
            errors.append("MAGI-2 expert_nvfp4_native_layout must be a boolean.")
        from mirai.core.models.magi2_preview.working_set import Magi2ExpertWorkingSet

        try:
            Magi2ExpertWorkingSet(
                fraction=params.get("expert_working_set_fraction", 1.0),
                hold_steps=params.get("expert_working_set_hold_steps", 4),
                anneal_steps=params.get("expert_working_set_anneal_steps", 0),
            )
        except ValueError as exc:
            errors.append(str(exc))
        basis_rank = params.get("expert_shared_basis_rank", 0)
        if type(basis_rank) is not int or basis_rank < 0:
            errors.append("MAGI-2 expert_shared_basis_rank must be a non-negative integer.")
        mixture_rank = params.get("expert_mixture_basis_rank", 0)
        if type(mixture_rank) is not int or mixture_rank < 0:
            errors.append("MAGI-2 expert_mixture_basis_rank must be a non-negative integer.")
        for key in ("expert_mixture_basis_count", "expert_mixture_basis_steps"):
            value = params.get(key, 4 if key.endswith("count") else 1000)
            if type(value) is not int or value < 1:
                errors.append(f"MAGI-2 {key} must be a positive integer.")
        if params.get("expert_mixture_basis_down_format", "fp8") not in MAGI2_PACKED_EXPERT_FORMATS:
            errors.append("MAGI-2 expert_mixture_basis_down_format must be a supported packed expert format.")
        if params.get("companion_weight_quantization", "none") not in MAGI2_COMPANION_FORMATS:
            errors.append("MAGI-2 companion_weight_quantization must be 'none', 'fp8', or 'nf4'.")
        if params.get("norm_weight_quantization", "none") not in MAGI2_NORM_FORMATS:
            errors.append("MAGI-2 norm_weight_quantization must be 'none' or 'int8'.")
        rotation = params.get("expert_rotation_group_size", 0)
        if type(rotation) is not int or rotation not in MAGI2_EXPERT_ROTATION_SIZES:
            errors.append("MAGI-2 expert_rotation_group_size must be 0, 4, 16, 64, or 256.")
        if not isinstance(params.get("nf4_fuse_gate_up", False), bool):
            errors.append("MAGI-2 family_params.nf4_fuse_gate_up must be a boolean.")
        if not isinstance(params.get("audio_vae_path", ""), str):
            errors.append("MAGI-2 family_params.audio_vae_path must be a local directory string.")
        audio_tokens = params.get("audio_tokens", -1)
        if not _valid_audio_tokens(audio_tokens):
            errors.append("MAGI-2 family_params.audio_tokens must be -1 (auto) or a nonnegative integer.")
        for name in (
            "expert_pruning_plan_path",
            "expert_consolidation_plan_path",
            "expert_pruning_adapter_source_plan_path",
            "refiner_config_path",
            "refiner_subfolder",
            "refiner_attention_backend",
            "refiner_cuda_graph",
            "refiner_block_swap_mode",
        ):
            value = params.get(name)
            if value is not None and not isinstance(value, str):
                errors.append(f"MAGI-2 family_params.{name} must be a string.")
        attention = params.get("refiner_attention_backend")
        chunk = params.get("refiner_query_chunk_size", 0)
        head_chunk = params.get("refiner_head_chunk_size", 0)
        cpu_activations = params.get("refiner_cpu_activations", False)
        if type(params.get("refiner_strict_parity", False)) is not bool:
            errors.append("MAGI-2 family_params.refiner_strict_parity must be a boolean.")
        if type(head_chunk) is not int or head_chunk < 0:
            errors.append("MAGI-2 family_params.refiner_head_chunk_size must be a nonnegative integer.")
        if type(cpu_activations) is not bool:
            errors.append("MAGI-2 family_params.refiner_cpu_activations must be a boolean.")
        quantization = params.get("refiner_weight_quantization", "none")
        if not isinstance(quantization, str) or quantization.strip().lower() not in {"none", "fp8", "nf4"}:
            errors.append("MAGI-2 family_params.refiner_weight_quantization must be 'none', 'fp8', or 'nf4'.")
        graph_mode = params.get("refiner_cuda_graph", "off")
        parsed_graph_mode = Magi2RefinerGraphMode.OFF
        try:
            parsed_graph_mode = parse_refiner_cuda_graph_mode(graph_mode)
        except ValueError as exc:
            errors.append(str(exc))
        if parsed_graph_mode is not Magi2RefinerGraphMode.OFF and (
            not isinstance(quantization, str) or quantization.strip().lower() != "none"
        ):
            errors.append(
                "MAGI-2 family_params.refiner_cuda_graph requires refiner_weight_quantization='none'."
            )
        if parsed_graph_mode is not Magi2RefinerGraphMode.OFF and (
            (type(head_chunk) is int and head_chunk > 0) or cpu_activations is True
        ):
            errors.append(
                "MAGI-2 family_params.refiner_cuda_graph rejects refiner_head_chunk_size and refiner_cpu_activations."
            )
        if parsed_graph_mode is not Magi2RefinerGraphMode.OFF and isinstance(attention, str) and (
            attention.strip().lower() in {"vendor_eager", "range_flash4"}
        ):
            errors.append(
                "MAGI-2 family_params.refiner_cuda_graph requires native_flex or an auto resolution that reaches native_flex."
            )
        if type(chunk) is not int or chunk < 0:
            errors.append("MAGI-2 family_params.refiner_query_chunk_size must be a nonnegative integer.")
        elif chunk and str(attention).strip().lower() != "native_flex":
            errors.append("MAGI-2 refiner query chunking requires refiner_attention_backend='native_flex'.")
        if isinstance(attention, str):
            try:
                normalize_refiner_attention_backend(attention)
            except Magi2RefinerAttentionUnsupported as exc:
                errors.append(str(exc))
        vae_chunk = params.get("vae_decode_chunk_size")
        tile = params.get("vae_decode_tile_size", 0)
        overlap = params.get("vae_decode_tile_overlap", 4)
        if type(tile) is not int or tile < 0:
            errors.append("MAGI-2 family_params.vae_decode_tile_size must be a nonnegative integer.")
        elif type(overlap) is not int or overlap < 0 or (tile and overlap >= tile):
            errors.append("MAGI-2 VAE tile overlap must be nonnegative and smaller than an enabled tile size.")
        if vae_chunk is not None and (
            isinstance(vae_chunk, bool)
            or not isinstance(vae_chunk, int)
            or int(vae_chunk) < 0
        ):
            errors.append(
                "MAGI-2 family_params.vae_decode_chunk_size must be an integer >= 0."
            )
        swap_mode = params.get("refiner_block_swap_mode")
        if isinstance(swap_mode, str) and swap_mode.strip().lower() not in {
            "sync",
            "async",
        }:
            errors.append(
                "MAGI-2 family_params.refiner_block_swap_mode must be "
                "'sync' or 'async'."
            )
        subfolder = params.get("refiner_subfolder")
        # Both flavours are tested because the rule is about the value, not
        # about the host the config happens to be validated on.
        if isinstance(subfolder, str) and (
            PurePosixPath(subfolder).is_absolute()
            or PureWindowsPath(subfolder).is_absolute()
            or ".." in PurePosixPath(subfolder.replace("\\", "/")).parts
        ):
            errors.append(
                "MAGI-2 family_params.refiner_subfolder names a directory inside "
                "the snapshot root; it must be relative and must not traverse "
                "upwards."
            )
        return errors

    def west_capture_consumer(self, pipeline):
        from mirai.core.models.magi2_preview.basa import Magi2WestCaptureConsumer

        if not isinstance(pipeline, Magi2PreviewPipeline):
            raise ValueError("WEST MAGI-2 capture requires a MAGI-2 pipeline.")
        return Magi2WestCaptureConsumer(pipeline)

    def generation_defaults(self) -> FamilyGenerationDefaults:
        from mirai.vendors.magi2_preview.pipeline.inference_engine import (
            NEGATIVE_PROMPT,
        )

        return FamilyGenerationDefaults(
            negative_prompt=NEGATIVE_PROMPT,
            steps=MAGI2_RELEASED_PREVIEW_STEPS,
            cfg_scale=MAGI2_RELEASED_PREVIEW_CFG_SCALE,
            scheduler=MAGI2_NATIVE_SOLVER,
            width=MAGI2_RELEASED_PREVIEW_WIDTH,
            height=MAGI2_RELEASED_PREVIEW_HEIGHT,
            frames=MAGI2_RELEASED_FRAMES,
        )

    def validate_runtime_compatibility(
        self, cfg: Any, *, entrypoint: str = "trainer"
    ) -> list[str]:
        errors = list(super().validate_runtime_compatibility(cfg))
        requested = str(getattr(cfg.model, "attention_backend", "auto")).strip().lower()
        normalized = str(entrypoint).strip().lower().replace("_", "-")
        if requested == "sage2" and normalized not in {"infer", "inference", "eval-generate"}:
            errors.append(
                "model.attention_backend='sage2' is inference-only for MAGI-2 "
                "and cannot be used for training."
            )
        return errors

    def validate_native_backend_availability(self, cfg: Any) -> list[str]:
        root = Path(str(cfg.model.path)).expanduser()
        preview = root / "preview" if (root / "preview").is_dir() else root
        if not (preview / "model.safetensors.index.json").is_file():
            return [
                "MAGI-2 model.path must point to the Hugging Face snapshot root or "
                "its preview directory containing model.safetensors.index.json."
            ]
        return []

    def build_native_cache_encoder(
        self, config: NativeCacheEncoderConfig
    ) -> Any | None:
        if not bool(config.enabled):
            return None
        from mirai.core.dataset.native_encode import validate_native_cache_encoder
        from mirai.core.models.magi2_preview.cache import Magi2PreviewNativeCacheEncoder

        return validate_native_cache_encoder(
            Magi2PreviewNativeCacheEncoder(config),
            source="the magi2-preview model-family provider",
        )


_provider = Magi2PreviewModelFamilyProvider()
register_model_family_provider("magi2-preview", _provider)
register_model_family_provider("magi-2-preview", _provider)
