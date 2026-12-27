"""Native single-GPU Vidu-S3 Editing-Pro + Refiner pipeline and model family provider."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

import torch

from mirai.core.inference.conditioning import (
    VIDEO_TO_VIDEO,
    InferenceConditioningRequest,
    PreparedInferenceConditioning,
)
from mirai.core.models.base import (
    MemoryFeatureCapabilities,
    ModelExtensionCapabilities,
    SyntheticBatchSpec,
)
from mirai.core.models.native_video import NativeVideoPipeline, VideoLatentLayout
from mirai.core.training.masking import VideoMasking
from mirai.core.models.providers import (
    FamilyGenerationDefaults,
    ModelFamilyProvider,
    register_model_family_provider,
)
from mirai.core.training.residency.block_swap import BlockSwapManager, RoutedSwapRegion
from mirai.core.training.residency.device_placement import WeightResidencyExecutionMode
from mirai.core.training.residency.tensor_residency import (
    move_tensors_outside_modules,
    move_trainable_tensors,
)

from .assets import ViduS3Assets
from .backbone import ViduS3BackboneConfig, ViduS3MoEBackbone
from .checkpoints import load_vidu_s3_backbone, load_vidu_s3_refiner
from .qlora import (
    VIDU_S3_ADAPTER_PRESETS,
    build_vidu_s3_adapter_lineage,
    compute_vidu_s3_backbone_lineage,
    extract_vidu_s3_adapter_state,
    inject_vidu_s3_qlora,
    load_vidu_s3_adapter_state,
    normalize_vidu_s3_lineage_architecture,
    parse_vidu_s3_adapter_lineage,
    remove_vidu_s3_qlora,
    set_vidu_s3_adapter_runtime,
    set_vidu_s3_lora_scale,
    validate_vidu_s3_adapter_payload,
    validate_vidu_s3_adapter_tensors,
)
from .refiner import ViduS3EditingRefiner
from .vae import VIDU_S3_FPS, VIDU_S3_SPATIAL_STRIDE, VIDU_S3_TEMPORAL_STRIDE

VIDU_S3_ALLOWED_FAMILY_PARAMS = frozenset(
    {
        "backbone_path",
        "refiner_path",
        "text_encoder_path",
        "video_vae_path",
        "lightvae_path",
        "gemm_backend",
        "refiner_gemm_backend",
        "fps",
        "sink_frames",
        "cache_frames",
        "kv_cache_quantization",
        "text_encoder_weight_quantization",
    }
)


@dataclass
class ViduS3RefinerContext:
    """Explicit state preserved across base transformer release into refiner execution."""

    low_res_latents: torch.Tensor
    expected_frames: int
    height: int
    width: int
    seed: int


def _reference_batches(value, counts, like):
    """Yield a batch slice and ordered BCTHW references, splitting only ragged inputs."""
    batch, channels = like.shape[:2]
    if value is None or isinstance(value, (tuple, list)) and not value:
        if counts is None:
            yield slice(None), ()
            return
        rows = [()] * batch
    elif isinstance(value, torch.Tensor):
        if value.ndim == 5:
            value = value.unsqueeze(0)
        if value.ndim != 6 or value.shape[0] != batch or value.shape[1] > 2:
            raise ValueError("Expected reference_latents [B, R<=2, C, 1, H, W]")
        rows = [row.unbind() for row in value]
    elif isinstance(value, (list, tuple)):
        if all(isinstance(item, torch.Tensor) and item.ndim == 5 for item in value):
            if any(len(item) != batch for item in value):
                raise ValueError("Batched reference_latents must match batch size")
            rows = list(zip(*value))
        else:
            rows = [value] if batch == 1 and isinstance(value[0], torch.Tensor) else value
    else:
        raise ValueError("Invalid reference_latents")
    if len(rows) != batch:
        raise ValueError("Expected one reference_latents sequence per sample")
    if counts is not None:
        lengths = torch.as_tensor(counts).reshape(-1).tolist()
        if len(lengths) != batch or any(
            not isinstance(n, int) or not 0 <= n <= len(row) for n, row in zip(lengths, rows)
        ):
            raise ValueError("Invalid reference_counts")
        rows = [row[:n] for n, row in zip(lengths, rows)]
    shapes = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) > 2 or any(
            not isinstance(ref, torch.Tensor) or ref.ndim != 4
            or ref.shape[:2] != (channels, 1) or min(ref.shape[2:]) < 1 for ref in row
        ):
            raise ValueError("Expected 0..2 reference_latents of shape [C, 1, H, W]")
        shapes.append(tuple(ref.shape for ref in row))
    if len(set(shapes)) == 1:
        yield slice(None), tuple(torch.stack(items).to(like) for items in zip(*rows))
    else:
        for i, row in enumerate(rows):
            yield slice(i, i + 1), tuple(ref.unsqueeze(0).to(like) for ref in row)


def _chunk_mask(mask, target, active):
    if mask is None:
        return None
    if mask.ndim == 1:
        mask = mask[:, None, None, None, None]
    if mask.ndim == 2 and mask.shape[1] == target[0].numel():
        mask = mask.reshape_as(target)
    if mask.ndim == 2:
        mask = mask[:, None, :, None, None]
    elif mask.ndim == 4:
        mask = mask[:, None]
    if mask.ndim != 5 or mask.shape[2] not in {1, target.shape[2]}:
        raise ValueError("Vidu-S3 loss_mask must match the latent time axis")
    return mask.expand_as(target)[:, :, active]


class ViduS3Pipeline(VideoMasking, NativeVideoPipeline):
    """Native single-GPU pipeline for Vidu-S3 Editing-Pro (125B/16B MoE) + Refiner (6B)."""

    model_type = "vidu-s3"
    owns_native_conditioned_sampling = True
    supports_staged_media_conditioning = True

    def __init__(
        self,
        model_path: str = "",
        dtype: torch.dtype = torch.bfloat16,
        *,
        variant: str = "vidu-s3-editing-pro",
        attention_backend: str = "auto",
        strict_native_assets: bool = True,
        allow_distilled_training: bool = False,
        vidu_s3_training_objective: str = "euler_2step",
        family_params: Mapping[str, Any] | None = None,
        transformer: ViduS3MoEBackbone | None = None,
        refiner: ViduS3EditingRefiner | None = None,
        assets: ViduS3Assets | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.model_path = str(model_path or "")
        self.dtype = dtype
        self.variant = str(variant or "vidu-s3-editing-pro")
        self.attention_backend = str(attention_backend or "auto")
        self.strict_native_assets = bool(strict_native_assets)
        self.allow_distilled_training = bool(allow_distilled_training)
        objective = str(vidu_s3_training_objective or "euler_2step")
        if objective not in {"euler_2step", "grid_velocity_1step", "causal_single_chunk"}:
            raise ValueError(
                "Vidu-S3 training objective must be 'euler_2step', 'grid_velocity_1step' or 'causal_single_chunk'."
            )
        self.vidu_s3_training_objective = objective
        self._adapter_spec = None
        self._pending_adapter_config: dict[str, Any] | None = None
        self._adapter_lineage = None
        self._lora_scale = 1.0
        self._rank_dropout = 0.0
        self._lora_parameter_dropout = 0.0
        self._eval_grid_step = 0
        self._eval_chunk_step = 0
        self._gradient_checkpointing = "off"
        self.options: dict[str, Any] = dict(family_params or {})
        self.options.setdefault("model_path", str(model_path or ""))
        self.options.setdefault("fps", VIDU_S3_FPS)

        self.transformer: ViduS3MoEBackbone | None = transformer
        self._refiner: ViduS3EditingRefiner | None = refiner
        self.assets: ViduS3Assets = assets or ViduS3Assets(
            self.options,
            weight_dtype=dtype,
            text_quantization=str(self.options.get("text_encoder_weight_quantization", "none")),
        )

        self._base_released = False
        self._residency_strategy: str = "disabled"
        self._stream_disk_direct_shards: bool = False
        self._blocks_to_swap: int = 0
        self._block_swap_mode: str = "async"
        self._block_swap_backward: bool = False
        self._block_offload_dir: str | None = None
        self._block_residency_planner: str = "uniform"
        self._block_swap_prefetch_depth: int = 1
        self._block_residency_priority: str = "index"
        self._block_swap_transfer_strategy: str = "per_tensor"
        self._block_swap_manager: BlockSwapManager | None = None
        self._block_swap_hooks: list[Any] = []
        self._last_device: torch.device | None = None
        self._last_expected_frames: int | None = None
        self._last_output_size: tuple[int, int] | None = None
        self._refiner_context: ViduS3RefinerContext | None = None

    @classmethod
    def from_training_config(cls, config: Any) -> "ViduS3Pipeline":
        model_cfg = config.model
        params = getattr(model_cfg, "params", None)
        family_params = dict(getattr(params, "family_params", None) or {})
        inference_cfg = getattr(config, "inference", None)
        if inference_cfg is not None and "text_encoder_weight_quantization" not in family_params:
            te_quant = getattr(inference_cfg, "text_encoder_weight_quantization", None)
            if te_quant:
                family_params["text_encoder_weight_quantization"] = str(te_quant)
        dtype_name = str(getattr(model_cfg, "dtype", "bf16") or "bf16").strip().lower()
        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        return cls(
            model_path=str(getattr(model_cfg, "path", "") or ""),
            dtype=dtype_map.get(dtype_name, torch.bfloat16),
            variant=str(getattr(params, "variant", "vidu-s3-editing-pro") or "vidu-s3-editing-pro"),
            attention_backend=str(getattr(model_cfg, "attention_backend", "auto") or "auto"),
            strict_native_assets=bool(getattr(params, "strict_native_assets", True)),
            allow_distilled_training=bool(getattr(params, "allow_distilled_training", False)),
            vidu_s3_training_objective=str(
                getattr(params, "vidu_s3_training_objective", "euler_2step")
            ),
            family_params=family_params,
        )


    def _resolve_component_path(self, key: str, default_rel: str) -> Path:
        raw = self.options.get(key)
        if raw:
            return Path(str(raw)).expanduser()
        return Path(str(self.model_path)).expanduser() / default_rel

    def load_model(self) -> None:
        if self.transformer is not None:
            return
        backbone_dir = self._resolve_component_path("backbone_path", "editing-pro/backbone/quantized")
        stream_dir = (
            self._block_offload_dir
            if self._residency_strategy == "stream_disk" and self._block_offload_dir
            else None
        )
        self.transformer = load_vidu_s3_backbone(
            backbone_dir,
            gemm_backend=self.options.get("gemm_backend"),
            attention_backend=self.attention_backend,
            sink_frames=self.options.get("sink_frames"),
            cache_frames=self.options.get("cache_frames"),
            kv_cache_quantization=self.options.get("kv_cache_quantization"),
            stream_disk_dir=None if self._stream_disk_direct_shards else stream_dir,
            stream_disk_direct_shards=self._stream_disk_direct_shards,
            device="cpu",
            dtype=self.dtype,
        )
        self.transformer.gradient_checkpointing = self._gradient_checkpointing in {
            "on",
            "true",
            "standard",
        }
        if getattr(self, "_token_merge_policy", None) is not None:
            self.transformer._mirai_token_merge = self._token_merge_policy
        self._apply_pending_adapter()
        if self._fused_dit_policy is not None:
            self.configure_fused_dit_block(self._fused_dit_policy)

    def _apply_pending_adapter(self) -> None:
        if (
            self.transformer is None
            or self._pending_adapter_config is None
            or self._adapter_spec is not None
        ):
            return
        spec = inject_vidu_s3_qlora(self.transformer, **self._pending_adapter_config)
        self._adapter_spec = spec
        self._adapter_lineage = build_vidu_s3_adapter_lineage(
            self.transformer,
            spec,
            variant=self.variant,
        )
        if getattr(self, "_ladder_config", None) is not None:
            from mirai.core.moe.adaptation.ladder_side import attach_ladder
            cfg = self.transformer.config
            self._adapter_lineage["adapter"]["ladder_side"] = attach_ladder(
                self.transformer, self._ladder_config, cfg.num_layers, cfg.hidden_size)
            self.transformer._mirai_ladder_side.set_lora_scale(self._lora_scale)
        set_vidu_s3_lora_scale(self.transformer, self._lora_scale)
        set_vidu_s3_adapter_runtime(
            self.transformer,
            rank_dropout=self._rank_dropout,
            lora_parameter_dropout=self._lora_parameter_dropout,
        )

    def get_training_model(self) -> Any | None:
        return self.transformer

    def has_quantized_frozen_weights(self) -> bool:
        return str(self.options.get("gemm_backend", "w4a8")).strip().lower() != "bf16"

    def preserves_native_parameter_dtypes(self) -> bool:
        return True

    def validate_config(self, config: Any | None = None) -> list[str]:
        errors: list[str] = []
        objective = self.vidu_s3_training_objective
        if config is not None:
            params = getattr(getattr(config, "model", None), "params", None)
            objective = str(getattr(params, "vidu_s3_training_objective", objective))
        if objective not in {"euler_2step", "grid_velocity_1step", "causal_single_chunk"}:
            errors.append(
                "Vidu-S3 model.params.vidu_s3_training_objective must be "
                "'euler_2step', 'grid_velocity_1step' or 'causal_single_chunk'."
            )
        if (
            self.transformer is None
            and not str(self.model_path or "").strip()
            and not self.options.get("backbone_path")
        ):
            errors.append("Vidu-S3 requires a local model_path or family_params.backbone_path.")
        sink = self.options.get("sink_frames")
        cache = self.options.get("cache_frames")
        if sink is not None and cache is not None and int(sink) > int(cache):
            errors.append(
                f"Vidu-S3 requires sink_frames ({sink}) <= cache_frames ({cache})."
            )
        kv_quant = self.options.get("kv_cache_quantization")
        if kv_quant is not None and (
            isinstance(kv_quant, bool)
            or str(kv_quant).strip().lower() not in {"disabled", "int8", "int4"}
        ):
            errors.append(
                "Vidu-S3 family_params.kv_cache_quantization must be 'disabled', 'int8', or 'int4'."
            )
        return errors

    def get_adapter_target_presets(self) -> dict[str, list[str]]:
        return {key: list(value) for key, value in VIDU_S3_ADAPTER_PRESETS.items()}

    def get_model_extension_capabilities(self) -> ModelExtensionCapabilities:
        return ModelExtensionCapabilities(
            adapter_target_presets=True,
            adapter_runtime_controls=True,
            adapter_type_controls=True,
        )

    def set_adapter_type(self, adapter_type: str) -> None:
        if str(adapter_type) != "lora":
            raise ValueError("Vidu-S3 supports only LoRA adapters.")

    def set_adapter_config(self, config: Any) -> None:
        if str(getattr(config, "type", "lora")) != "lora":
            raise ValueError("Vidu-S3 supports LoRA adapters.")
        if (
            str(getattr(config, "timestep_rank_schedule", "none")).lower() != "none"
            or float(getattr(config, "timestep_band_min", 0.0)) != 0.0
            or float(getattr(config, "timestep_band_max", 1.0)) != 1.0
        ):
            raise ValueError(
                "Vidu-S3 does not support adapter timestep schedules or timestep bands."
            )
        raw_target_modules = getattr(config, "target_modules", None)
        explicit_targets = None
        if raw_target_modules is not None:
            if isinstance(raw_target_modules, str):
                raise ValueError("Vidu-S3 adapter target_modules must be a sequence.")
            explicit_targets = tuple(raw_target_modules)
        preset = str(getattr(config, "target_preset", "") or "").strip()
        if not preset:
            preset = "attention_and_dense"
        elif preset not in VIDU_S3_ADAPTER_PRESETS:
            raise ValueError(f"Unsupported Vidu-S3 LoRA target preset: {preset}.")
        init = str(getattr(config, "init", getattr(config, "lora_init", "kaiming")))
        candidate = {
            "rank": int(getattr(config, "rank", 8)),
            "alpha": float(getattr(config, "alpha", getattr(config, "rank", 8))),
            "target_preset": preset,
            "target_modules": explicit_targets,
            "train_router": bool(getattr(config, "train_router", False)),
            "init": init,
            "use_rslora": bool(getattr(config, "use_rslora", False)),
            "adapter_dtype": self.dtype,
        }
        if self._adapter_spec is not None:
            current = {
                "rank": self._adapter_spec.rank,
                "alpha": self._adapter_spec.alpha,
                "target_preset": self._adapter_spec.target_preset,
                "target_modules": self._adapter_spec.target_modules,
                "train_router": self._adapter_spec.train_router,
                "init": self._adapter_spec.init,
                "use_rslora": self._adapter_spec.use_rslora,
                "adapter_dtype": self._adapter_spec.adapter_dtype,
            }
            if current != candidate:
                raise ValueError(
                    "Vidu-S3 adapters are already configured with different targets or ranks."
                )
            return
        if self._pending_adapter_config is not None:
            if self._pending_adapter_config != candidate:
                raise ValueError(
                    "Vidu-S3 adapters are already configured with different targets or ranks."
                )
            return
        self._ladder_config = config if getattr(config, "ladder_side_enabled", False) else None
        self._pending_adapter_config = candidate
        if self.transformer is not None:
            self._apply_pending_adapter()

    def set_adapter_runtime(
        self,
        *,
        rank_dropout: float = 0.0,
        lora_parameter_dropout: float = 0.0,
    ) -> None:
        rank_value = float(rank_dropout)
        param_value = float(lora_parameter_dropout)
        if not 0.0 <= rank_value <= 1.0:
            raise ValueError("Vidu-S3 rank_dropout must be in [0, 1].")
        if not 0.0 <= param_value < 1.0:
            raise ValueError("Vidu-S3 lora_parameter_dropout must be in [0, 1).")
        self._rank_dropout = rank_value
        self._lora_parameter_dropout = param_value
        if self.transformer is None:
            return
        set_vidu_s3_adapter_runtime(
            self.transformer,
            rank_dropout=rank_value,
            lora_parameter_dropout=param_value,
        )

    def set_lora_scale(self, scale: float) -> None:
        self._lora_scale = float(scale)
        side = getattr(self.transformer, "_mirai_ladder_side", None)
        if side is not None:
            side.set_lora_scale(scale)
        if self.transformer is not None:
            set_vidu_s3_lora_scale(self.transformer, self._lora_scale)

    def get_lora_scale(self) -> float:
        return self._lora_scale

    def set_gradient_checkpointing(self, enabled: bool | str) -> None:
        if isinstance(enabled, bool):
            mode = "standard" if enabled else "off"
        else:
            mode = str(enabled).strip().lower()
        if mode not in {"off", "false", "on", "true", "standard"}:
            raise ValueError("Vidu-S3 gradient checkpointing supports off or standard.")
        self._gradient_checkpointing = mode
        if self.transformer is not None:
            self.transformer.gradient_checkpointing = mode in {"on", "true", "standard"}

    def forward(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if self.transformer is None:
            self.load_model()
        assert self.transformer is not None
        if (
            torch.is_grad_enabled()
            and self._block_swap_manager is not None
            and not bool(self.transformer.gradient_checkpointing)
        ):
            raise ValueError(
                "Vidu-S3 training with block swapping or disk streaming requires "
                "gradient checkpointing enabled."
            )
        training_keys = {"noisy_latents", "timesteps", "text_embeds", "vidu_s3_objective"}
        backbone_keys = {"hidden_states", "timestep", "caption_embeds"}
        if any(key in kwargs for key in backbone_keys) and not any(
            key in kwargs for key in training_keys
        ):
            return self.transformer(*args, **kwargs)
        if len(args) > 4:
            raise TypeError(
                "Vidu-S3 forward accepts at most four positional arguments "
                "(noisy_latents, timesteps, text_embeds, source_latents)."
            )
        remaining = list(args)
        if remaining:
            if "noisy_latents" in kwargs:
                raise TypeError("Vidu-S3 forward got multiple values for 'noisy_latents'.")
            noisy_latents = remaining.pop(0)
        elif "noisy_latents" in kwargs:
            noisy_latents = kwargs.pop("noisy_latents")
        else:
            raise TypeError("Vidu-S3 forward missing required argument 'noisy_latents'.")
        if remaining:
            if "timesteps" in kwargs:
                raise TypeError("Vidu-S3 forward got multiple values for 'timesteps'.")
            timesteps = remaining.pop(0)
        elif "timesteps" in kwargs:
            timesteps = kwargs.pop("timesteps")
        else:
            raise TypeError("Vidu-S3 forward missing required argument 'timesteps'.")
        if remaining:
            if "text_embeds" in kwargs:
                raise TypeError("Vidu-S3 forward got multiple values for 'text_embeds'.")
            text_embeds = remaining.pop(0)
        elif "text_embeds" in kwargs:
            text_embeds = kwargs.pop("text_embeds")
        else:
            raise TypeError("Vidu-S3 forward missing required argument 'text_embeds'.")
        if remaining:
            if "source_latents" in kwargs:
                raise TypeError("Vidu-S3 forward got multiple values for 'source_latents'.")
            source_latents = remaining.pop(0)
        else:
            source_latents = kwargs.pop("source_latents", None)
        references = kwargs.pop("reference_latents", None)
        counts = kwargs.pop("reference_counts", None)
        history = kwargs.pop("chunk_history", None)
        objective_mode = kwargs.pop("vidu_s3_objective", None)
        loss_mask = kwargs.pop("loss_mask", None)
        if kwargs:
            raise TypeError(f"Unexpected Vidu-S3 forward arguments: {sorted(kwargs)}")
        if objective_mode is not None and objective_mode not in {"euler_2step", "grid_velocity_1step", "causal_single_chunk"}:
            raise ValueError(
                "Vidu-S3 training objective must be 'euler_2step', 'grid_velocity_1step' or 'causal_single_chunk'."
            )
        caption = text_embeds
        if isinstance(caption, Mapping):
            if "caption" in caption:
                caption = caption["caption"]
            elif "t5" in caption:
                caption = caption["t5"]
            else:
                caption = next(iter(caption.values()))
        caption = torch.as_tensor(caption, device=noisy_latents.device)
        if caption.ndim == 2:
            caption = caption.unsqueeze(1) if caption.shape[0] == noisy_latents.shape[0] else caption.unsqueeze(0)
        if caption.ndim != 3:
            raise ValueError("Vidu-S3 caption embeddings must have shape [B, S, C].")
        caption = caption.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
        if source_latents is not None:
            source_latents = torch.as_tensor(source_latents, device=noisy_latents.device).to(
                device=noisy_latents.device,
                dtype=noisy_latents.dtype,
            )
        if self.transformer.config.kv_cache_quantization != "disabled":
            raise ValueError(
                "Vidu-S3 family_params.kv_cache_quantization is inference-only and must be "
                "'disabled' during training."
            )
        plan = self.video_mask(noisy_latents, self.transformer.config.patch_size, loss_mask)
        if plan is not None and objective_mode in {"euler_2step", "causal_single_chunk"}:
            raise ValueError("Vidu-S3 masking requires grid_velocity_1step")
        outputs = []
        for sel, refs in _reference_batches(references, counts, noisy_latents):
            source = None if source_latents is None else source_latents[sel]
            x = noisy_latents[sel]
            t = timesteps[sel] if isinstance(timesteps, torch.Tensor) and timesteps.ndim else timesteps
            if objective_mode == "euler_2step":
                result = self.transformer.forward_causal_euler(
                    x, caption[sel], source, reference_latents=refs,
                )
            elif objective_mode == "causal_single_chunk":
                prefix = None
                if history is not None:
                    clean, sources, seed = history
                    prefix = (clean[sel], sources[sel], seed + (sel.start or 0))
                result = self.transformer.forward_causal_single_chunk(
                    x, t, caption[sel], source, history=prefix, reference_latents=refs,
                )
            else:
                subplan = plan
                if plan is not None and sel.start is not None:
                    subplan = replace(plan, keep_indices=plan.keep_indices[sel])
                result = self.transformer(
                    x, t, caption[sel], source_latents=source, mask_plan=subplan, reference_latents=refs,
                )
            outputs.append(result)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def apply_noise(
        self,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        t = timesteps.to(device=clean_latents.device, dtype=torch.float32).view(
            -1, *([1] * (clean_latents.ndim - 1))
        )
        return ((1.0 - t) * clean_latents.float() + t * noise.float()).to(clean_latents.dtype)

    def compute_target(
        self,
        noise: torch.Tensor,
        clean_latents: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        del timesteps
        if self.vidu_s3_training_objective == "euler_2step":
            return clean_latents
        return (noise.float() - clean_latents.float()).to(clean_latents.dtype)

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        *,
        timestep_sampler: Any,
        noise_generator: Any,
        objective: Any,
        training: bool,
        conditioning: Any = None,
    ) -> Any:
        del timestep_sampler, objective, conditioning
        from mirai.core.training.strategies.base import TrainingInputs

        target_latents = batch["target_latents"] if "target_latents" in batch else batch["latents"]
        source_latents = batch["source_latents"] if "source_latents" in batch else target_latents
        caption = batch["text_embeds"]
        if isinstance(caption, Mapping):
            if "caption" in caption:
                caption = caption["caption"]
            elif "t5" in caption:
                caption = caption["t5"]
            else:
                caption = next(iter(caption.values()))
        caption = torch.as_tensor(caption, device=target_latents.device)
        if caption.ndim == 2:
            caption = caption.unsqueeze(1) if caption.shape[0] == target_latents.shape[0] else caption.unsqueeze(0)
        if caption.ndim != 3:
            raise ValueError("Vidu-S3 text_embeds must resolve to shape [B, S, C].")
        extra = {key: batch[key] for key in ("reference_latents", "reference_counts") if key in batch}
        loss_mask = batch.get("loss_mask")
        if self.vidu_s3_training_objective == "causal_single_chunk":
            if target_latents.ndim != 5 or not target_latents.shape[2] or source_latents.shape != target_latents.shape:
                raise ValueError("Expected matching nonempty [B, C, T, H, W] editing latents")
            frames = target_latents.shape[2]
            if training:
                index = int(torch.randint(frames, ()))
                seed = int(torch.randint(2**31, ()))
            else:
                index = self._eval_chunk_step % frames
                self._eval_chunk_step += 1
                seed = index
            active = slice(index, index + 1)
            loss_mask = _chunk_mask(loss_mask, target_latents, active)
            if index:
                extra["chunk_history"] = (target_latents[:, :, :index], source_latents[:, :, :index], seed)
            target_latents = target_latents[:, :, active]
            source_latents = source_latents[:, :, active]
        noise = noise_generator.sample(target_latents)
        batch_size = int(target_latents.shape[0])
        if self.vidu_s3_training_objective == "euler_2step":
            sigma = torch.ones((batch_size,), device=target_latents.device, dtype=torch.float32)
            noisy = noise
        else:
            if training:
                choices = torch.randint(0, 2, (batch_size,), device=target_latents.device)
                sigma = torch.where(choices == 0, 1.0, 0.75).to(torch.float32)
            else:
                start = self._eval_grid_step
                sigma = torch.tensor(
                    [1.0 if (start + index) % 2 == 0 else 0.75 for index in range(batch_size)],
                    device=target_latents.device,
                    dtype=torch.float32,
                )
                self._eval_grid_step = start + batch_size
            noisy = self.apply_noise(target_latents, noise, sigma)
        return TrainingInputs(
            noisy_latents=noisy,
            timestep=sigma,
            clean_latents=target_latents,
            noise=noise,
            text_embeds={"caption": caption},
            loss_mask=loss_mask,
            extra_forward_kwargs={
                **extra,
                "source_latents": source_latents,
                "vidu_s3_objective": self.vidu_s3_training_objective,
            },
        )

    def get_trainable_parameters(self) -> list[torch.nn.Parameter]:
        if self.transformer is None and self._pending_adapter_config is not None:
            self.load_model()
        if self.transformer is None:
            return []
        return [param for param in self.transformer.parameters() if param.requires_grad]

    def get_named_trainable_parameters(self) -> list[tuple[str, torch.nn.Parameter]]:
        if self.transformer is None and self._pending_adapter_config is not None:
            self.load_model()
        if self.transformer is None:
            return []
        return [
            (name, param)
            for name, param in self.transformer.named_parameters()
            if param.requires_grad
        ]

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        if self._adapter_spec is not None or self._pending_adapter_config is not None:
            if self.transformer is None:
                self.load_model()
            assert self.transformer is not None
            return extract_vidu_s3_adapter_state(
                self.transformer,
                lineage=self._adapter_lineage,
            )
        return {} if self.transformer is None else self.transformer.state_dict()

    def normalize_adapter_payload(
        self, payload: Mapping[str, Any], *, lora_format: str = "auto"
    ) -> dict[str, Any]:
        fmt = str(lora_format or "auto").strip().lower()
        if fmt not in {"auto", "peft"}:
            raise ValueError(
                f"Vidu-S3 native adapter payloads require lora_format='auto' or 'peft'; got {lora_format!r}."
            )
        nested = payload.get("adapter_state")
        if isinstance(nested, Mapping):
            return dict(nested)
        return dict(payload)

    def _configure_adapter_from_payload_if_unset(self, payload: Mapping[str, Any]) -> None:
        if self._adapter_spec is not None or self._pending_adapter_config is not None:
            return
        lineage = parse_vidu_s3_adapter_lineage(payload)
        adapter_meta = lineage.get("adapter")
        if not isinstance(adapter_meta, Mapping):
            raise ValueError("Invalid Vidu-S3 adapter lineage: missing adapter metadata.")
        if "ladder_side" in adapter_meta:
            from types import SimpleNamespace
            self._ladder_config = SimpleNamespace(**{
                "ladder_side_" + key: value for key, value in adapter_meta["ladder_side"].items()
            })
        dtype_lookup = {
            "torch.bfloat16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "torch.float16": torch.float16,
            "float16": torch.float16,
            "torch.float32": torch.float32,
            "float32": torch.float32,
        }
        raw_dtype = adapter_meta.get("adapter_dtype")
        if raw_dtype is None:
            adapter_dtype = None
        elif isinstance(raw_dtype, str) and raw_dtype in dtype_lookup:
            adapter_dtype = dtype_lookup[raw_dtype]
        else:
            raise ValueError(f"Unsupported Vidu-S3 adapter_dtype in lineage: {raw_dtype!r}.")
        preset = str(adapter_meta.get("target_preset", "") or "").strip()
        if preset not in VIDU_S3_ADAPTER_PRESETS:
            raise ValueError(f"Unsupported Vidu-S3 LoRA target preset in lineage: {preset!r}.")
        raw_targets = adapter_meta.get("target_modules")
        if raw_targets is None:
            explicit_targets = None
        elif isinstance(raw_targets, Sequence) and not isinstance(raw_targets, (str, bytes)):
            explicit_targets = tuple(str(item) for item in raw_targets)
        else:
            raise ValueError("Invalid Vidu-S3 adapter lineage: target_modules must be a sequence or null.")
        raw_rank = adapter_meta.get("rank")
        raw_alpha = adapter_meta.get("alpha")
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int) or raw_rank <= 0:
            raise ValueError(f"Invalid Vidu-S3 adapter rank in lineage: {raw_rank!r}.")
        if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
            raise ValueError(f"Invalid Vidu-S3 adapter alpha in lineage: {raw_alpha!r}.")
        candidate = {
            "rank": int(raw_rank),
            "alpha": float(raw_alpha),
            "target_preset": preset,
            "target_modules": explicit_targets,
            "train_router": bool(adapter_meta.get("train_router", False)),
            "init": str(adapter_meta.get("init", "kaiming")),
            "use_rslora": bool(adapter_meta.get("use_rslora", False)),
            "adapter_dtype": adapter_dtype,
        }
        if self.transformer is None:
            self.load_model()
        assert self.transformer is not None
        expected_backbone = compute_vidu_s3_backbone_lineage(
            self.transformer,
            variant=self.variant,
        )
        for key in (
            "schema_version",
            "family",
            "variant",
            "architecture",
            "structure_sha256",
            "checkpoint_fingerprint",
        ):
            actual_val = (
                normalize_vidu_s3_lineage_architecture(lineage.get(key))
                if key == "architecture"
                else lineage.get(key)
            )
            if actual_val != expected_backbone[key]:
                raise ValueError(f"Vidu-S3 adapter lineage mismatch: {key}")
        spec = inject_vidu_s3_qlora(self.transformer, **candidate)
        try:
            candidate_lineage = build_vidu_s3_adapter_lineage(
                self.transformer,
                spec,
                variant=self.variant,
                checkpoint_fingerprint=expected_backbone["checkpoint_fingerprint"],
            )
            state = validate_vidu_s3_adapter_payload(
                payload,
                expected_lineage=candidate_lineage,
            )
            validate_vidu_s3_adapter_tensors(self.transformer, state)
        except Exception:
            remove_vidu_s3_qlora(self.transformer)
            raise
        self._pending_adapter_config = candidate
        self._adapter_spec = spec
        self._adapter_lineage = candidate_lineage
        set_vidu_s3_lora_scale(self.transformer, self._lora_scale)
        set_vidu_s3_adapter_runtime(
            self.transformer,
            rank_dropout=self._rank_dropout,
            lora_parameter_dropout=self._lora_parameter_dropout,
        )

    def validate_adapter_payload(self, payload: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        if self._adapter_spec is None and self._pending_adapter_config is None:
            self._configure_adapter_from_payload_if_unset(payload)
        if self._adapter_spec is None and self._pending_adapter_config is not None:
            self.load_model()
        if self._adapter_spec is None or self._adapter_lineage is None:
            raise ValueError("Vidu-S3 adapters are not configured.")
        state = validate_vidu_s3_adapter_payload(
            payload,
            expected_lineage=self._adapter_lineage,
        )
        assert self.transformer is not None
        validate_vidu_s3_adapter_tensors(self.transformer, state)
        return state

    def load_adapter_state(self, state: Mapping[str, Any]) -> None:
        if self._adapter_spec is None and self._pending_adapter_config is None:
            self._configure_adapter_from_payload_if_unset(state)
        if self._adapter_spec is None and self._pending_adapter_config is not None:
            self.load_model()
        if self._adapter_spec is None or self._adapter_lineage is None:
            raise ValueError("Vidu-S3 adapters are not configured.")
        if self.transformer is None:
            self.load_model()
        assert self.transformer is not None
        load_vidu_s3_adapter_state(
            self.transformer,
            state,
            expected_lineage=self._adapter_lineage,
        )

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True) -> Any:
        if self._adapter_spec is not None or self._pending_adapter_config is not None:
            del strict
            return self.load_adapter_state(state_dict)
        if self.transformer is None:
            self.load_model()
        assert self.transformer is not None
        return self.transformer.load_state_dict(state_dict, strict=strict)

    def has_native_inference(self) -> bool:
        return True

    def get_video_latent_layout(self) -> VideoLatentLayout:
        cfg = self.transformer.config if self.transformer is not None else ViduS3BackboneConfig()
        return VideoLatentLayout(
            latent_channels=int(cfg.latent_channels),
            temporal_downsample=VIDU_S3_TEMPORAL_STRIDE,
            spatial_downsample=VIDU_S3_SPATIAL_STRIDE,
            frame_count_modulus=VIDU_S3_TEMPORAL_STRIDE,
            frame_count_remainder=1,
            request_spatial_multiple=VIDU_S3_SPATIAL_STRIDE * int(cfg.patch_size[1]),
            native_output_fps=float(self.options.get("fps", VIDU_S3_FPS)),
        )

    def get_synthetic_batch_spec(self) -> SyntheticBatchSpec:
        cfg = self.transformer.config if self.transformer is not None else ViduS3BackboneConfig()
        return SyntheticBatchSpec(
            latent_channels=int(cfg.latent_channels),
            text_embed_width=int(cfg.caption_dim),
        )

    def get_sparse_moe_capabilities(self):
        from mirai.core.moe.routing.contracts import SparseMoECapabilities

        cfg = self.transformer.config if self.transformer is not None else ViduS3BackboneConfig()
        return SparseMoECapabilities(
            is_sparse_moe=True,
            architecture="multimodal_dit",
            routing="token_choice",
            routing_granularity="token",
            num_routed_experts=int(cfg.num_experts),
            num_activated_experts=int(cfg.top_k),
        )

    def get_memory_feature_capabilities(self) -> MemoryFeatureCapabilities:
        return MemoryFeatureCapabilities(
            block_swap=True,
            weight_residency_strategy=True,
            runtime_offload_flush=True,
            stream_disk_direct_shards=True,
        )

    def get_compilation_regions(self):
        from mirai.core.training.runtime.compilation import CompilationRegion

        return [
            CompilationRegion(name=f"transformer.vidu_blocks.{index}", owner=block)
            for index, block in self.get_block_swap_units()
        ]

    def get_block_swap_units(self) -> list[tuple[int, Any]]:
        if self.transformer is None:
            return []
        return list(enumerate(self.transformer.vidu_blocks))

    def _clear_block_swap_hooks(self) -> None:
        for handle in self._block_swap_hooks:
            handle.remove()
        self._block_swap_hooks.clear()
        if self._block_swap_manager is not None:
            release_fn = getattr(self._block_swap_manager, "release_device", None)
            if callable(release_fn):
                release_fn()
            self._block_swap_manager = None

    def set_weight_residency_strategy(
        self,
        *,
        strategy: str,
        blocks_to_swap: int,
        mode: str = "async",
        block_swap_backward: bool = False,
        offload_dir: str | None = None,
        block_residency_planner: str = "uniform",
        block_swap_prefetch_depth: int = 1,
        block_residency_priority: str = "index",
        block_swap_transfer_strategy: str = "per_tensor",
        execution_mode: Any = WeightResidencyExecutionMode.INFERENCE,
        stream_disk_direct_shards: bool = False,
    ) -> None:
        resolved = str(strategy).strip().lower()
        if resolved not in {"disabled", "block_swap", "stream_disk"}:
            raise ValueError(
                f"Vidu-S3 weight residency supports 'disabled', 'block_swap', or 'stream_disk'; got {strategy!r}."
            )
        if int(blocks_to_swap) < 0:
            raise ValueError("Vidu-S3 blocks_to_swap must be nonnegative.")
        if stream_disk_direct_shards and resolved != "stream_disk":
            raise ValueError("Vidu-S3 stream_disk_direct_shards=true requires strategy='stream_disk'.")
        if resolved == "stream_disk" and not stream_disk_direct_shards and not offload_dir:
            raise ValueError("Vidu-S3 stream_disk requires an explicit offload_dir.")
        self._residency_strategy = resolved
        self._stream_disk_direct_shards = stream_disk_direct_shards
        self._blocks_to_swap = int(blocks_to_swap)
        self._block_swap_mode = str(mode or "async")
        self._block_swap_backward = bool(block_swap_backward)
        self._block_offload_dir = None if offload_dir is None else str(offload_dir)
        self._block_residency_planner = str(block_residency_planner or "uniform")
        self._block_swap_prefetch_depth = int(block_swap_prefetch_depth)
        self._block_residency_priority = str(block_residency_priority or "index")
        self._block_swap_transfer_strategy = str(block_swap_transfer_strategy or "per_tensor")

    def place_offloaded_modules(self, *, device: Any, strategy: str) -> None:
        if self.transformer is None:
            self.load_model()
        if self.transformer is None:
            return
        target_device = torch.device(device)
        self._last_device = target_device
        self._clear_block_swap_hooks()
        resolved = str(strategy or self._residency_strategy).strip().lower()
        units = self.get_block_swap_units()
        effective_blocks_to_swap = (
            len(units)
            if resolved == "stream_disk" and self._blocks_to_swap == 0
            else self._blocks_to_swap
        )
        if resolved == "disabled" or effective_blocks_to_swap <= 0 or not units:
            self.transformer.to(device=target_device)
            return

        disk_dir = self._block_offload_dir if resolved == "stream_disk" else None
        manager = BlockSwapManager(
            total_blocks=len(units),
            blocks_to_swap=min(effective_blocks_to_swap, len(units)),
            mode=self._block_swap_mode,
            block_swap_backward=True,
            block_residency_planner=self._block_residency_planner,
            block_swap_prefetch_depth=self._block_swap_prefetch_depth,
            block_residency_priority=self._block_residency_priority,
            block_swap_transfer_strategy=self._block_swap_transfer_strategy,
            disk_offload_dir=None if self._stream_disk_direct_shards else disk_dir,
            stream_disk_direct_shards=self._stream_disk_direct_shards,
        )
        routed = None
        if manager.uses_intra_block_split:
            strategy_name = manager.snapshot()["block_swap_transfer_strategy"]
            if target_device.type != "cuda":
                raise ValueError(f"{strategy_name} block swap requires CUDA.")
            routed = {
                index: RoutedSwapRegion(block.x_mlp.experts, block.x_mlp)
                for index, block in units
                if hasattr(block, "x_mlp") and hasattr(block.x_mlp, "experts")
            }
            manager.estimate_device_residency_reservations(units, routed_units=routed)
        excluded = (
            [region.weights for region in routed.values()]
            if manager.uses_routed_experts and routed is not None
            else [unit for _, unit in units]
        )
        move_trainable_tensors(self.transformer, device=target_device)
        move_tensors_outside_modules(
            self.transformer, excluded_modules=excluded, device=target_device
        )
        manager.bind(units, device=target_device, routed_units=routed)
        for idx, block in units:
            self._block_swap_hooks.append(
                block.register_forward_pre_hook(
                    lambda _mod, _inputs, block_idx=idx, mgr=manager: mgr.before_block(block_idx)
                )
            )
            self._block_swap_hooks.append(
                block.register_forward_hook(
                    lambda _mod, _inputs, _out, block_idx=idx, mgr=manager: mgr.after_block(block_idx)
                )
            )
        self._block_swap_manager = manager

    def flush_runtime_offloads(self) -> None:
        if self._block_swap_manager is not None:
            self._block_swap_manager.finish_backward()

    def finish_backward_offloads(self) -> None:
        self.flush_runtime_offloads()

    def get_block_swap_state(self) -> dict[str, Any]:
        enabled = self._block_swap_manager is not None or (
            self._residency_strategy not in {"", "disabled", "none", "off"}
            and self._blocks_to_swap > 0
        )
        state: dict[str, Any] = {
            "enabled": enabled,
            "strategy": self._residency_strategy,
            "weight_residency_strategy": self._residency_strategy,
            "blocks_to_swap": self._blocks_to_swap,
            "mode": self._block_swap_mode,
            "block_swap_backward": self._block_swap_backward,
            "block_residency_planner": self._block_residency_planner,
            "block_swap_prefetch_depth": self._block_swap_prefetch_depth,
            "block_residency_priority": self._block_residency_priority,
            "block_swap_transfer_strategy": self._block_swap_transfer_strategy,
            "active": self._block_swap_manager is not None,
            "disk_offload_dir": self._block_offload_dir,
        }
        if self._block_swap_manager is not None:
            state.update(self._block_swap_manager.snapshot())
        if self._stream_disk_direct_shards:
            state["stream_disk_direct_shards"] = True
        return state

    def release_base_transformer(self) -> None:
        """Move base transformer off GPU while preserving any stashed ViduS3RefinerContext."""
        self.flush_runtime_offloads()
        self._clear_block_swap_hooks()
        if self.transformer is not None:
            self.transformer.to(device="cpu")
        self._base_released = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def restore_base_transformer(self, device: Any | None = None) -> None:
        """Restore base transformer placement after refinement or staged conditioning."""
        self._base_released = False
        if self.transformer is None:
            return
        target = torch.device(device) if device is not None else self._last_device
        if target is None:
            return
        self.place_offloaded_modules(device=target, strategy=self._residency_strategy)

    def set_text_encoder_weight_quantization(self, quantization: str) -> None:
        resolved = str(quantization or "none").strip().lower()
        if resolved not in {"none", "nf4", "int8"}:
            raise ValueError(
                f"Vidu-S3 text_encoder_weight_quantization must be 'none', 'nf4', or 'int8'; got {quantization!r}."
            )
        self.options["text_encoder_weight_quantization"] = resolved
        self.assets.text_quantization = resolved

    def load_text_encoder(self, *, device: str = "cpu") -> None:
        self.assets.load_text_encoder(device=device)

    def encode_prompt(self, prompt: str, *, device: str = "cpu") -> torch.Tensor:
        return self.assets.encode_prompt(prompt, device=device)

    def encode_conditioned_prompt_pair(
        self,
        prompt: str,
        negative_prompt: str,
        *,
        prepared: PreparedInferenceConditioning,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the positive prompt and skip empty negative prompts (distilled CFG=1.0)."""
        _ = prepared
        pos = self.encode_prompt(prompt, device=device)
        if str(negative_prompt or "").strip():
            neg = self.encode_prompt(negative_prompt, device=device)
        else:
            neg = pos.new_zeros((pos.shape[0], 1, pos.shape[-1]))
        return pos, neg

    def offload_text_encoder(self) -> None:
        self.assets.offload_text_encoder()

    def load_vae(self, *, device: str = "cpu") -> None:
        self.assets.load_lightvae_decoder(device=device)

    def offload_vae(self) -> None:
        self.assets.offload_vae()

    def take_refiner_context(self) -> ViduS3RefinerContext | None:
        ctx = self._refiner_context
        self._refiner_context = None
        return ctx

    def discard_refiner_context(self) -> None:
        self._refiner_context = None

    def _normalize_media_tensor(
        self,
        media: Any,
        *,
        is_video: bool,
        height: int,
        width: int,
        frame_count: int,
    ) -> torch.Tensor:
        if isinstance(media, torch.Tensor):
            tensor = media.float()
            if is_video:
                if tensor.ndim == 4:
                    # Accept [T, 3, H, W] or [3, T, H, W]
                    if tensor.shape[1] == 3:
                        tensor = tensor.permute(1, 0, 2, 3).unsqueeze(0)
                    elif tensor.shape[0] == 3:
                        tensor = tensor.unsqueeze(0)
                if tensor.ndim != 5:
                    raise ValueError(f"Expected 5D source video tensor, got {tuple(tensor.shape)}.")
            else:
                if tensor.ndim == 3:
                    tensor = tensor.unsqueeze(0)
                if tensor.ndim == 4:
                    tensor = tensor.unsqueeze(2)
                if tensor.ndim != 5:
                    raise ValueError(f"Expected 4D/5D reference image tensor, got {tuple(tensor.shape)}.")
            if float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0:
                tensor = tensor * 2.0 - 1.0
            return tensor

        # Load media from filesystem path when a string or Path is provided.
        path = Path(str(media)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Vidu-S3 media asset does not exist: {path}")
        if is_video:
            import av
            import numpy as np

            frames: list[torch.Tensor] = []
            with av.open(str(path)) as container:
                for frame in container.decode(video=0):
                    arr = frame.to_ndarray(format="rgb24")
                    frames.append(torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1))
                    if len(frames) >= frame_count:
                        break
            if not frames:
                raise ValueError(f"Input video at {path} yielded zero frames.")
            stacked = torch.stack(frames, dim=1).unsqueeze(0).float() / 127.5 - 1.0
            return torch.nn.functional.interpolate(
                stacked, size=(stacked.shape[2], height, width), mode="trilinear", align_corners=False
            )
        from PIL import Image
        import numpy as np

        with Image.open(path) as img:
            rgb = img.convert("RGB").resize((width, height))
            arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)

    def prepare_inference_conditioning(
        self,
        request: InferenceConditioningRequest,
        *,
        device: str = "cpu",
        generator: torch.Generator | None = None,
    ) -> PreparedInferenceConditioning:
        if request.task != VIDEO_TO_VIDEO:
            raise ValueError(
                f"Vidu-S3 Editing-Pro supports only task='{VIDEO_TO_VIDEO}'; got {request.task!r}."
            )
        if float(request.denoising_strength) != 1.0:
            raise ValueError(
                f"Vidu-S3 Editing-Pro requires denoising_strength=1.0; got {request.denoising_strength}."
            )
        refs = tuple(getattr(request, "reference_images", ()) or ())
        if len(refs) > 2:
            raise ValueError(f"Vidu-S3 Editing-Pro accepts at most 2 reference_images; got {len(refs)}.")

        encoder = self.assets.load_video_encoder(device=device)
        try:
            source_video = self._normalize_media_tensor(
                request.input_video,
                is_video=True,
                height=int(request.height),
                width=int(request.width),
                frame_count=int(request.frame_count),
            )
            source_latent, expected_frames = encoder.encode_video(source_video, pad_to_min_frames=True)
            ref_latents: list[torch.Tensor] = []
            for ref_item in refs:
                ref_tensor = self._normalize_media_tensor(
                    ref_item,
                    is_video=False,
                    height=int(request.height),
                    width=int(request.width),
                    frame_count=1,
                )
                ref_latents.append(encoder.encode_reference_image(ref_tensor).cpu())
        finally:
            if self._base_released or self._residency_strategy != "disabled":
                self.assets.offload_video_encoder()

        self._last_expected_frames = int(expected_frames)
        self._last_output_size = (int(request.height), int(request.width))
        return PreparedInferenceConditioning(
            task=request.task,
            source_latent=source_latent.cpu(),
            denoising_strength=1.0,
            forward_media={
                "reference_latents": tuple(ref_latents),
                "expected_frames": int(expected_frames),
                "height": int(request.height),
                "width": int(request.width),
            },
        )

    @torch.no_grad()
    def sample_native_conditioned_media(
        self,
        *,
        request: InferenceConditioningRequest,
        prepared: PreparedInferenceConditioning,
        noise: torch.Tensor | None = None,
        context: torch.Tensor,
        context_null: torch.Tensor | None = None,
        denoise_steps: int = 2,
        guidance_scale: float = 1.0,
        generator: torch.Generator | None = None,
        solver_name: str = "euler",
        cfg_mode: str = "sequential",
        seed: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if float(request.denoising_strength) != 1.0:
            raise ValueError(
                f"Vidu-S3 Editing-Pro requires denoising_strength=1.0; got {request.denoising_strength}."
            )
        if float(guidance_scale) != 1.0:
            raise ValueError(
                f"Vidu-S3 Editing-Pro is distilled for cfg_scale=1.0; got {guidance_scale}."
            )
        if str(solver_name or "euler").strip().lower() != "euler":
            raise ValueError(
                f"Vidu-S3 Editing-Pro requires solver_name='euler'; got {solver_name!r}."
            )
        if int(denoise_steps) != 2:
            raise ValueError(
                f"Vidu-S3 Editing-Pro uses a fixed 2-step causal Euler grid (1.0 -> 0.75 -> 0.0); got denoise_steps={denoise_steps}."
            )
        target_device = self._last_device
        if target_device is None:
            if generator is not None:
                target_device = generator.device
            elif isinstance(context, torch.Tensor):
                target_device = context.device
            else:
                target_device = torch.device("cpu")
        if self.transformer is None or self._last_device is None:
            self.place_offloaded_modules(device=target_device, strategy=self._residency_strategy)
        assert self.transformer is not None
        if prepared.source_latent is None:
            raise ValueError("Vidu-S3 Editing-Pro requires prepared source_latent from input_video.")

        device = self._last_device or target_device
        source_latents = prepared.source_latent.to(device=device, dtype=self.dtype)
        ref_latents: Sequence[torch.Tensor] = tuple(
            ref.to(device=device, dtype=self.dtype)
            for ref in prepared.forward_media.get("reference_latents", ())
        )
        caption_embeds = context.to(device=device, dtype=self.dtype)

        latents = self.transformer.generate_editing_chunks(
            source_latents,
            ref_latents,
            caption_embeds,
            generator=generator,
            timesteps=(1.0, 0.75, 0.0),
        )
        self.flush_runtime_offloads()

        expected_frames = int(prepared.forward_media.get("expected_frames", request.frame_count))
        height = int(prepared.forward_media.get("height", request.height))
        width = int(prepared.forward_media.get("width", request.width))
        self._last_expected_frames = expected_frames
        self._last_output_size = (height, width)
        self._refiner_context = ViduS3RefinerContext(
            low_res_latents=latents.detach().cpu(),
            expected_frames=expected_frames,
            height=height,
            width=width,
            seed=int(seed),
        )
        return latents

    def validate_refinement_request(
        self,
        request: dict[str, Any],
        *,
        frames: int,
        height: int,
        width: int,
    ) -> dict[str, Any]:
        resolved = dict(request or {})
        steps = resolved.get("steps")
        if steps is not None and int(steps) != 1:
            raise ValueError(f"Vidu-S3 Editing Refiner supports only 1 step; got steps={steps}.")
        cfg_val = resolved.get("cfg_scale")
        if cfg_val is not None and float(cfg_val) != 1.0:
            raise ValueError(f"Vidu-S3 Editing Refiner requires cfg_scale=1.0; got {cfg_val}.")
        t_refine = float(resolved.get("t_thresh", 0.5) if resolved.get("t_thresh") is not None else 0.5)
        if not 0.0 < t_refine <= 1.0:
            raise ValueError(f"Vidu-S3 refiner t_thresh must be in (0, 1]; got {t_refine}.")
        target_height = int(resolved.get("height") or (int(height) * 2))
        target_width = int(resolved.get("width") or (int(width) * 2))
        return {
            "steps": 1,
            "cfg_scale": 1.0,
            "t_thresh": t_refine,
            "height": target_height,
            "width": target_width,
            "frames": int(frames),
        }

    def _load_refiner(self, device: str | torch.device) -> ViduS3EditingRefiner:
        if self._refiner is None:
            refiner_dir = self._resolve_component_path("refiner_path", "refiner/editing/quantized")
            self._refiner = load_vidu_s3_refiner(
                refiner_dir,
                gemm_backend=self.options.get("refiner_gemm_backend"),
                attention_backend=self.attention_backend,
                device=device,
                dtype=self.dtype,
            )
        else:
            self._refiner.to(device=device)
        return self._refiner

    @torch.no_grad()
    def refine_inference_latent(
        self,
        *,
        base_latent: Any,
        request: dict[str, Any],
        prompt: str = "",
        negative_prompt: str = "",
        seed: int = 0,
        device: str = "cpu",
        dtype: Any | None = None,
        conditioning: Any | None = None,
    ) -> torch.Tensor:
        """Execute base -> refine -> base lifecycle, restoring base placement even on failure."""
        target_device = torch.device(device)
        previous_device = self._last_device or target_device
        ctx = self.take_refiner_context()
        lr_latents = ctx.low_res_latents if ctx is not None else base_latent
        resolved_seed = int(seed)
        t_refine = float(request.get("t_thresh", 0.5))

        try:
            self.release_base_transformer()
            refiner = self._load_refiner(target_device)
            refined = refiner.refine_latents(
                lr_latents.to(device=target_device),
                seed=resolved_seed,
                t_refine=t_refine,
            )
            if ctx is not None:
                self._last_expected_frames = ctx.expected_frames
                self._last_output_size = (
                    int(request.get("height") or (ctx.height * 2)),
                    int(request.get("width") or (ctx.width * 2)),
                )
            return refined
        finally:
            if self._refiner is not None:
                self._refiner.to(device="cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.restore_base_transformer(previous_device)

    @torch.no_grad()
    def decode_latents_native(self, latents: list[Any]) -> torch.Tensor:
        if not latents:
            raise ValueError("decode_latents_native requires at least one latent tensor.")
        latent = latents[0]
        if latent.ndim == 4:
            latent = latent.unsqueeze(0)
        decoder = self.assets.load_lightvae_decoder(device=latent.device)
        target_h = self._last_output_size[0] if self._last_output_size is not None else None
        target_w = self._last_output_size[1] if self._last_output_size is not None else None
        video = decoder.decode(
            latent,
            expected_frames=self._last_expected_frames,
            target_height=target_h,
            target_width=target_w,
        )
        # Return [T, 3, H, W] in [0, 1] on CPU per NativeVideoPipeline contract.
        return ((video[0] + 1.0) * 0.5).clamp(0.0, 1.0).permute(1, 0, 2, 3).contiguous().cpu()


class ViduS3ModelFamilyProvider(ModelFamilyProvider):
    """Vidu-S3 Editing-Pro and Refiner with operation-specific training support."""

    def supports_token_masking(self, cfg=None):
        return cfg is None or (self.is_trainable_config(cfg) and cfg.model.params.vidu_s3_training_objective == "grid_velocity_1step")

    def __init__(self) -> None:
        super().__init__(
            model_type="vidu-s3",
            native=True,
            sparse_moe=True,
            strict_native_assets_by_default=True,
            native_cache_encoding=True,
            config_defaults_name="vidu_s3",
            pipeline_type=ViduS3Pipeline, ladder_side_tuning=True,
            batched_cfg_inference=False,
            inference_tasks=(VIDEO_TO_VIDEO,),
            supports_training=False,
            max_reference_images=2,
        )

    def is_trainable_config(self, cfg: Any | None = None) -> bool:
        return bool(
            getattr(
                getattr(getattr(cfg, "model", None), "params", None),
                "allow_distilled_training",
                False,
            )
        )

    def supports_native_cache_encoding(self, cfg=None) -> bool:
        return cfg is None or self.is_trainable_config(cfg)

    def build_native_cache_encoder(self, config):
        from .cache import ViduS3NativeCacheEncoder

        return ViduS3NativeCacheEncoder(config)

    def generation_defaults(self) -> FamilyGenerationDefaults:
        return FamilyGenerationDefaults(
            negative_prompt=None,
            steps=2,
            cfg_scale=1.0,
            scheduler="euler",
            width=832,
            height=480,
            frames=9,
        )

    def validate_family_params(self, params: Mapping[str, Any]) -> list[str]:
        errors: list[str] = []
        unknown = set(params) - VIDU_S3_ALLOWED_FAMILY_PARAMS
        if unknown:
            errors.append(f"Unknown Vidu-S3 family parameters: {', '.join(sorted(unknown))}.")
        if "gemm_backend" in params and (
            isinstance(params["gemm_backend"], bool)
            or str(params["gemm_backend"]).strip().lower() not in {"w4a8", "bf16", "nvfp4"}
        ):
            errors.append("Vidu-S3 family_params.gemm_backend must be 'w4a8', 'bf16', or 'nvfp4'.")
        if "kv_cache_quantization" in params and (
            isinstance(params["kv_cache_quantization"], bool)
            or str(params["kv_cache_quantization"]).strip().lower() not in {"disabled", "int8", "int4"}
        ):
            errors.append(
                "Vidu-S3 family_params.kv_cache_quantization must be 'disabled', 'int8', or 'int4'."
            )
        if "refiner_gemm_backend" in params and str(params["refiner_gemm_backend"]).lower() not in {"int8", "bf16"}:
            errors.append("Vidu-S3 family_params.refiner_gemm_backend must be 'int8' or 'bf16'.")
        if "text_encoder_weight_quantization" in params:
            q = str(params["text_encoder_weight_quantization"]).lower()
            if q not in {"none", "nf4", "int8"}:
                errors.append("Vidu-S3 text_encoder_weight_quantization must be 'none', 'nf4', or 'int8'.")
        for key in ("sink_frames", "cache_frames"):
            if key in params and (isinstance(params[key], bool) or int(params[key]) < 0):
                errors.append(f"Vidu-S3 family_params.{key} must be a nonnegative integer.")
        if (
            "sink_frames" in params
            and "cache_frames" in params
            and not isinstance(params["sink_frames"], bool)
            and not isinstance(params["cache_frames"], bool)
            and int(params["sink_frames"]) > int(params["cache_frames"])
        ):
            errors.append("Vidu-S3 family_params.sink_frames must be <= family_params.cache_frames.")
        if "fps" in params and (isinstance(params["fps"], bool) or float(params["fps"]) <= 0):
            errors.append("Vidu-S3 family_params.fps must be positive.")
        return errors

    def validate_runtime_compatibility(
        self,
        cfg: Any,
        *,
        entrypoint: str | None = None,
    ) -> list[str]:
        errors = list(super().validate_runtime_compatibility(cfg, entrypoint=entrypoint))
        inference = getattr(cfg, "inference", None)
        training_entrypoint = (
            entrypoint is not None
            and entrypoint not in {"infer", "inference", "eval-generate"}
        )
        exempt_inference_checks = self.is_trainable_config(cfg) and training_entrypoint
        if exempt_inference_checks:
            task_error = (
                f"Model family '{self.model_type}' does not support inference.task="
            )
            errors = [error for error in errors if not error.startswith(task_error)]
            memory = getattr(cfg, "memory", None)
            training = getattr(cfg, "training", None)
            residency_strategy = str(
                getattr(memory, "weight_residency_strategy", "disabled") or "disabled"
            ).strip().lower()
            blocks_to_swap = int(getattr(training, "blocks_to_swap", 0) or 0)
            swapped_training = (
                residency_strategy == "stream_disk"
                or (residency_strategy == "block_swap" and blocks_to_swap > 0)
            )
            raw_ckpt = getattr(training, "gradient_checkpointing", False)
            ckpt_enabled = (
                raw_ckpt
                if isinstance(raw_ckpt, bool)
                else str(raw_ckpt or "").strip().lower() in {"on", "true", "standard"}
            )
            if swapped_training and not ckpt_enabled:
                errors.append(
                    f"Vidu-S3 training with memory.weight_residency_strategy='{residency_strategy}' "
                    "requires training.gradient_checkpointing enabled so evicted W4A8/router blocks "
                    "do not remain pinned in autograd."
                )
            family_params = getattr(getattr(getattr(cfg, "model", None), "params", None), "family_params", None) or {}
            raw_kv_quant = family_params.get("kv_cache_quantization")
            if raw_kv_quant is None:
                backbone_raw = family_params.get("backbone_path")
                model_path_raw = getattr(getattr(cfg, "model", None), "path", None)
                ckpt_dir = (
                    Path(str(backbone_raw)).expanduser()
                    if backbone_raw
                    else (
                        Path(str(model_path_raw)).expanduser() / "editing-pro/backbone/quantized"
                        if model_path_raw
                        else None
                    )
                )
                if ckpt_dir is not None and (ckpt_dir / "config.json").is_file():
                    try:
                        ckpt_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
                        if isinstance(ckpt_cfg, Mapping):
                            raw_kv_quant = ckpt_cfg.get("kv_cache_quantization")
                    except (OSError, json.JSONDecodeError):
                        pass
            kv_quant = str(raw_kv_quant or "disabled").strip().lower()
            if kv_quant != "disabled":
                errors.append(
                    "Vidu-S3 family_params.kv_cache_quantization is inference-only and must be "
                    "'disabled' during training."
                )
        if inference is not None and not exempt_inference_checks:
            task = str(getattr(inference, "task", VIDEO_TO_VIDEO) or VIDEO_TO_VIDEO).strip().lower()
            if task not in {VIDEO_TO_VIDEO, "v2v"}:
                errors.append(
                    f"Vidu-S3 Editing-Pro supports only inference.task='video_to_video'; got {task!r}."
                )
            strength = float(getattr(inference, "denoising_strength", 1.0))
            if strength != 1.0:
                errors.append(
                    f"Vidu-S3 Editing-Pro requires inference.denoising_strength=1.0; got {strength}."
                )
            refs = getattr(inference, "reference_images", ()) or ()
            if len(refs) > self.max_reference_images:
                errors.append(
                    f"Vidu-S3 Editing-Pro accepts at most {self.max_reference_images} reference_images; got {len(refs)}."
                )
        return errors


register_model_family_provider("vidu-s3", ViduS3ModelFamilyProvider())
