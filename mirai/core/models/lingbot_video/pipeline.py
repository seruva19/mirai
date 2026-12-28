"""Native LingBot-Video MoE denoiser pipeline."""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from mirai.core.models.block_sparse_video_attention import SparseVideoAttentionTrainPolicy

from mirai.config.schema import MemoryConfig, ModelConfig, TrainingConfig
from mirai.core.models.base import MemoryFeatureCapabilities
from mirai.core.models.base import ModelExtensionCapabilities
from mirai.core.models.flow import (
    apply_rectified_flow_noise,
    clamp_timesteps,
    rectified_flow_target,
    shifted_sigma,
)
from mirai.core.models.flow_shift import DynamicFlowShiftPolicy
from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights import CompressedWeightReport
from mirai.core.models.compressed_weights import combine_compressed_weights_reports
from mirai.core.models.compressed_weights import get_compressed_weights_packed_state_quant_formats
from mirai.core.models.compressed_weights import load_compressed_weights_packed_state_file
from mirai.core.models.compressed_weights import NF4_BLOCKSIZE
from mirai.core.models.compressed_weights import normalize_compressed_weights_strategy
from mirai.core.models.compressed_weights import normalize_quant_format
from mirai.core.models.compressed_weights import prepare_compressed_weights_modules_from_manifest
from mirai.core.models.compressed_weights import quantize_compressed_weights_modules
from mirai.core.models.compressed_weights import apply_structured_2_4_experts
from mirai.core.models.compressed_weights.execution.mixed_precision import (
    MixedPrecisionGroupedExperts,
)
from mirai.core.models.compressed_weights.quantization.learned_rotation import (
    validate_learned_rotation_selection,
)
from mirai.core.moe.calibration.precision import ExpertPrecisionPlan
from mirai.core.moe.calibration.precision import TensorPrecisionPlan
from mirai.core.moe.calibration.precision import load_precision_plan
from mirai.core.moe.calibration.router_repair import router_tensor_fingerprint
from mirai.core.moe.calibration.esft import ESFTCalibrationTarget
from mirai.core.models.compressed_weights import read_compressed_weights_packed_state_manifest
from mirai.core.models.compressed_weights import prepare_compressed_weights_modules_for_checkpoint_load
from mirai.core.models.compressed_weights.execution.expert_device_cache import (
    ExpertDeviceCache,
)
from mirai.core.models.compressed_weights.factorization.prototype_projection import (
    CompressedExpertProjectionSource,
)
from mirai.core.models.lingbot_video.checkpoints import LingBotVideoCheckpointReport
from mirai.core.models.lingbot_video.checkpoints import load_lingbot_transformer_checkpoint
from mirai.core.models.lingbot_video.checkpoints import load_lingbot_transformer_config
from mirai.core.models.lingbot_video.checkpoints import resolve_lingbot_transformer_dir
from mirai.core.models.lingbot_video.checkpoints import discover_lingbot_transformer_checkpoint_keys
from mirai.core.models.lingbot_video.cache import LingBotVideoNativeCacheEncoder
from mirai.core.models.lingbot_video.dispersive_loss import (
    configure_lingbot_dispersive_loss,
)
from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference
from mirai.core.models.lingbot_video.expert_specialization import clear_checkpoint_auxiliary_terms
from mirai.core.models.lingbot_video.expert_specialization import build_lingbot_router_specialization_runtime
from mirai.core.models.lingbot_video.expert_specialization import expert_orthogonality_auxiliary_losses as _orthogonality_losses
from mirai.core.models.lingbot_video.intermediate_specialization import (
    build_lingbot_intermediate_specialization_runtime,
    clear_checkpoint_intermediate_terms,
)
from mirai.core.models.lingbot_video.router_runtime import _clear_router_runtime_state
from mirai.core.models.lingbot_video.router_runtime import _collect_router_auxiliary_terms
from mirai.core.models.lingbot_video.router_runtime import _joint_cache_auxiliary_terms
from mirai.core.models.lingbot_video.router_runtime import (
    _expert_choice_coverage_metrics,
)
from mirai.core.models.lingbot_video.router_runtime import _build_phi_balance_runtime
from mirai.core.models.lingbot_video.router_runtime import (
    _build_balance_gradient_probe,
)
from mirai.core.models.lingbot_video.router_runtime import _build_expert_orthogonality_runtime
from mirai.core.models.lingbot_video.router_runtime import _phi_balance_auxiliary_terms
from mirai.core.models.lingbot_video.router_runtime import _router_assignment_counts
from mirai.core.models.lingbot_video.router_runtime import _routing_stats
from mirai.core.models.lingbot_video.router_runtime import _router_similarity_terms
from mirai.core.models.lingbot_video.router_runtime import _spatiotemporal_routing_terms
from mirai.core.models.lingbot_video.router_runtime import _install_expert_output_observer
from mirai.core.models.lingbot_video.router_runtime import _weighted_router_auxiliary_losses
from mirai.core.models.lingbot_video.routing_health import collect_lingbot_routing_health
from mirai.core.models.lingbot_video.preemptive_monitoring import (
    collect_lingbot_attention_monitoring,
)
from mirai.core.moe.monitoring.preemptive import PreemptiveAttentionMonitor
from mirai.core.models.lingbot_video.route_extensions import bind_lingbot_route_extensions
from mirai.core.models.lingbot_video.route_extensions import (
    configure_lingbot_diversity_routing,
    configure_lingbot_expert_dropout,
    configure_lingbot_prototypical_routing,
    configure_lingbot_router_temperature,
    configure_lingbot_selective_sinkhorn,
    configure_lingbot_sharp_moe,
)
from mirai.core.models.lingbot_video.router_stage import bind_lingbot_router_stage_policy
from mirai.core.models.lingbot_video.router_stage import configure_lingbot_router_stage_policy
from mirai.core.models.lingbot_video.router_distillation import bind_lingbot_router_distillation
from mirai.core.models.lingbot_video.router_distillation import collect_lingbot_router_distillation_terms
from mirai.core.models.lingbot_video.router_distillation import configure_lingbot_router_distillation
from mirai.core.models.lingbot_video.simbal import bind_lingbot_simbal
from mirai.core.models.lingbot_video.simbal import configure_lingbot_simbal
from mirai.core.models.lingbot_video.domain_specialization import configure_lingbot_domain_expert_specialization
from mirai.core.models.adapters.expert_tensor_lora import install_expert_tensor_lora_executor
from mirai.core.models.adapters.lora import LoRAApplicationReport
from mirai.core.models.adapters.lora import apply_lora_to_expert_tensors
from mirai.core.models.adapters.lora import apply_lora_to_linear_modules
from mirai.core.models.adapters.lora import collect_lora_expert_target_names
from mirai.core.models.adapters.lora import collect_lora_linear_target_names
from mirai.core.models.adapters.lora import iter_lora_modules
from mirai.core.models.adapters.lora import iter_lora_expert_tensor_modules
from mirai.core.models.adapters.lora import load_lora_state_dict
from mirai.core.models.adapters.lora import lora_state_dict
from mirai.core.models.adapters.lora import collect_lora_adapter_modules
from mirai.core.models.adapters.lora import enable_expert_lora_condensers
from mirai.core.models.adapters.lora import set_lora_rank_dropout
from mirai.core.models.adapters.lora import set_lora_parameter_dropout
from mirai.core.models.adapters.lora import set_lora_rank_schedule_scale
from mirai.core.models.adapters.lora import set_lora_scale
from mirai.core.models.adapters.lora import set_lora_timestep_rank_masks
from mirai.core.models.adapters.lora import set_lora_tc_gate
from mirai.core.models.adapters.lora_allocation import LoRAAllocationPolicy
from mirai.core.models.adapters.lora_adaptive_rank import AdaptiveRankPlanLineageHost
from mirai.core.models.adapters.lora_adaptive_rank import resolve_adaptive_rank_plan
from mirai.core.models.adapters.lora_initialization import initializer_requires_quantization_error
from mirai.core.models.adapters.lora_initialization import validate_lora_initializer
from mirai.core.models.adapters.sparse_delta import (
    SparseDeltaLinear,
    apply_sparse_delta_to_linear_modules,
)
from mirai.core.models.adapters.lora_fa import apply_lora_fa
from mirai.core.models.adapters.timestep_axis import TimestepAdapterPolicy
from mirai.core.models.adapters.timestep_axis import per_sample_rank_mask
from mirai.core.models.adapters.tc_lora import TimestepGateHypernet
from mirai.core.models.adapters.tc_lora import gate_summary
from mirai.core.models.moe_dit_common import as_latent_tensor
from mirai.core.models.native_video import NativeVideoPipeline, VideoLatentLayout
from mirai.core.models.providers import (
    FamilyGenerationDefaults,
    ModelFamilyProvider,
    get_model_family_provider,
    register_model_family_provider,
)
from mirai.core.models.providers import NativeCacheEncoderConfig
from mirai.core.moe.routing.contracts import SparseMoECapabilities
from mirai.core.moe.routing.adjugate_experts import (
    ADJUGATE_EXPERT_STATE_PREFIX,
    AdjugateExpertPool,
    AdjugateExpertTopology,
    export_adjugate_expert_state,
    load_adjugate_expert_state,
)
from mirai.core.moe.routing.decoupled import (
    DECOUPLED_ROUTING_STATE_PREFIX,
    DecoupledRouterConditioner,
    export_decoupled_routing_state,
    load_decoupled_routing_state,
)
from mirai.core.moe.routing.chain_of_experts import (
    CHAIN_OF_EXPERTS_STATE_PREFIX,
    ChainOfExpertsExtension,
    ChainOfExpertsSpec,
    chain_of_experts_metrics,
    export_chain_of_experts_state,
    load_chain_of_experts_state,
)
from mirai.core.moe.routing.expert_choice import resolve_capacity_schedule
from mirai.core.moe.routing.layer_policy import LayerRouterPolicy
from mirai.core.moe.routing.progressive_sparsification import (
    ProgressiveSparsificationPolicy,
)
from mirai.core.moe.routing.timestep_capacity import (
    TimestepExpertChoiceCapacityPolicy,
)
from mirai.core.moe.routing.lightweight_experts import (
    LIGHTWEIGHT_EXPERT_STATE_PREFIX,
    LightweightExpertPool,
    export_lightweight_expert_state,
    load_lightweight_expert_state,
)
from mirai.core.moe.routing.routers import route_expert_choice_logits
from mirai.core.moe.monitoring.summary import (
    active_assignment_counts,
    summarize_timestep_counts,
    summarize_routing_stats,
)
from mirai.core.moe.artifacts.manifest import DEFAULT_DOWNLOAD_MANIFEST
from mirai.core.moe.runtime.specs import ExpertTensorSpec
from mirai.core.moe.runtime.specs import ExpertMLPExecutionSpec
from mirai.core.moe.runtime.specs import ExpertProjectionRole
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.core.models.lingbot_video.routed_moe import LingBotRoutedTritonBackend
from mirai.core.moe.runtime.specs import normalize_expert_weight_access_policy
from mirai.core.training.runtime.compilation import (
    CompilationRegion,
    TokenBucketPlan,
)
from mirai.core.training.residency.activation_offload import (
    ActivationOffloadRegion,
)
from mirai.core.moe.adaptation.balance import normalize_moe_balance_mode
from mirai.core.moe.adaptation.balance import resolve_moe_balance_weights
from mirai.core.moe.adaptation.balance_schedule import (
    AuxiliaryBalanceLossSchedule,
)
from mirai.core.moe.adaptation.global_balance import GlobalBatchLoadAccumulator
from mirai.core.moe.adaptation.global_balance import dispatch_counts
from mirai.core.moe.adaptation.global_balance import normalize_moe_balance_scope
from mirai.core.moe.calibration.projection import PrototypeCalibrationTarget
from mirai.core.moe.calibration.pruning import (
    DietCalibrationTarget,
    ExpertPruningCalibrationTarget,
)
from mirai.core.moe.calibration.flexmoe import FlexMoECalibrationTarget
from mirai.core.moe.calibration.router_repair import RouterRepairTarget
from mirai.core.moe.calibration.router_repair import (
    apply_router_repair_artifact,
)
from mirai.core.moe.calibration.router_repair import (
    load_router_repair_artifact,
)
from mirai.core.models.compressed_weights import packed_artifact_fingerprint
from mirai.core.moe.storage.upcycling import validate_drop_upcycling_selection
from mirai.core.moe.monitoring.agreement import RoutingSelectionTarget
from mirai.core.moe.monitoring.gradient_ratio import BalanceGradientProbe
from mirai.core.moe.storage.physical_weights import validate_physical_weight_provider_selection
from mirai.core.moe.calibration.quantization import QuantizationCalibrationTarget
from mirai.core.moe.calibration.router_quantization import (
    RouterLinearCalibrationBatch,
)
from mirai.core.moe.calibration.router_quantization import (
    RouterQuantizationCalibrationTarget,
)
from mirai.core.moe.calibration.router_quantization import (
    apply_router_quantization_calibration,
)
from mirai.core.moe.calibration.router_quantization import (
    load_router_quantization_calibration,
)
from mirai.core.moe.calibration.whitening import ExpertWhiteningCalibrationTarget
from mirai.core.moe.calibration.imatrix import ExpertImportanceCalibrationTarget
from mirai.core.training.optim.router_fp32_master import RouterFp32Master
from mirai.core.moe.adaptation.dataset_routing import DatasetRoutingBatch
from mirai.core.moe.adaptation.dataset_routing import DatasetRoutingPolicy
from mirai.core.moe.adaptation.domain_specialization import (
    DomainExpertSpecializationController,
)
from mirai.core.moe.adaptation.diversity import DiversityAwareRoutingController
from mirai.core.moe.adaptation.dropout import ExpertDropoutController
from mirai.core.moe.adaptation.simbal import SimBalController
from mirai.core.moe.adaptation.temperature import RouterTemperatureController
from mirai.core.moe.routing.dynamic_topk import BudgetedDynamicTopK
from mirai.core.moe.routing.selective_sinkhorn import SelectiveSinkhornController
from mirai.core.moe.routing.prototypical import (
    PROTOTYPICAL_ROUTING_STATE_PREFIX,
    PrototypicalRouterExtension,
    PrototypicalRoutingSpec,
    collect_prototypical_routing_losses,
    export_prototypical_routing_state,
    load_prototypical_routing_state,
    prototypical_routing_diagnostics,
)
from mirai.core.moe.routing.saliency import (
    SHARP_MOE_STATE_PREFIX,
    SaliencyHarnessingRouter,
    SharpMoESpec,
    export_sharp_moe_state,
    load_sharp_moe_state,
)
from mirai.core.moe.routing.depth import MixtureOfDepthsSpec
from mirai.core.models.lingbot_video.depth_extensions import (
    configure_lingbot_depth_policy,
    mixture_of_depths_diagnostics,
)
from mirai.core.moe.adaptation.stage_schedule import RouterStageScheduleController
from mirai.core.moe.adaptation.distillation import RouterDistillationController
from mirai.core.moe.runtime.specs import validate_expert_tensor_specs
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.moe.runtime.expert_transfer_profile import (
    load_expert_transfer_profile,
    validate_expert_transfer_profile_identity,
)
from mirai.core.moe.runtime.token_chunking import MoETokenChunkPolicy
from mirai.core.training.policies.dispersive_loss import DispersiveLossController
from mirai.core.moe.adaptation import phi_balance as phi_balance_state
from mirai.core.moe.routing.subset import RouterSubsetPolicy
from mirai.core.moe.monitoring.health import (
    CompositeRoutedOutputObserver,
    DeadlockTracker,
    ExpertOutputNormCanary,
    combine_weight_scale_metrics,
    fp32_routing_flip_rate,
    load_max_violation,
)
from mirai.core.moe.monitoring.agreement import SelectionMarginProbe
from mirai.core.moe.monitoring.drift import RouterLogitReferenceTracker
from mirai.core.moe.monitoring.drift import load_router_drift_checkpoint_state
from mirai.core.moe.monitoring.drift import router_drift_checkpoint_state
from mirai.core.moe.adaptation.router_training import RouterAdapterBinding
from mirai.core.moe.adaptation.router_training import RouterTrainingPolicy
from mirai.core.moe.artifacts.verification import verify_downloaded_snapshot
from mirai.core.training.residency.block_swap import BlockSwapManager, RoutedSwapRegion
from mirai.core.training.residency.device_placement import WeightResidencyExecutionMode
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.residency_plan import block_scores_from_router_loads
from mirai.core.training.residency.tensor_residency import cast_trainable_tensors
from mirai.core.training.residency.tensor_residency import move_trainable_tensors
from mirai.core.training.residency.tensor_residency import move_tensors_outside_modules
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoMLP
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoRuntimeOptions,
    LingBotVideoSparseMoeBlock,
    set_lingbot_video_runtime_options,
)
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoTransformer3DModel

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)


LINGBOT_EXPERT_MLP_EXECUTION_SPEC = ExpertMLPExecutionSpec(
    projections=(
        ExpertProjectionRole("gate", "w1"),
        ExpertProjectionRole("up", "w3"),
        ExpertProjectionRole("down", "w2"),
    ),
    activation="silu",
    combiner="gated_product",
)


@dataclass(frozen=True)
class LingBotRefinerResidencyRequest:
    """Inference block-residency policy reused by the separate refiner DiT."""

    enabled: bool
    blocks_to_swap: int
    mode: str
    block_residency_planner: str
    block_swap_prefetch_depth: int
    block_residency_priority: str
    block_swap_transfer_strategy: str
    offload_dir: str | None


VALID_VARIANTS = {
    "scratch",
    "tiny-video",
    "lingbot-video-moe-30b-a3b",
    "lingbot-video-moe-dmd-30b-a3b",
}
SCRATCH_VARIANTS = {"scratch", "tiny-video"}
SUPPORTED_STRATEGIES = {
    "text_to_video",
    "image_to_video",
    "hybrid_conditioning",
    "multi_task_video",
}
LORA_TARGET_PRESETS = {
    "attn_only": [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out",
    ],
    "shared_mlp_only": [
        "ffn.shared_experts.gate_proj",
        "ffn.shared_experts.up_proj",
        "ffn.shared_experts.down_proj",
        "ffn.gate_proj",
        "ffn.up_proj",
        "ffn.down_proj",
    ],
    "attn_shared_mlp": [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out",
        "ffn.shared_experts.gate_proj",
        "ffn.shared_experts.up_proj",
        "ffn.shared_experts.down_proj",
        "ffn.gate_proj",
        "ffn.up_proj",
        "ffn.down_proj",
    ],
    "routed_experts_only": [
        "ffn.experts.w1",
        "ffn.experts.w2",
        "ffn.experts.w3",
    ],
    "attn_routed_experts": [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out",
        "ffn.experts.w1",
        "ffn.experts.w2",
        "ffn.experts.w3",
    ],
    "attn_router_routed_experts": [
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out",
        "ffn.router.weight",
        "ffn.experts.w1",
        "ffn.experts.w2",
        "ffn.experts.w3",
    ],
    "all_linear": ["*"],
}


def _head_axes_dims(hidden_size: int, heads: int) -> tuple[int, int, int]:
    head_dim = int(hidden_size) // int(heads)
    if head_dim < 6:
        raise ValueError("LingBot-Video head_dim must be at least 6.")
    first = max(2, (head_dim // 4) // 2 * 2)
    second = max(2, (head_dim // 4) // 2 * 2)
    third = head_dim - first - second
    if third <= 0 or third % 2:
        first = 2
        second = 2
        third = head_dim - 4
    if third <= 0 or third % 2:
        raise ValueError("LingBot-Video head_dim must be decomposable into even RoPE axes.")
    return (first, second, third)


def _tuple_int(value: Any, *, length: int) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        items = tuple(int(v) for v in value)
    else:
        items = (int(value),)
    if len(items) == length:
        return items
    if len(items) == 1 and length == 3:
        return (1, items[0], items[0])
    raise ValueError(f"Expected {length} values, got {items}.")


def _parse_resolution_pair(value: Any) -> tuple[int, int] | None:
    text = str(value or "").strip().lower()
    if not text or text == "smallest_bucket" or "x" not in text:
        return None
    left, right = text.split("x", 1)
    return int(left.strip()), int(right.strip())


def _parse_dataset_bucket_resolution(value: Any) -> tuple[int, int]:
    text = str(value or "").strip().lower()
    if "x" not in text:
        raise ValueError(f"expected 'HxW', got '{value}'.")
    left, right = text.split("x", 1)
    return int(left.strip()), int(right.strip())


def _append_layout_request_error(
    errors: list[str],
    *,
    layout: VideoLatentLayout,
    field: str,
    frame_count: int,
    height: int,
    width: int,
) -> None:
    try:
        layout.validate_request(
            frame_count=frame_count,
            height=height,
            width=width,
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(
            f"{field} is incompatible with LingBot-Video latent layout: {exc}"
        )


def _as_lingbot_latents(
    value: Any,
    config: dict[str, Any],
    *,
    label: str,
    dtype: Any | None = None,
    device: Any | None = None,
) -> Any:
    if torch is None:  # pragma: no cover
        raise RuntimeError("LingBot-Video requires torch.")
    if torch.is_tensor(value):
        tensor = value
        if dtype is not None or device is not None:
            tensor = tensor.to(
                dtype=dtype if dtype is not None else tensor.dtype,
                device=device if device is not None else tensor.device,
            )
    else:
        tensor = torch.tensor(value, dtype=dtype or torch.float32, device=device)
    if tensor.ndim != 5:
        raise ValueError(
            f"LingBot-Video {label} must be cached video latents shaped "
            f"[B,C,T,H,W]; got shape {tuple(tensor.shape)}."
        )
    batch, channels, frames, height, width = [int(v) for v in tensor.shape]
    expected_channels = int(config["in_channels"])
    if batch <= 0 or frames <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            f"LingBot-Video {label} must have positive B,T,H,W dimensions; "
            f"got shape {tuple(tensor.shape)}."
        )
    if channels != expected_channels:
        raise ValueError(
            f"LingBot-Video {label} has {channels} latent channels, but the "
            f"transformer is configured for {expected_channels}."
        )
    patch_t, patch_h, patch_w = _tuple_int(config.get("patch_size", (1, 2, 2)), length=3)
    if frames % patch_t != 0 or height % patch_h != 0 or width % patch_w != 0:
        raise ValueError(
            f"LingBot-Video {label} shape {tuple(tensor.shape)} is incompatible "
            f"with patch_size={(patch_t, patch_h, patch_w)}; T,H,W must be divisible "
            "by the corresponding patch axes."
        )
    return tensor


def _tiny_config(params: Any) -> dict[str, Any]:
    hidden = int(params.hidden_size)
    heads = int(params.attention_heads)
    return {
        "patch_size": (1, int(params.patch_size), int(params.patch_size)),
        "in_channels": int(params.latent_channels),
        "out_channels": int(params.latent_channels),
        "hidden_size": hidden,
        "num_attention_heads": heads,
        "depth": int(params.num_layers),
        "intermediate_size": hidden * 4,
        "text_dim": hidden,
        "freq_dim": max(8, hidden),
        "axes_dims": _head_axes_dims(hidden, heads),
        "num_experts": int(params.num_experts),
        "num_experts_per_tok": int(params.experts_per_token),
        "moe_intermediate_size": max(4, hidden * 2),
        "decoder_sparse_step": 1,
        "n_shared_experts": int(params.shared_experts),
        "score_func": "sigmoid",
        "norm_topk_prob": True,
        "n_group": None,
        "topk_group": None,
        "routed_scaling_factor": 1.0,
    }


def _transformer_config(model_config: ModelConfig) -> dict[str, Any]:
    subfolder = str(getattr(model_config.params, "denoiser_subfolder", "transformer") or "transformer")
    transformer_dir = resolve_lingbot_transformer_dir(
        model_config.path,
        subfolder=subfolder,
    )
    if transformer_dir is not None:
        config = load_lingbot_transformer_config(model_config.path, subfolder=subfolder)
    elif str(model_config.params.variant).strip().lower() in SCRATCH_VARIANTS:
        config = _tiny_config(model_config.params)
    else:
        raise FileNotFoundError(
            "LingBot-Video requires native transformer assets under model.path; "
            f"no {subfolder}/config.json or transformer directory was found at "
            f"{model_config.path!r}."
        )
    for key in ("patch_size", "axes_dims", "axes_lens", "mlp_only_layers"):
        if key in config:
            expected = 3 if key in {"patch_size", "axes_dims", "axes_lens"} else len(config[key])
            config[key] = _tuple_int(config[key], length=expected)
    return config


def _text_embeddings(text_embeds: dict[str, Any], *, batch: int, text_dim: int, like: Any) -> Any:
    value = text_embeds.get("lingbot")
    if value is None:
        value = text_embeds.get("t5")
    if torch is None:  # pragma: no cover
        raise RuntimeError("LingBot-Video requires torch.")
    if value is None:
        return torch.zeros((batch, 1, text_dim), device=like.device, dtype=like.dtype)
    tensor = as_latent_tensor(value, dtype=like.dtype, device=like.device)
    if tensor.ndim > 3:
        tensor = tensor.reshape(tensor.shape[0], -1)
    if tensor.ndim == 1:
        tensor = tensor.reshape(batch, 1, 1)
    elif tensor.ndim == 2:
        tensor = tensor.unsqueeze(1)
    if tensor.shape[0] != batch:
        tensor = tensor.reshape(1, -1, tensor.shape[-1]).expand(batch, -1, -1)
    if tensor.shape[-1] == text_dim:
        return tensor
    scalar = tensor.reshape(batch, -1).mean(dim=1, keepdim=True).unsqueeze(-1)
    return scalar.expand(batch, 1, text_dim).contiguous()


def _text_attention_mask(text_embeds: dict[str, Any], *, batch: int, like: Any) -> Any:
    value = text_embeds.get("text_mask")
    if value is None:
        value = text_embeds.get("attention_mask")
    if value is None:
        return None
    if torch is None:  # pragma: no cover
        raise RuntimeError("LingBot-Video requires torch.")
    if torch.is_tensor(value):
        mask = value.to(device=like.device, dtype=torch.bool)
    else:
        mask = torch.tensor(value, device=like.device, dtype=torch.bool)
    if mask.ndim > 2:
        mask = mask.reshape(mask.shape[0], -1)
    if mask.ndim == 1:
        mask = mask.reshape(1, -1)
    if mask.shape[0] != batch:
        mask = mask.reshape(1, -1).expand(batch, -1)
    return mask.contiguous()


def _trim_encoder_states_to_prefix_mask(
    encoder_hidden_states: Any,
    encoder_attention_mask: Any,
) -> tuple[Any, Any]:
    if encoder_attention_mask is None:
        return encoder_hidden_states, None
    lengths = encoder_attention_mask.long().sum(dim=1)
    seq_len = int(encoder_attention_mask.shape[1])
    positions = torch.arange(seq_len, device=encoder_attention_mask.device).reshape(1, seq_len)
    expected = positions < lengths.reshape(-1, 1)
    if not torch.equal(encoder_attention_mask.bool(), expected):
        raise ValueError(
            "LingBot-Video text_mask must use prefix padding: all valid tokens "
            "must precede padded tokens."
        )
    max_len = max(1, int(lengths.max().detach().cpu().item()))
    return (
        encoder_hidden_states[:, :max_len, :].contiguous(),
        encoder_attention_mask[:, :max_len].contiguous(),
    )


def _initialize_scratch_weights(module: nn.Module) -> None:
    norm_weight_ids = {
        id(weight)
        for child in module.modules()
        if (
            isinstance(child, nn.LayerNorm)
            or type(child).__name__.endswith("RMSNorm")
        )
        for weight in (getattr(child, "weight", None),)
        if isinstance(weight, nn.Parameter)
    }
    for name, param in module.named_parameters():
        if "scale_shift_table" in name:
            nn.init.zeros_(param)
        elif id(param) in norm_weight_ids:
            nn.init.ones_(param)
        elif param.ndim >= 2:
            nn.init.xavier_uniform_(param)
        else:
            nn.init.zeros_(param)


def _replace_child_module(root: nn.Module, module_name: str, replacement: nn.Module) -> None:
    parent_name, child_name = module_name.rsplit(".", 1) if "." in module_name else ("", module_name)
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child_name, replacement)


def _shape_of_expert_tensor(module: nn.Module, tensor_name: str) -> tuple[int, ...]:
    shape_provider = getattr(module, "expert_weight_shape", None)
    if callable(shape_provider):
        return tuple(int(dim) for dim in shape_provider(tensor_name))
    buffer_name = f"{tensor_name}_int8"
    if hasattr(module, buffer_name):
        return tuple(int(dim) for dim in getattr(module, buffer_name).shape)
    tensor = getattr(module, tensor_name)
    return tuple(int(dim) for dim in tensor.shape)


def _dtype_of_expert_tensor(module: nn.Module, tensor_name: str) -> str:
    buffer_name = f"{tensor_name}_int8"
    if hasattr(module, buffer_name):
        return str(getattr(module, buffer_name).dtype)
    if isinstance(module, CompressedGroupedExperts) and module.has_packed_weight(tensor_name):
        return str(torch.int8)
    return str(getattr(module, tensor_name).dtype)


def _is_lingbot_grouped_experts(module: nn.Module) -> bool:
    return bool(getattr(module, "mirai_expert_tensor_host", False))


def _expert_access_from_policy(policy: MoEOptimizationPolicy) -> str:
    access = normalize_expert_weight_access_policy(policy.expert_weight_access)
    if access in {"auto", "disabled"}:
        return "full_dequant"
    return access


def _build_router_quantization_targets(
    training_model: nn.Module,
) -> dict[str, RouterQuantizationCalibrationTarget]:
    """Expose family tensor semantics through the generic calibration contract."""
    targets: dict[str, RouterQuantizationCalibrationTarget] = {}
    for module_name, module in training_model.named_modules():
        if not isinstance(module, LingBotVideoSparseMoeBlock):
            continue
        router = module.router
        name = f"{module_name}.router" if module_name else "router"

        def _read_weight(*, _router=router):
            weight = _router._parameters.get("weight")
            if weight is None:
                raise RuntimeError(
                    "Router quantization calibration requires floating-point "
                    "source weights."
                )
            return weight

        def _capture_batch(
            args: tuple[Any, ...],
            kwargs: Mapping[str, Any],
            *,
            _router=router,
        ) -> RouterLinearCalibrationBatch:
            hidden_states = (
                kwargs.get("hidden_states")
                if "hidden_states" in kwargs
                else (args[0] if args else None)
            )
            if hidden_states is None:
                raise ValueError("Sparse-MoE calibration call has no hidden states.")
            additive = None
            features = hidden_states
            if (
                _router._expert_choice_extension is not None
                and _router.decoupled_routing is not None
            ):
                router_input = (
                    kwargs.get("router_input")
                    if "router_input" in kwargs
                    else (args[2] if len(args) > 2 else None)
                )
                timestep_input = (
                    kwargs.get("timestep_router_input")
                    if "timestep_router_input" in kwargs
                    else (args[3] if len(args) > 3 else None)
                )
                if router_input is None or timestep_input is None:
                    raise ValueError(
                        "Decoupled routing calibration requires content and "
                        "timestep router inputs."
                    )
                features = router_input
                expanded_timestep = timestep_input.expand_as(router_input)
                conditioner = _router.decoupled_routing
                additive = (
                    F.linear(
                        expanded_timestep.float(),
                        conditioner.timestep_projection.float(),
                    )
                    * float(conditioner.timestep_weight)
                )
            return RouterLinearCalibrationBatch(
                features=features.reshape(-1, features.shape[-1]),
                additive_logits=(
                    None
                    if additive is None
                    else additive.reshape(-1, additive.shape[-1])
                ),
            )

        def _install_scale(scale: Any, *, _router=router) -> None:
            _router.enable_int8_weight(calibrated_scale=scale)

        targets[name] = RouterQuantizationCalibrationTarget(
            name=name,
            observation_module=module,
            num_experts=int(router.num_experts),
            input_features=int(router.weight.shape[1]),
            top_k=int(router.top_k),
            read_weight=_read_weight,
            capture_batch=_capture_batch,
            install_int8_scale=_install_scale,
        ).validate()
    if not targets:
        raise ValueError(
            "LingBot router quantization calibration found no sparse-MoE routers."
        )
    return dict(sorted(targets.items()))


# The released LingBot negative prompt is a family-owned data asset, kept beside
# the family runtime so the provider is the single place it is read from.
LINGBOT_DEFAULT_NEGATIVE_PROMPT_PATH = (
    Path(__file__).resolve().parent / "default_negative_prompt.json"
)
_LINGBOT_DEFAULT_NEGATIVE_PROMPT: str | None = None


def lingbot_default_negative_prompt() -> str:
    """Read the released LingBot negative prompt once and cache the text."""
    global _LINGBOT_DEFAULT_NEGATIVE_PROMPT
    if _LINGBOT_DEFAULT_NEGATIVE_PROMPT is None:
        _LINGBOT_DEFAULT_NEGATIVE_PROMPT = LINGBOT_DEFAULT_NEGATIVE_PROMPT_PATH.read_text(
            encoding="utf-8"
        ).strip()
    return _LINGBOT_DEFAULT_NEGATIVE_PROMPT


# Released LingBot generation profile. The Euler reference trajectory is
# --scheduler euler --steps 40 at the same guidance scale.
LINGBOT_GENERATION_DEFAULT_STEPS = 25
LINGBOT_GENERATION_DEFAULT_CFG_SCALE = 3.0
LINGBOT_GENERATION_DEFAULT_SCHEDULER = "unipc"


class LingBotVideoModelFamilyProvider(ModelFamilyProvider):
    def __init__(self, model_type: str) -> None:
        super().__init__(
            model_type=model_type,
            native=True,
            sparse_moe=True,
            strict_native_assets_by_default=True,
            native_cache_encoding=True,
            dora_supported=True,
            dataset_routing_policy=True,
            diversity_routing_policy=True,
            expert_dropout_policy=True,
            router_temperature_policy=True,
            layer_router_policy=True,
            esea_schedule=True,
            progressive_sparsification=True,
            chain_of_experts=True,
            dispersive_loss_policy=True,
            simbal_policy=True,
            selective_sinkhorn_policy=True,
            prototypical_routing_policy=True,
            sharp_moe_policy=True,
            mixture_of_depths_policy=True,
            preemptive_monitoring=True,
            balance_loss_schedule=True,
            grouped_adjugate_experts=True,
            balance_gradient_ratio_telemetry=True,
            router_stage_schedule=True,
            router_distillation=True,
            domain_expert_specialization=True,
            esft_expert_selection=True,
            expert_pruning_calibration=True,
            flexmoe_calibration=True,
            prototype_calibration=True,
            moe_quantization_calibration=True,
            router_quantization_calibration=True,
            expert_whitening_calibration=True,
            expert_precision_calibration=True,
            expert_input_scale=True,
            routing_mode_agreement_evidence=True,
            post_compression_router_repair=True,
            theseus_qad=True,
            config_defaults_name="lingbot_video",
            release_supported=True,
            release_eligible=True,
            inference_prompt_rewriters=("lingbot_json",),
            batched_cfg_inference=True,
            inference_tasks=(
                "text_to_video",
                "text_to_image",
                "image_to_video",
                "video_to_video",
            ),
            dataset_caption_formats=("raw", "lingbot_json"),
            expert_mlp_execution_spec=LINGBOT_EXPERT_MLP_EXECUTION_SPEC,
        )

    def supports_esft_expert_selection(self, cfg: TrainingConfig | None = None) -> bool:
        return cfg is None or str(cfg.adapter.type).strip().lower() == "selected_expert"

    def adapter_disable_is_exact(self, cfg=None):
        adapter = getattr(cfg, "adapter", None)
        return bool(adapter is not None and adapter.type == "lora"
                    and adapter.target_preset == "attn_only" and not adapter.train_router
                    and not adapter.use_dora and not adapter.perft_e_enabled
                    and not adapter.ladder_side_enabled and not adapter.condenser_rank
                    and adapter.timestep_rank_schedule == "none"
                    and not getattr(adapter, "target_modules", None))

    def offline_flow_shift(self, cfg: TrainingConfig) -> float:
        if cfg.model.params.flow_shift_mode != "constant":
            raise ValueError("Offline replay requires a constant flow shift")
        return float(cfg.model.params.flow_shift)

    def supports_feature_tap(self, cfg=None):
        return True

    def supports_token_masking(self, cfg: TrainingConfig | None = None) -> bool:
        _ = cfg
        return True

    def build_theseus_qad_teacher(self, pipeline: Any, *, max_bytes: int) -> Any:
        from mirai.core.models.lingbot_video.theseus_qad import LingBotTheseusTeacher

        return LingBotTheseusTeacher(pipeline, max_bytes=max_bytes)

    def generation_defaults(self) -> FamilyGenerationDefaults:
        return FamilyGenerationDefaults(
            negative_prompt=lingbot_default_negative_prompt(),
            steps=LINGBOT_GENERATION_DEFAULT_STEPS,
            cfg_scale=LINGBOT_GENERATION_DEFAULT_CFG_SCALE,
            scheduler=LINGBOT_GENERATION_DEFAULT_SCHEDULER,
        )

    def resolve_dataset_caption(self, caption: str, *, caption_format: str) -> str:
        from mirai.core.models.lingbot_video.prompting import resolve_training_caption

        self.validate_dataset_caption_format(caption_format)
        return resolve_training_caption(caption, caption_format=caption_format)

    def validate_release_native_smoke_evidence(
        self,
        payload: dict[str, Any],
        *,
        runtime_policy: dict[str, Any],
        label: str = "native_smoke_report",
    ) -> list[str]:
        failures: list[str] = []
        snapshot = payload.get("snapshot_verification")
        denoiser_subfolder = str(
            runtime_policy.get("denoiser_subfolder", "transformer")
            if isinstance(runtime_policy, dict)
            else "transformer"
        ).strip() or "transformer"
        expected_component_id = f"denoiser_subfolder:{denoiser_subfolder}"
        if not isinstance(snapshot, dict):
            failures.append(
                f"{label}: LingBot release evidence requires snapshot_verification."
            )
        elif str(snapshot.get("status", "")).strip().lower() != "verified":
            failures.append(
                f"{label}: LingBot snapshot_verification.status must be 'verified'."
            )
        else:
            if not str(snapshot.get("manifest_path", "")).strip():
                failures.append(
                    f"{label}: LingBot snapshot_verification.manifest_path is required."
                )
            if int(snapshot.get("file_count", 0)) <= 0:
                failures.append(
                    f"{label}: LingBot snapshot_verification.file_count must be > 0."
                )
            if int(snapshot.get("total_bytes", 0)) <= 0:
                failures.append(
                    f"{label}: LingBot snapshot_verification.total_bytes must be > 0."
                )
            if str(snapshot.get("denoiser_subfolder", "")).strip() != denoiser_subfolder:
                failures.append(
                    f"{label}: LingBot snapshot_verification.denoiser_subfolder "
                    f"must be '{denoiser_subfolder}'."
                )
            if str(snapshot.get("model_component_id", "")).strip() != expected_component_id:
                failures.append(
                    f"{label}: LingBot snapshot_verification.model_component_id "
                    f"must be '{expected_component_id}'."
                )
        return failures

    def validate_native_backend_availability(self, cfg: TrainingConfig) -> list[str]:
        variant = str(cfg.model.params.variant).strip().lower()
        if variant not in SCRATCH_VARIANTS:
            model_path = Path(str(cfg.model.path))
            subfolder = str(getattr(cfg.model.params, "denoiser_subfolder", "transformer") or "transformer")
            transformer_dir = resolve_lingbot_transformer_dir(model_path, subfolder=subfolder)
            if transformer_dir is None:
                return [
                    "LingBot-Video strict native assets require model.path to point "
                    f"to a model root with {subfolder}/config.json, "
                    "transformer/config.json, or directly to the transformer directory."
                ]
            model_root = transformer_dir.parent if transformer_dir.name == "transformer" else transformer_dir
            has_download_manifest = (model_root / DEFAULT_DOWNLOAD_MANIFEST).exists()
            has_partial_files = any(model_root.rglob("*.part"))
            if has_download_manifest or has_partial_files:
                try:
                    verify_downloaded_snapshot(
                        model_root,
                        expected_variant=str(cfg.model.params.variant),
                    )
                except Exception as exc:
                    return [f"LingBot-Video downloaded snapshot verification failed: {exc}"]
        return []

    def build_native_cache_encoder(
        self,
        config: NativeCacheEncoderConfig,
    ) -> LingBotVideoNativeCacheEncoder | None:
        if not bool(config.enabled):
            return None
        from mirai.core.dataset.native_encode import validate_native_cache_encoder

        encoder = LingBotVideoNativeCacheEncoder(config)
        validate_native_cache_encoder(
            encoder,
            source="the lingbot-video model-family provider",
        )
        return encoder

    def build_prototype_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, PrototypeCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot prototype calibration requires an exposed training model."
            )
        targets: dict[str, PrototypeCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            if not isinstance(module, CompressedGroupedExperts):
                continue
            target = PrototypeCalibrationTarget(
                name=str(module_name),
                host=module,
                projection_source=CompressedExpertProjectionSource(module),
            ).validate()
            targets[target.name] = target
        if not targets:
            raise ValueError(
                "LingBot prototype calibration requires compressed_weights grouped experts; "
                "enable frozen expert quantization before calibration."
            )
        return targets

    def build_esft_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, ESFTCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot ESFT calibration requires an exposed training model."
            )
        targets: dict[str, ESFTCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            router = getattr(module, "router", None)
            experts = getattr(module, "experts", None)
            num_experts = getattr(experts, "num_experts", None)
            if router is None or num_experts is None:
                continue
            target_name = f"{module_name}.experts" if module_name else "experts"
            target = ESFTCalibrationTarget(
                name=target_name,
                router=router,
                num_experts=int(num_experts),
            ).validate()
            targets[target_name] = target
        if not targets:
            raise ValueError("LingBot ESFT calibration found no grouped expert hosts.")
        return targets

    def build_router_repair_targets(
        self,
        pipeline: Any,
    ) -> dict[str, RouterRepairTarget]:
        return pipeline._router_repair_targets()

    def build_expert_pruning_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, ExpertPruningCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot expert-pruning calibration requires an exposed training model."
            )
        targets: dict[str, ExpertPruningCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            router = getattr(module, "router", None)
            experts = getattr(module, "experts", None)
            setter = getattr(module, "set_expert_output_observer", None)
            num_experts = getattr(experts, "num_experts", None)
            if router is None or num_experts is None or not callable(setter):
                continue
            name = f"{module_name}.experts" if module_name else "experts"
            target = ExpertPruningCalibrationTarget(
                name=name,
                host=module,
                num_experts=int(num_experts),
            ).validate()
            targets[target.name] = target
        if not targets:
            raise ValueError(
                "LingBot expert-pruning calibration found no routed expert hosts."
            )
        return targets

    def build_diet_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, DietCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError("LingBot DIET calibration requires an exposed training model.")
        targets: dict[str, DietCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            router = getattr(module, "router", None)
            experts = getattr(module, "experts", None)
            if router is None or experts is None or not callable(
                getattr(module, "set_diet_capture_observer", None)
            ):
                continue
            name = f"{module_name}.experts" if module_name else "experts"
            target = DietCalibrationTarget(
                name=name,
                host=module,
                num_experts=int(router.num_experts),
                top_k=int(router.top_k),
                n_group=int(router.n_group or 1),
                topk_group=int(router.topk_group or 1),
                group_score_topk=2,
                norm_topk_prob=bool(router.norm_topk_prob),
                route_scale=float(router.route_scale),
            ).validate()
            targets[name] = target
        if not targets:
            raise ValueError("LingBot DIET calibration found no native MoE hosts.")
        return targets

    def build_esea_calibration_targets(self, pipeline: Any) -> dict[str, Any]:
        from mirai.core.models.lingbot_video.esea import build_esea_target

        if getattr(pipeline, "_mixture_of_depths_spec", None) is not None:
            raise ValueError("ESEA does not support Mixture-of-Depths routing layouts.")
        return {name: build_esea_target(target) for name, target in
                self.build_diet_calibration_targets(pipeline).items()}

    def attention_density_consumer(self, pipeline: Any):
        from mirai.core.models.lingbot_video.basa import LingBotBasaDensityConsumer

        return LingBotBasaDensityConsumer(pipeline, self.model_type)

    def west_capture_consumer(self, pipeline: Any):
        from mirai.core.models.lingbot_video.basa import LingBotWestCaptureConsumer

        return LingBotWestCaptureConsumer(pipeline)

    def bind_esea_schedule(self, pipeline: Any, schedule: Any, **sampling: Any) -> Any:
        from mirai.core.moe.routing.esea_schedule import ESEABinding, fingerprint_model
        from mirai.core.moe.routing.layer_policy import LayerRouterBand

        line = schedule.validate().lineage
        actual = (self.model_type, sampling["sampler"], tuple(sampling["timesteps"]),
                  tuple(sampling["geometry"]), sampling["cfg_mode"], float(sampling["cfg_scale"]))
        expected = (line.model_type, line.sampler, line.timesteps, line.geometry,
                    line.cfg_mode, line.cfg_scale)
        if actual != expected:
            raise ValueError("ESEA artifact sampler, geometry, CFG or model family mismatch.")
        if getattr(pipeline, "high_noise_model", None) is not None:
            raise ValueError("ESEA requires a single denoiser.")
        model = pipeline.get_training_model()
        if model is None or fingerprint_model(model) != line.model_sha256:
            raise ValueError("ESEA artifact does not match the loaded model tensors.")
        targets = tuple(self.build_esea_calibration_targets(pipeline).values())
        existing = pipeline._layer_router_policy
        if existing is not None:
            for index, target in enumerate(targets):
                if existing.resolve(index).top_k != target.top_k:
                    raise ValueError("ESEA conflicts with the configured layer router policy.")
        if not targets:
            raise ValueError("ESEA requires routed expert layers.")
        first = targets[0]
        policy = LayerRouterPolicy(
            tuple(LayerRouterBand(i, i + 1, top_k=target.top_k)
                  for i, target in enumerate(targets)),
            num_layers=len(targets), num_experts=first.num_experts,
            fallback_top_k=first.top_k, fallback_subset_fraction=1.0,
            fallback_z_loss_weight=0.0,
        )
        if any(target.num_experts != first.num_experts for target in targets):
            raise ValueError("ESEA currently requires the same expert count in every routed layer.")
        return ESEABinding(targets, schedule, policy)

    def build_flexmoe_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, FlexMoECalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot FlexMoE calibration requires an exposed training model."
            )
        targets: dict[str, FlexMoECalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            if not isinstance(module, CompressedGroupedExperts):
                continue
            shape = module.expert_weight_shape("w1")
            target = FlexMoECalibrationTarget(
                name=str(module_name),
                host=module,
                num_experts=int(shape[0]),
                intermediate_size=int(shape[1]),
            ).validate()
            targets[target.name] = target
        if not targets:
            raise ValueError(
                "LingBot FlexMoE calibration requires full packed grouped experts."
            )
        return targets

    def build_moe_quantization_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, QuantizationCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot quantization calibration requires an exposed training model."
            )
        targets: dict[str, QuantizationCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            router = getattr(module, "router", None)
            experts = getattr(module, "experts", None)
            if router is None or not isinstance(experts, CompressedGroupedExperts):
                continue
            name = f"{module_name}.experts" if module_name else "experts"
            target = QuantizationCalibrationTarget(
                name=name,
                router=router,
                num_experts=int(experts.num_experts),
                logical_to_physical=experts.logical_to_physical_map(),
            ).validate()
            targets[name] = target
        if not targets:
            raise ValueError(
                "LingBot quantization calibration requires compressed grouped experts."
            )
        return targets

    def build_router_quantization_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, RouterQuantizationCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot router quantization calibration requires an exposed "
                "training model."
            )
        return _build_router_quantization_targets(training_model)

    def build_expert_whitening_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, ExpertWhiteningCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot expert whitening requires an exposed training model."
            )
        targets: dict[str, ExpertWhiteningCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            if not isinstance(module, CompressedGroupedExperts):
                continue
            shapes = {
                key: tuple(int(value) for value in module.expert_weight_shape(key))
                for key in ("w1", "w2", "w3")
            }
            name = str(module_name)
            target = ExpertWhiteningCalibrationTarget(
                name=name,
                host=module,
                projection_input_dims={
                    key: int(shape[-1]) for key, shape in shapes.items()
                },
            ).validate()
            targets[name] = target
        if not targets:
            raise ValueError(
                "LingBot expert whitening requires compressed grouped experts."
            )
        return targets

    def build_expert_precision_calibration_targets(
        self,
        pipeline: Any,
    ) -> dict[str, ExpertImportanceCalibrationTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot expert precision calibration requires an exposed "
                "training model."
            )
        targets: dict[str, ExpertImportanceCalibrationTarget] = {}
        for module_name, module in training_model.named_modules():
            if not isinstance(module, LingBotVideoSparseMoeBlock):
                continue
            experts = module.experts
            if not all(
                isinstance(getattr(experts, key, None), torch.Tensor)
                for key in ("w1", "w2", "w3")
            ):
                raise ValueError(
                    "Expert precision calibration requires floating grouped "
                    "expert weights."
                )
            name = f"{module_name}.experts"
            targets[name] = ExpertImportanceCalibrationTarget(
                name=name,
                host=module,
                weights={
                    key: getattr(experts, key)
                    for key in ("w1", "w2", "w3")
                },
                router_weight=module.router.weight,
            ).validate()
        if not targets:
            raise ValueError(
                "LingBot expert precision calibration found no grouped experts."
            )
        return targets

    def build_expert_input_scale_targets(self, pipeline: Any) -> dict[str, Any]:
        from mirai.core.moe.calibration.expert_input_scale import ExpertInputScaleTarget

        model = pipeline.get_training_model()
        if model is None:
            raise ValueError("Expert input scale requires an exposed training model.")
        targets = {}
        for module_name, block in model.named_modules():
            if not isinstance(block, LingBotVideoSparseMoeBlock):
                continue
            experts = block.experts
            if not all(isinstance(getattr(experts, key, None), torch.Tensor) for key in ("w1", "w2", "w3")):
                raise ValueError("Expert input scale requires floating source experts.")
            parametrizations = getattr(experts, "parametrizations", None)
            if parametrizations is not None and any(hasattr(parametrizations, key) for key in ("w1", "w2", "w3")):
                raise ValueError("Expert input scale does not support parametrized expert sources.")
            if block._mirai_expert_input_scale is not None:
                raise ValueError("Expert input scale is already installed.")
            router = block.router
            name = f"{module_name}.experts"

            def begin_replay(formats, *, owner=block, source=experts):
                if owner.experts is not source:
                    raise ValueError("Expert input scale replay source changed.")
                replacement = MixedPrecisionGroupedExperts(
                    source, formats=formats, group_sizes="auto", nvfp4_scale_rule="standard", pack_device="cpu",
                ).to(device=source.w1.device)
                backend = owner._mirai_moe_kernel_backend
                replay_backend = build_moe_kernel_backend("torch_chunked", direct_routed=True)
                owner.experts = replacement
                owner._mirai_moe_kernel_backend = replay_backend

                def restore():
                    owner.experts = source
                    owner._mirai_moe_kernel_backend = backend

                return restore

            targets[name] = ExpertInputScaleTarget(
                name=name, host=block,
                weights={key: getattr(experts, key) for key in ("w1", "w2", "w3")},
                router_tensors={"router": router.weight, "router_bias": router.e_score_correction_bias},
                topology={key: getattr(router, key) for key in (
                    "num_experts", "top_k", "score_func", "norm_topk_prob", "n_group", "topk_group", "route_scale",
                )},
                begin_replay=begin_replay,
                replay_bytes=lambda owner=block: sum(
                    int(value.numel()) * int(value.element_size())
                    for value in owner.experts.buffers()
                ),
            ).validate()
        if not targets:
            raise ValueError("Expert input scale found no routed experts.")
        return targets

    def build_routing_mode_agreement_targets(
        self,
        pipeline: Any,
    ) -> dict[str, RoutingSelectionTarget]:
        training_model = pipeline.get_training_model()
        if training_model is None:
            raise ValueError(
                "LingBot routing agreement requires an exposed training model."
            )
        targets: dict[str, RoutingSelectionTarget] = {}
        for module_name, module in training_model.named_modules():
            router = getattr(module, "router", None)
            experts = getattr(module, "experts", None)
            num_experts = getattr(experts, "num_experts", None)
            if router is None or num_experts is None:
                continue
            name = f"{module_name}.router" if module_name else "router"
            target = RoutingSelectionTarget(
                name=name,
                router=router,
                num_experts=int(num_experts),
            ).validate()
            targets[name] = target
        if not targets:
            raise ValueError(
                "LingBot routing agreement found no routed expert hosts."
            )
        return targets


class LingBotVideoPipeline(nn.Module, AdaptiveRankPlanLineageHost, NativeVideoPipeline):
    """Native LingBot-Video denoiser training pipeline for cached latents/text."""

    supports_sparse_cache_coupling = True
    supports_rhymeflow_subset = True
    rhymeflow_media_type = "video"

    def build_rhymeflow_evaluator(self, *, context, unconditional_context, guidance_scale):
        from mirai.core.models.lingbot_video.rhymeflow import LingBotRhymeFlowEvaluator

        return LingBotRhymeFlowEvaluator(
            self, context=context, unconditional_context=unconditional_context,
            guidance_scale=guidance_scale,
        )

    def prepare_inference_runtime(self) -> None:
        if self._vsqa_inference and not getattr(self.transformer, "_mirai_vsqa_loaded_lineage", None):
            raise ValueError("VSQA inference requires a complete trained gate checkpoint.")

    def validate_inference_compile(self, *, enabled: bool) -> None:
        if enabled and self._vsqa_inference:
            raise ValueError("VSQA inference does not support compiled execution.")

    def configure_flashinfer_dit_ops(self) -> None:
        if getattr(self, "_vsqa_policy", None) is not None:
            raise ValueError("Trainable VSQA does not support FlashInfer QK/RoPE fusion.")
        self._runtime_options = replace(self._runtime_options, inference_flashinfer_qk_rope=True)
        set_lingbot_video_runtime_options(self.transformer, self._runtime_options)
        if self._refiner is not None and self._refiner.loaded:
            set_lingbot_video_runtime_options(self._refiner.transformer, self._runtime_options)

    def configure_sparse_video_attention_train(self, policy: SparseVideoAttentionTrainPolicy) -> None:
        for module in self.transformer.modules():
            if module is self.transformer or isinstance(module, LingBotVideoAttention):
                module._mirai_sparse_video_train_policy = policy if policy.mode != "none" else None

    def configure_lazy_sparse_backward(self, policy) -> None:
        from mirai.core.models.lazy_sparse_backward_attention import LazySparseBackwardPolicy
        if not isinstance(policy, LazySparseBackwardPolicy):
            raise TypeError("Expected a LazySparseBackwardPolicy.")
        policy.validate()
        for module in self.transformer.modules():
            if isinstance(module, LingBotVideoAttention):
                module._mirai_lazy_sparse_backward_policy = policy

    def configure_sparse_attention(self, policy) -> None:
        from mirai.core.models.lingbot_video.basa import bind_lingbot_basa, bind_lingbot_block_sparse
        if policy.mode == "basa":
            bind_lingbot_basa(self.transformer, policy)
        else:
            from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy
            if not isinstance(policy, BlockSparsePolicy):
                raise ValueError("Unsupported LingBot sparse-attention policy.")
            bind_lingbot_block_sparse(self.transformer, policy)

    def block_sparse_attention_run(self, seed):
        from mirai.core.models.lingbot_video.basa import bind_lingbot_block_sparse_run
        return bind_lingbot_block_sparse_run(self.transformer, seed)

    def sparse_cache_coupling(self, controller):
        from mirai.core.models.lingbot_video.basa import bind_lingbot_sparse_cache
        return bind_lingbot_sparse_cache(self.transformer, controller)

    def __init__(
        self,
        model_config: ModelConfig,
        memory_config: MemoryConfig | None = None,
        timestep_capacity_policy: TimestepExpertChoiceCapacityPolicy | None = None,
    ) -> None:
        if torch is None:  # pragma: no cover
            raise RuntimeError("LingBotVideoPipeline requires torch.")
        super().__init__()
        self.model_config = model_config
        self._flow_shift_policy = DynamicFlowShiftPolicy(
            mode=str(getattr(model_config.params, "flow_shift_mode", "constant")),
            base_shift=float(model_config.params.flow_shift),
            base_seq_len=int(
                getattr(model_config.params, "flow_shift_base_seq_len", 256)
            ),
            max_seq_len=int(
                getattr(model_config.params, "flow_shift_max_seq_len", 4096)
            ),
            max_shift=float(
                getattr(model_config.params, "flow_shift_max", 12.0)
            ),
        )
        self._moe_optimization_policy = (
            MoEOptimizationPolicy.from_memory_config(memory_config)
            if memory_config is not None
            else MoEOptimizationPolicy()
        )
        self._expert_device_cache = ExpertDeviceCache()
        self.transformer_config = _transformer_config(model_config)
        aux_loss_type = str(model_config.params.moe_aux_loss_type).strip().lower()
        self._moe_aux_loss_type = (
            "sequence" if aux_loss_type == "model_native" else aux_loss_type
        )
        self._moe_balance_mode = normalize_moe_balance_mode(
            getattr(model_config.params, "moe_balance_mode", "aux_loss")
        )
        _effective_aux_weight, _effective_bias_rate = resolve_moe_balance_weights(
            self._moe_balance_mode,
            aux_loss_weight=float(model_config.params.moe_aux_loss_weight),
            bias_update_rate=float(model_config.params.moe_bias_update_rate),
        )
        self._moe_aux_loss_base_weight = _effective_aux_weight
        self._moe_aux_loss_weight = _effective_aux_weight
        self._moe_balance_loss_schedule = (
            AuxiliaryBalanceLossSchedule.from_model_params(model_config.params)
        )
        self._moe_balance_loss_step = 0
        self._moe_router_z_loss_weight = float(
            model_config.params.moe_router_z_loss_weight
        )
        self._layer_router_policy = LayerRouterPolicy.from_model_params(
            model_config.params
        )
        self._progressive_sparsification_policy: (
            ProgressiveSparsificationPolicy | None
        ) = None
        self._progressive_sparsification_step = 0
        self._moe_router_similarity_loss_weight = float(
            model_config.params.moe_router_similarity_loss_weight
        )
        self._moe_spatiotemporal_routing_weight = float(
            model_config.params.moe_spatiotemporal_routing_weight
        )
        self._moe_spatiotemporal_routing_max_edges = int(
            model_config.params.moe_spatiotemporal_routing_max_edges
        )
        self._moe_bias_update_rate = _effective_bias_rate
        self._moe_bias_centering = bool(model_config.params.moe_bias_centering)
        # Global-batch load balancing (opt-in). "microbatch" (default) leaves the
        # per-micro-batch estimate untouched; "global_batch"
        # accumulates the token-fraction load across the accumulation window.
        self._moe_balance_scope = normalize_moe_balance_scope(
            getattr(model_config.params, "moe_balance_scope", "microbatch")
        )
        self._global_batch_load_accumulator: GlobalBatchLoadAccumulator | None = (
            GlobalBatchLoadAccumulator()
            if self._moe_balance_scope == "global_batch"
            else None
        )
        self._routing_canary_load_accumulator: GlobalBatchLoadAccumulator | None = (
            GlobalBatchLoadAccumulator()
            if bool(getattr(model_config.params, "moe_routing_canaries", False))
            else None
        )
        # Opt-in fp32 master copy of trainable router params (built lazily once
        # trainability is resolved). None disables the master-copy path.
        self._router_fp32_master_enabled = bool(
            getattr(model_config.params, "router_fp32_master", False)
        )
        self._router_fp32_master: RouterFp32Master | None = None
        self._router_fp32_master_built = False
        self._pending_router_loads: dict[str, Any] = {}
        self._gradient_checkpointing = "off"
        # Native text-encoder / VAE inference assets (built lazily at first use so
        # training paths never touch them). None until an inference hook is called.
        self._native_inference: LingBotVideoNativeInference | None = None
        # The refiner is a separate same-class checkpoint loaded on demand.
        self._refiner: Any | None = None
        self._compute_autocast_dtype = torch.float32
        self._last_auxiliary_losses: dict[str, Any] = {}
        self._last_diagnostics: dict[str, Any] = {}
        self._maskdit_mask_ratio: float = 0.0
        self._maskdit_unmasked_tail_fraction: float = 0.15
        self._maskdit_progress: float | None = None
        self._maskdit_generator: torch.Generator = torch.Generator()
        self._maskdit_generator.manual_seed(7919)
        self._last_token_mask_plan: Any | None = None
        self._dispersive_loss_runtime: Any | None = None
        self._simbal_runtime: Any | None = None
        self._balance_gradient_ratio_enabled = bool(
            getattr(
                model_config.params,
                "moe_balance_grad_ratio_telemetry",
                False,
            )
        )
        self._last_balance_gradient_probe: BalanceGradientProbe | None = None
        params = model_config.params
        from mirai.core.models.attention_backends import VSQA_BACKENDS

        self._vsqa_training = bool(getattr(params, "vsqa_training", False))
        self._vsqa_inference = str(model_config.attention_backend).strip().lower() in VSQA_BACKENDS
        if self._vsqa_training and self._vsqa_inference:
            raise ValueError("Trainable VSQA requires automatic attention; explicit VSQA backends are inference-only.")
        self._vsqa_policy = None
        if self._vsqa_training or self._vsqa_inference:
            from mirai.core.models.nvfp4_sparse_attention import VSQATrainingPolicy

            self._vsqa_policy = VSQATrainingPolicy(
                cube=tuple(params.vsqa_cube), sparsity=params.vsqa_sparsity,
                quant_start_step=params.vsqa_quant_start_step,
                sparse_start_step=params.vsqa_sparse_start_step,
                max_score_elements=params.vsqa_max_score_elements,
            )
        self._runtime_options = LingBotVideoRuntimeOptions(
            moe_expert_backend=str(params.moe_expert_backend).strip().lower(),
            moe_pad_backend=str(params.moe_pad_backend).strip().lower(),
            moe_reorder_backend=str(params.moe_reorder_backend).strip().lower(),
            moe_restore_backend=str(params.moe_restore_backend).strip().lower(),
            moe_restore_chunk_size=int(params.moe_restore_chunk_size),
            fused_qkv_linear=bool(params.moe_fused_qkv_linear),
            inference_bf16_fastmath=bool(params.inference_bf16_fastmath),
        )
        self._inference_routing_telemetry = bool(
            params.inference_routing_telemetry
        )
        self._inference_routing_telemetry_layer_stride = int(
            params.inference_routing_telemetry_layer_stride
        )
        # Optional eval routing traces are retained on CPU for offline analysis.
        self._inference_routing_trace: list[dict[str, Any]] = []
        self._inference_routing_forward_idx = 0
        self._checkpoint_report: LingBotVideoCheckpointReport | None = None
        self._compressed_weights_report: CompressedWeightReport | None = None
        self._quantized_experts_on_load = False
        self._lora_report: LoRAApplicationReport | None = None
        self._direct_expert_tuning = False
        self._selected_expert_plan: dict[str, tuple[int, ...]] = {}
        self._selected_expert_mixed_parameters: dict[str, tuple[Any, Any]] = {}
        self._sparse_delta_tuning = False
        self._lora_allocation_fingerprint: tuple[tuple[str, int, float, bool], ...] = ()
        self._gora_allocation_fingerprint = ""
        self._gora_ranks: dict[str, int] = {}
        self._adaptive_rank_plan: Any | None = None
        self._lora_init = "kaiming"
        self._use_lora_fa = False
        self._use_dora = False
        self._expert_tensor_lora_backend = "weight_space"
        self._lora_scale = 1.0
        self._rank_schedule_scale = 1.0
        self._adapter_type = "lora"
        self._sparse_expert_export = False
        # Timestep-axis adapter policy (T-LoRA rank schedule / timestep bands).
        # None disables timestep adapter shaping.
        self._timestep_adapter_policy: TimestepAdapterPolicy | None = None
        self._timestep_adapter_modules: list[Any] = []
        # TC-LoRA (arXiv 2510.09561) learned timestep gate. Built only when
        # timestep_rank_schedule == "tc_gate"; None disables the gate. The
        # gate is attached as a transformer submodule so it rides device
        # placement and appears in get_trainable_parameters automatically.
        self._tc_gate: Any | None = None
        self._tc_gate_hidden_dim = 8
        # Stochastic per-step expert-subset routing (opt-in; None = disabled ->
        # default routing). Routers are cached at adapter-config
        # time and assigned a stable per-layer index for deterministic sampling.
        self._router_subset_policy: RouterSubsetPolicy | None = (
            RouterSubsetPolicy.from_model_params(model_config.params)
        )
        if (
            self._router_subset_policy is None
            and self._layer_router_policy is not None
            and any(
                band.subset_fraction is not None
                and float(band.subset_fraction) < 1.0
                for band in self._layer_router_policy.bands
            )
        ):
            self._router_subset_policy = RouterSubsetPolicy(
                fraction=float(model_config.params.expert_subset_fraction),
                pool_factor=float(model_config.params.expert_subset_pool_factor),
                anneal_steps=int(model_config.params.expert_subset_anneal_steps),
                kl_weight=float(
                    model_config.params.expert_subset_router_kl_weight
                ),
            )
        self._moe_routing_mode = str(
            getattr(model_config.params, "moe_routing_mode", "token_choice")
        ).strip().lower()
        self._chain_of_experts_enabled = bool(
            getattr(model_config.params, "moe_chain_of_experts", False)
        )
        self._chain_router_rank = int(
            getattr(model_config.params, "moe_chain_router_rank", 0)
        )
        self._expert_choice_capacity_factor = float(
            getattr(model_config.params, "moe_expert_choice_capacity_factor", 1.0)
        )
        self._expert_choice_capacity_schedule = tuple(
            dict(item)
            for item in getattr(
                model_config.params, "moe_expert_choice_capacity_schedule", ()
            )
        )
        self._timestep_capacity_policy = (
            timestep_capacity_policy
            if timestep_capacity_policy is not None
            else TimestepExpertChoiceCapacityPolicy(
                schedule=str(
                    getattr(
                        model_config.params,
                        "moe_expert_choice_timestep_capacity_schedule",
                        "disabled",
                    )
                ),
                capacity_factor_span=float(
                    getattr(
                        model_config.params,
                        "moe_expert_choice_timestep_capacity_span",
                        0.0,
                    )
                ),
                flow_shift=float(model_config.params.flow_shift),
            )
        )
        self._expert_choice_runtime_sigmas: Any | None = None
        self._expert_choice_runtime_flow_shifts: Any | None = None
        self._expert_choice_coverage_alarm_threshold = float(
            getattr(
                model_config.params,
                "moe_expert_choice_coverage_alarm_threshold",
                0.0,
            )
        )
        self._expert_choice_timestep_weight = float(
            getattr(model_config.params, "moe_router_timestep_weight", 0.0)
        )
        self._expert_choice_step = 0
        self._zero_expert_count = int(
            getattr(model_config.params, "moe_zero_experts", 0)
        )
        self._copy_expert_count = int(
            getattr(model_config.params, "moe_copy_experts", 0)
        )
        self._constant_expert_count = int(
            getattr(model_config.params, "moe_constant_experts", 0)
        )
        self._lightweight_expert_count = (
            self._zero_expert_count
            + self._copy_expert_count
            + self._constant_expert_count
        )
        self._lightweight_top_k = int(
            getattr(model_config.params, "moe_lightweight_top_k", 0)
        )
        self._adjugate_experts_enabled = bool(
            getattr(model_config.params, "moe_adjugate_experts", False)
        )
        self._adjugate_expert_groups = int(
            getattr(model_config.params, "moe_adjugate_expert_groups", 0)
        )
        self._adjugate_expert_intermediate_size = int(
            getattr(
                model_config.params,
                "moe_adjugate_expert_intermediate_size",
                128,
            )
        )
        self._adjugate_expert_scale = float(
            getattr(model_config.params, "moe_adjugate_expert_scale", 0.05)
        )
        self._diversity_routing_controller: DiversityAwareRoutingController | None = None
        self._expert_dropout_controller: ExpertDropoutController | None = None
        self._router_temperature_controller: RouterTemperatureController | None = None
        self._selective_sinkhorn_controller: SelectiveSinkhornController | None = None
        self._prototypical_routing_spec: PrototypicalRoutingSpec | None = None
        self._cache_aware_routing_mode = str(
            getattr(model_config.params, "cache_aware_routing_mode", "off")
        ).strip().lower()
        self._joint_cache_checkpoint_loaded = False
        self._cache_aware_working_set = int(
            getattr(model_config.params, "cache_aware_working_set", 0)
        )
        self._cache_aware_aux_weight = float(
            getattr(model_config.params, "cache_aware_aux_weight", 0.0)
        )
        self._cache_aware_aux_temperature = float(
            getattr(model_config.params, "cache_aware_aux_temperature", 0.1)
        )
        if self._cache_aware_routing_mode not in {"off", "maskcoft", "joint_aux", "joint_spatiotemporal"}:
            raise ValueError("Unsupported cache-aware routing mode.")
        if ((self._cache_aware_routing_mode == "off" and self._cache_aware_working_set != 0)
                or (self._cache_aware_routing_mode != "off" and self._cache_aware_working_set < 1)
                or not math.isfinite(self._cache_aware_aux_weight)
                or not math.isfinite(self._cache_aware_aux_temperature)
                or self._cache_aware_aux_weight < 0
                or self._cache_aware_aux_temperature <= 0
                or ((self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"})
                    != (self._cache_aware_aux_weight > 0))):
            raise ValueError("Invalid cache-aware working-set configuration.")
        self._sharp_moe_spec: SharpMoESpec | None = None
        self._mixture_of_depths_spec: MixtureOfDepthsSpec | None = None
        dynamic_min = int(model_config.params.moe_dynamic_topk_min)
        self._dynamic_topk_controller: BudgetedDynamicTopK | None = (
            BudgetedDynamicTopK(
                min_k=dynamic_min,
                average_k=float(model_config.params.moe_dynamic_topk_average),
            )
            if dynamic_min > 0
            else None
        )
        self._router_stage_schedule_controller: RouterStageScheduleController | None = None
        self._router_distillation_controller: RouterDistillationController | None = None
        self._moe_router_modules: list[Any] = []
        self._dataset_routing_policy = DatasetRoutingPolicy(
            specialization_mode="emergent",
            domain_metadata_key="",
            expert_affinity={},
            routing_prior_weight=0.0,
            router_warmup_steps=0,
        )
        self._routing_step0_snapshot: dict[str, Any] | None = None
        # Routing-health diagnostics pack (opt-in). When disabled nothing is
        # computed. The deadlock tracker holds
        # the only cross-step state (per-layer single-expert streak counters).
        self._routing_health_enabled = bool(
            getattr(model_config.params, "moe_routing_health", False)
        )
        self._routing_canaries_enabled = bool(
            getattr(model_config.params, "moe_routing_canaries", False)
        )
        self._selection_margin_enabled = bool(
            getattr(model_config.params, "moe_selection_margin", False)
        )
        self._routing_canary_output_observers: dict[Any, ExpertOutputNormCanary] = {}
        self._deadlock_tracker: DeadlockTracker | None = (
            DeadlockTracker() if self._routing_health_enabled else None
        )
        self._preemptive_attention_monitor: PreemptiveAttentionMonitor | None = None
        self._selection_margin_probe: SelectionMarginProbe | None = (
            SelectionMarginProbe(
                track_gate_sharpness=self._routing_canaries_enabled
            )
            if self._selection_margin_enabled or self._routing_canaries_enabled
            else None
        )
        self._moe_phi_balance_weight, self._phi_balance_controller = _build_phi_balance_runtime(
            model_config.params,
            legacy_aux_weight=self._moe_aux_loss_weight,
            legacy_bias_rate=self._moe_bias_update_rate,
        )
        self._router_specialization_runtime = (
            build_lingbot_router_specialization_runtime(model_config.params)
        )
        self._intermediate_specialization_runtime = (
            build_lingbot_intermediate_specialization_runtime(model_config.params)
        )
        (
            self._moe_expert_orthogonality_loss_weight,
            self._expert_output_orthogonality_capture,
        ) = _build_expert_orthogonality_runtime(model_config.params)
        self._router_drift_tracker = RouterLogitReferenceTracker()
        self._train_router_override: bool | None = None
        self._condenser_rank = 0
        self._condenser_alpha = 1.0
        self._condenser_init = "kaiming"
        self._weight_residency_strategy = "disabled"
        self._weight_residency_execution_mode = WeightResidencyExecutionMode.TRAINING
        self._trainable_parameter_offload = False
        self._optimizer_compute_device = torch.device("cpu")
        self._block_swap_manager: BlockSwapManager | None = None
        self._refiner_residency_request: LingBotRefinerResidencyRequest | None = None
        residency_budget_gib = float(
            getattr(memory_config, "device_residency_budget_gib", 0.0)
            if memory_config is not None
            else 0.0
        )
        self._device_residency_planner = DeviceResidencyPlanner(
            int(residency_budget_gib * (1024**3))
        )
        self._block_swap_state: dict[str, Any] = {
            "enabled": False,
            "blocks_to_swap": 0,
            "mode": "sync",
            "block_swap_backward": True,
            "weight_residency_strategy": "disabled",
            "h2d_only_frozen_base": False,
            "events": [],
        }
        variant = str(model_config.params.variant).strip().lower()
        self._frozen_weight_quantization = (
            str(getattr(memory_config, "frozen_weight_quantization", "none") or "none").strip().lower()
            if memory_config is not None
            else "none"
        )
        refiner_quantization = (
            str(
                getattr(memory_config, "refiner_frozen_weight_quantization", "")
                or ""
            ).strip().lower()
            if memory_config is not None
            else ""
        )
        if refiner_quantization == "w4a8":
            raise ValueError(
                "memory.refiner_frozen_weight_quantization='w4a8' is unsupported; "
                "W4A8 is restricted to routed grouped experts."
            )
        self._refiner_frozen_weight_quantization = refiner_quantization or (
            "none"
            if self._frozen_weight_quantization == "w4a8"
            else self._frozen_weight_quantization
        )
        self._nf4_blocksize = (
            int(getattr(memory_config, "quantization_block_size", NF4_BLOCKSIZE) or NF4_BLOCKSIZE)
            if memory_config is not None
            else NF4_BLOCKSIZE
        )
        self._nvfp4_scale_rule = str(getattr(memory_config, "nvfp4_scale_rule", "standard"))
        packed_state_path = (
            str(getattr(memory_config, "frozen_weight_packed_state_path", "") or "").strip()
            if memory_config is not None
            else ""
        )
        self._transfer_volume_path = packed_state_path
        router_repair_artifact_path = str(
            getattr(model_config.params, "router_repair_artifact_path", "") or ""
        ).strip()
        router_repair_mode = str(
            getattr(
                model_config.params,
                "post_compression_router_repair",
                "off",
            )
        ).strip().lower()
        if router_repair_artifact_path and router_repair_mode != "router_kd":
            raise ValueError(
                "LingBot router repair artifact loading requires "
                "post_compression_router_repair='router_kd'."
            )
        if router_repair_artifact_path and not packed_state_path:
            raise ValueError(
                "LingBot router repair artifacts require a compressed packed base."
            )
        load_quantized_experts = (
            bool(self._moe_optimization_policy.quantize_experts_on_load)
            and variant not in SCRATCH_VARIANTS
        )
        load_packed_state = bool(packed_state_path)
        self._vsqa_base_fingerprint = None
        self._vsqa_checkpoint_version = 2
        packed_base_identity = None
        if self._vsqa_policy is not None:
            if router_repair_artifact_path:
                raise ValueError("VSQA base lineage does not support router repair artifacts.")
            if load_packed_state:
                if self._moe_optimization_policy.packed_state_preload not in {"ram", "pinned"}:
                    raise ValueError("VSQA packed base lineage requires RAM or pinned preload; disk streaming is unsupported.")
                from mirai.core.models.lingbot_video.vsqa_lineage import PackedBaseIdentity

                packed_base_identity = PackedBaseIdentity(packed_state_path, {
                    "transformer_config": self.transformer_config,
                    "quantization": self._frozen_weight_quantization,
                    "nvfp4_scale_rule": self._nvfp4_scale_rule,
                })
            elif load_quantized_experts or self._frozen_weight_quantization not in {"", "none", "off", "disabled"}:
                raise ValueError("VSQA base lineage requires a materialized base or a resident packed artifact, not on-load quantization.")
        if load_packed_state:
            scheme = str(getattr(memory_config, "frozen_weight_quantization", "") or "").strip().lower()
            strategy = normalize_compressed_weights_strategy(
                str(getattr(memory_config, "frozen_weight_quantization_strategy", "auto") or "")
            )
            if scheme not in {
                "fp8",
                "int8",
                "nf4",
                "gguf_iq4",
                "gguf_iq3",
                "gguf_iq2",
                "mxfp8_e4m3",
                "mxfp4",
                "nvfp4",
                "w4a8",
            } or strategy not in {
                "",
                "auto",
                "disabled",
                "none",
                "compressed_weights",
            }:
                raise ValueError(
                    "LingBot-Video packed state requires frozen_weight_quantization to be "
                    "'fp8', 'int8', 'nf4', 'gguf_iq4', 'gguf_iq3', 'gguf_iq2', 'mxfp8_e4m3', "
                    "'mxfp4', 'nvfp4', or expert-only 'w4a8' and strategy to be "
                    "compressed_weights or auto."
                )
        if load_quantized_experts or load_packed_state:
            with torch.device("meta"):
                self.transformer = LingBotVideoTransformer3DModel(**self.transformer_config)
        else:
            self.transformer = LingBotVideoTransformer3DModel(**self.transformer_config)
        set_lingbot_video_runtime_options(self.transformer, self._runtime_options)
        provider_spec = get_model_family_provider("lingbot-video").expert_mlp_execution_spec
        if provider_spec != LINGBOT_EXPERT_MLP_EXECUTION_SPEC:
            raise RuntimeError(
                "LingBot provider expert execution spec is absent or inconsistent."
            )
        for module in self.transformer.modules():
            if _is_lingbot_grouped_experts(module):
                module.mirai_expert_mlp_spec = provider_spec
        attention_backend = str(model_config.attention_backend).strip().lower()
        for module in self.transformer.modules():
            if isinstance(module, LingBotVideoAttention):
                module.backend = attention_backend
        setattr(
            self.transformer,
            "_mirai_router_specialization_runtime",
            self._router_specialization_runtime,
        )
        self._intermediate_specialization_runtime.bind(self.transformer)
        self.transformer._mirai_moe_aux_loss_type = self._moe_aux_loss_type
        if load_packed_state:
            self._load_packed_compressed_weights_state(packed_state_path)
        elif variant not in SCRATCH_VARIANTS:
            if load_quantized_experts:
                self._checkpoint_report = self._load_checkpoint_with_quantized_linear_and_experts()
                self._quantized_experts_on_load = True
            else:
                self._checkpoint_report = load_lingbot_transformer_checkpoint(
                    self.transformer,
                    model_config.path,
                    strict=True,
                    subfolder=str(getattr(model_config.params, "denoiser_subfolder", "transformer") or "transformer"),
                )
        else:
            _initialize_scratch_weights(self.transformer)
        if self._vsqa_policy is not None:
            if packed_base_identity is not None:
                packed_base_identity.validate_loaded()
                self._vsqa_base_fingerprint = packed_base_identity.fingerprint
            else:
                from mirai.core.models.lingbot_video.vsqa_lineage import materialized_base_fingerprint

                self._vsqa_base_fingerprint = materialized_base_fingerprint(self.transformer)
        if self._vsqa_policy is not None:
            from mirai.core.models.nvfp4_sparse_attention import VSQACoarseGate

            for index, block in enumerate(self.transformer.blocks):
                attention = block.attn
                attention._mirai_vsqa_gate = VSQACoarseGate(
                    attention.num_heads, attention.head_dim,
                    device=attention.norm_q.weight.device,
                )
                attention._mirai_vsqa_gate_name = f"blocks.{index}.attn._mirai_vsqa_gate"
            if self._vsqa_training:
                self.transformer._mirai_vsqa_policy = self._vsqa_policy
            else:
                self.transformer._mirai_vsqa_inference_policy = self._vsqa_policy
                self.transformer._mirai_vsqa_loaded_lineage = None
            self.transformer._mirai_vsqa_step = 0
        if router_repair_artifact_path:
            apply_router_repair_artifact(
                self._router_repair_targets(),
                load_router_repair_artifact(router_repair_artifact_path),
                compressed_artifact_fingerprint=packed_artifact_fingerprint(
                    packed_state_path
                ),
            )
        self._install_decoupled_router_conditioners()
        self._install_lightweight_expert_pools()
        self._install_adjugate_expert_pools()
        self._install_chain_of_experts_extensions()
        self._collect_moe_router_modules()
        _install_expert_output_observer(
            self.transformer, self._expert_output_orthogonality_capture
        )
        if self._routing_canaries_enabled:
            for module in self.transformer.modules():
                if not isinstance(module, LingBotVideoSparseMoeBlock):
                    continue
                canary = ExpertOutputNormCanary(num_experts=int(module.num_experts))
                existing = module.get_expert_output_observer()
                module.set_expert_output_observer(
                    CompositeRoutedOutputObserver(existing, canary)
                    if existing is not None
                    else canary
                )
                self._routing_canary_output_observers[module] = canary

    @classmethod
    def from_training_config(cls, config: TrainingConfig) -> LingBotVideoPipeline:
        return cls(
            config.model,
            memory_config=config.memory,
            timestep_capacity_policy=TimestepExpertChoiceCapacityPolicy(
                schedule=str(
                    config.model.params.moe_expert_choice_timestep_capacity_schedule
                ),
                capacity_factor_span=float(
                    config.model.params.moe_expert_choice_timestep_capacity_span
                ),
                timestep_sampling=str(config.training.timestep_sampling),
                timestep_sampling_mean=float(
                    config.training.timestep_sampling_mean
                ),
                timestep_sampling_std=float(
                    config.training.timestep_sampling_std
                ),
                timestep_sampling_mode_scale=float(
                    config.training.timestep_sampling_mode_scale
                ),
                flow_shift=float(config.model.params.flow_shift),
            ),
        )

    def _load_checkpoint_with_quantized_linear_and_experts(self) -> LingBotVideoCheckpointReport:
        policy = self._moe_optimization_policy
        access = _expert_access_from_policy(policy)
        expected_keys = discover_lingbot_transformer_checkpoint_keys(
            self.model_config.path,
            subfolder=str(getattr(self.model_config.params, "denoiser_subfolder", "transformer") or "transformer"),
        )
        _fq = str(self._frozen_weight_quantization or "").strip().lower()
        quant_format = normalize_quant_format(
            _fq
            if _fq
            in {
                "fp8",
                "nf4",
                "gguf_iq4",
                "gguf_iq3",
                "gguf_iq2",
                "mxfp8_e4m3",
                "mxfp4",
                "nvfp4",
                "w4a8",
            }
            else "int8"
        )
        prepare_report, handlers = prepare_compressed_weights_modules_for_checkpoint_load(
            self.transformer,
            group_sizes="auto",
            expert_weight_access=access,
            expert_dequant_chunk_size=policy.expert_dequant_chunk_size,
            replace_linear=quant_format != "w4a8",
            replace_grouped_experts=True,
            quant_format=quant_format,
            nf4_blocksize=self._nf4_blocksize,
            nvfp4_scale_rule=self._nvfp4_scale_rule,
            expert_mlp_execution_spec=get_model_family_provider(
                "lingbot-video"
            ).expert_mlp_execution_spec,
        )
        if prepare_report.replaced_modules <= 0:
            raise ValueError(
                "LingBot-Video quantize_experts_on_load found no linear/expert tensors "
                "to quantize on load."
            )
        if quant_format == "w4a8" and (
            prepare_report.linear_modules != 0
            or prepare_report.grouped_expert_modules <= 0
        ):
            raise ValueError(
                "W4A8 checkpoint loading must replace routed grouped experts only."
            )
        report = load_lingbot_transformer_checkpoint(
            self.transformer,
            self.model_config.path,
            strict=True,
            subfolder=str(getattr(self.model_config.params, "denoiser_subfolder", "transformer") or "transformer"),
            expected_keys=expected_keys,
            tensor_handlers=handlers,
        )
        self._compressed_weights_report = prepare_report
        self._bind_compressed_expert_runtime_policy()
        if prepare_report.grouped_expert_modules > 0:
            for module_name, module in list(self.transformer.named_modules()):
                if isinstance(module, CompressedGroupedExperts) and not module.is_fully_loaded():
                    raise ValueError(
                        "LingBot-Video quantize_experts_on_load did not load all routed "
                        f"expert tensors for module '{module_name}'."
                    )
        # NF4 on-load quantization uses transient CUDA workspaces. Release unused
        # allocator cache before placing the configured resident block set; packed
        # tensors remain on their checkpoint device.
        if (
            str(self._frozen_weight_quantization or "").strip().lower() == "nf4"
            and torch.cuda.is_available()
        ):
            torch.cuda.empty_cache()
        return report

    def _load_packed_compressed_weights_state(self, packed_state_path: str) -> None:
        manifest = read_compressed_weights_packed_state_manifest(packed_state_path)
        manifest_modules = manifest.get("modules") or {}
        has_diet = any(
            isinstance(spec, Mapping) and spec.get("expert_deletion") is not None
            for spec in manifest_modules.values()
        )
        diet_enabled = (
            str(self.model_config.params.expert_pruning).strip().lower() == "prune"
            and str(self.model_config.params.expert_pruning_criterion).strip().lower()
            == "diet"
        )
        if has_diet and not diet_enabled:
            raise ValueError(
                "DIET packed expert deletion requires exactly "
                "expert_pruning='prune' and expert_pruning_criterion='diet'."
            )
        validate_drop_upcycling_selection(
            manifest,
            mode=self.model_config.params.expert_upcycling,
            copies_per_expert=self.model_config.params.expert_upcycling_copies,
            reinitialization_ratio=(
                self.model_config.params.expert_upcycling_reinit_ratio
            ),
            seed=self.model_config.params.expert_upcycling_seed,
        )
        compression = str(
            self.model_config.params.expert_weight_compression
        ).strip().lower()
        validate_physical_weight_provider_selection(manifest, compression)
        validate_learned_rotation_selection(
            manifest,
            self.model_config.params.expert_quantization_rotation,
        )
        artifact_formats = get_compressed_weights_packed_state_quant_formats(manifest)
        expected_format = normalize_quant_format(self._frozen_weight_quantization)
        if artifact_formats != {expected_format}:
            raise ValueError(
                "LingBot-Video packed-state quantization mismatch: config requests "
                f"{expected_format!r}, artifact contains {sorted(artifact_formats)!r}."
            )
        prepared = prepare_compressed_weights_modules_from_manifest(
            self.transformer, manifest, nvfp4_scale_rule=self._nvfp4_scale_rule,
        )
        report = load_compressed_weights_packed_state_file(
            packed_state_path,
            self.transformer,
            strict=True,
            expert_weight_access_override=_expert_access_from_policy(
                self._moe_optimization_policy
            ),
            expert_dequant_chunk_size_override=(
                self._moe_optimization_policy.expert_dequant_chunk_size
            ),
            packed_state_preload=(
                self._moe_optimization_policy.packed_state_preload
            ),
            packed_stream_cache_gib=(
                self._moe_optimization_policy.packed_stream_cache_gib
            ),
            packed_stream_backend=(
                self._moe_optimization_policy.packed_stream_backend
            ),
            packed_stream_prefetch_depth=(
                self._moe_optimization_policy.packed_stream_prefetch_depth
            ),
        )
        if prepared.replaced_modules <= 0 or report.replaced_modules <= 0:
            raise ValueError("LingBot-Video packed compressed_weights state contained no modules.")
        self._bind_compressed_expert_runtime_policy()
        self._synchronize_packed_expert_topology()
        missing = [
            key
            for key, tensor in self.transformer.state_dict().items()
            if str(getattr(tensor, "device", "")) == "meta"
        ]
        if missing:
            preview = ", ".join(missing[:8])
            extra = "" if len(missing) <= 8 else f", ... ({len(missing)} total)"
            raise ValueError(
                "LingBot-Video packed compressed_weights state did not initialize all "
                f"transformer tensors: {preview}{extra}."
            )
        # Preparation and restore describe the same modules; summing the two
        # reports would double-count packed parameters in runtime telemetry.
        self._compressed_weights_report = report

    def _synchronize_packed_expert_topology(self) -> None:
        """Bind provider block metadata to the manifest-authorized expert axis."""

        for module in self.transformer.modules():
            if not isinstance(module, LingBotVideoSparseMoeBlock):
                continue
            physical_experts = int(getattr(module.experts, "num_experts", 0))
            router_experts = int(getattr(module.router, "num_experts", 0))
            deletion = getattr(module.experts, "expert_deletion_plan", lambda: None)()
            if deletion is not None:
                if str(getattr(module.experts, "expert_weight_access", "")) != "active_dequant":
                    raise ValueError(
                        "DIET compact compressed experts currently require "
                        "expert_weight_access='active_dequant'."
                    )
                if int(deletion.logical_num_experts) != router_experts:
                    raise ValueError(
                        "DIET original router count does not match its manifest."
                    )
                module.router.configure_expert_deletion(deletion)
                module.num_experts = router_experts
                continue
            if physical_experts != router_experts:
                raise ValueError(
                    "Packed grouped experts and their sibling router have different "
                    f"expert counts ({physical_experts} != {router_experts})."
                )
            module.num_experts = physical_experts

    def _native_inference_assets(self) -> LingBotVideoNativeInference:
        if self._native_inference is None:
            self._native_inference = LingBotVideoNativeInference(self.model_config)
        return self._native_inference

    def has_native_inference(self) -> bool:
        # The native text/VAE inference path exists in code for this family; asset
        # absence fails fast at load_text_encoder/load_vae with a remediation
        # message, mirroring strict native transformer loading.
        return True

    def load_text_encoder(self, *, device: str) -> None:
        self._native_inference_assets().load_text_encoder(device=device)

    def encode_prompt(self, prompt: str, *, device: str) -> Any:
        return self._native_inference_assets().encode_prompt(prompt, device=device)

    def prepare_inference_conditioning(
        self, request: Any, *, device: str, generator: Any
    ) -> Any:
        return self._native_inference_assets().prepare_conditioning(
            request, device=device, generator=generator
        )

    def encode_conditioned_prompt(
        self, prompt: str, *, prepared: Any, device: str
    ) -> Any:
        return self._native_inference_assets().encode_prompt(
            prompt,
            device=device,
            image=prepared.prompt_media,
        )

    def offload_text_encoder(self) -> None:
        self._native_inference_assets().offload_text_encoder()

    def load_vae(self, *, device: str) -> None:
        self._native_inference_assets().load_vae(device=device)

    def configure_vae_tiling(
        self,
        *,
        enabled: bool,
        tile_size: int,
        tile_stride: int,
    ) -> None:
        self._native_inference_assets().configure_vae_tiling(
            enabled=enabled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    def decode_latents_native(self, latents: list[Any]) -> Any:
        return self._native_inference_assets().decode_latents_native(latents)

    def offload_vae(self) -> None:
        self._native_inference_assets().offload_vae()

    def encode_video_native(
        self,
        video: Any,
        *,
        generator: Any | None = None,
        sample_posterior: bool = True,
    ) -> Any:
        return self._native_inference_assets().encode_video_native(
            video,
            generator=generator,
            sample_posterior=sample_posterior,
        )

    # -- refiner stage -----------------------------------------------------
    def _refiner_assets(self) -> Any:
        if self._refiner is None:
            from mirai.core.models.lingbot_video.refiner import LingBotRefiner

            subfolder = str(
                getattr(self.model_config.params, "refiner_subfolder", "refiner") or "refiner"
            )
            self._refiner = LingBotRefiner(self.model_config, subfolder=subfolder)
        return self._refiner

    def load_refiner_transformer(
        self,
        transformer_config: dict[str, Any],
        *,
        subfolder: str,
        dtype: Any | None = None,
    ) -> LingBotVideoTransformer3DModel:
        """Build the refiner with the same configured weight format as the base DiT."""

        refiner_quantization = self._refiner_frozen_weight_quantization
        if refiner_quantization in {"", "none"}:
            transformer = LingBotVideoTransformer3DModel(**transformer_config)
            load_lingbot_transformer_checkpoint(
                transformer,
                self.model_config.path,
                strict=True,
                subfolder=subfolder,
            )
            if dtype is not None:
                transformer.to(dtype=dtype)
            set_lingbot_video_runtime_options(transformer, self._runtime_options)
            return transformer

        with torch.device("meta"):
            transformer = LingBotVideoTransformer3DModel(**transformer_config)
        set_lingbot_video_runtime_options(transformer, self._runtime_options)
        policy = self._moe_optimization_policy
        quant_format = normalize_quant_format(refiner_quantization)
        prepare_report, handlers = prepare_compressed_weights_modules_for_checkpoint_load(
            transformer,
            group_sizes="auto",
            expert_weight_access=_expert_access_from_policy(policy),
            expert_dequant_chunk_size=policy.expert_dequant_chunk_size,
            replace_linear=True,
            replace_grouped_experts=True,
            quant_format=quant_format,
            nf4_blocksize=self._nf4_blocksize,
            nvfp4_scale_rule=self._nvfp4_scale_rule,
            expert_mlp_execution_spec=get_model_family_provider(
                "lingbot-video"
            ).expert_mlp_execution_spec,
        )
        if prepare_report.replaced_modules <= 0:
            raise ValueError(
                "LingBot-Video refiner quantization found no replaceable weights."
            )
        expected_keys = discover_lingbot_transformer_checkpoint_keys(
            self.model_config.path,
            subfolder=subfolder,
        )
        load_lingbot_transformer_checkpoint(
            transformer,
            self.model_config.path,
            strict=True,
            subfolder=subfolder,
            expected_keys=expected_keys,
            tensor_handlers=handlers,
        )
        for module_name, module in transformer.named_modules():
            if isinstance(module, (CompressedGroupedExperts, MixedPrecisionGroupedExperts)):
                if not module.is_fully_loaded():
                    raise ValueError(
                        "LingBot-Video refiner quantization did not load all expert "
                        f"tensors for module '{module_name}'."
                    )
                module.set_expert_weight_access_policy(
                    expert_weight_access=_expert_access_from_policy(policy),
                    expert_dequant_chunk_size=policy.expert_dequant_chunk_size,
                )
                bind_cache = getattr(module, "bind_expert_device_cache", None)
                if callable(bind_cache):
                    bind_cache(
                        self._expert_device_cache,
                        namespace=f"refiner.{module_name}",
                    )
        return transformer

    def supports_refiner(self) -> bool:
        # The refiner is a video-only quality stage; validation fixtures have no
        # analogue. Real LingBot-Video families support it in code; missing
        # refiner/ weights fail fast at load_refiner()/has_refiner_weights().
        variant = str(self.model_config.params.variant).strip().lower()
        return variant not in SCRATCH_VARIANTS

    def validate_inference_recipe(
        self, *, scheduler: str, steps: int, cfg_scale: float, task: str
    ) -> None:
        """Reject incompatible recipes for checkpoint-bound LingBot variants."""

        variant = str(self.model_config.params.variant).strip().lower()
        scheduler_key = str(scheduler).strip().lower()
        dmd_variant = "lingbot-video-moe-dmd-30b-a3b"
        if variant != dmd_variant:
            if scheduler_key == "dmd_student":
                raise ValueError(
                    "The dmd_student scheduler requires the "
                    "lingbot-video-moe-dmd-30b-a3b checkpoint."
                )
            return
        errors: list[str] = []
        if scheduler_key != "dmd_student":
            errors.append("scheduler=dmd_student")
        if int(steps) != 8:
            errors.append("steps=8")
        if float(cfg_scale) != 1.0:
            errors.append("cfg_scale=1")
        if float(self.model_config.params.flow_shift) != 3.0:
            errors.append("model.params.flow_shift=3")
        if str(task) not in {"text_to_video", "image_to_video"}:
            errors.append("task=text_to_video or image_to_video")
        if errors:
            required = ", ".join(errors)
            raise ValueError(
                "LingBot DMD checkpoint requires its dmd-8step inference recipe; "
                f"expected {required}."
            )

    def validate_refinement_request(
        self,
        request: dict[str, Any],
        *,
        frames: int,
        height: int,
        width: int,
    ) -> dict[str, Any]:
        # The refiner states its own target resolution, so the base geometry is
        # not consulted beyond the video-only frame check.
        _ = height, width
        if int(frames) <= 1:
            raise RuntimeError(
                "LingBot-Video refinement is video-only and requires frames>1; "
                f"got frames={int(frames)}."
            )
        if not self.supports_refiner():
            raise RuntimeError(
                "This LingBot-Video variant does not support the refinement stage."
            )
        if not self.has_refiner_weights():
            subfolder = str(
                getattr(self.model_config.params, "refiner_subfolder", "refiner")
                or "refiner"
            )
            raise RuntimeError(
                "LingBot-Video refinement requires a separate checkpoint under "
                f"'{Path(str(self.model_config.path)) / subfolder}'."
            )
        from mirai.core.models.lingbot_video.refiner import resolve_refiner_request

        return resolve_refiner_request(
            request, scheduler=str(request.get("scheduler") or "euler")
        )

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
        from mirai.core.models.lingbot_video.refiner import run_refine

        return run_refine(
            pipeline=self,
            refiner=self._refiner_assets(),
            base_latent=base_latent,
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=int(seed),
            height=int(request["height"]),
            width=int(request["width"]),
            steps=int(request["steps"]),
            cfg_scale=float(request["cfg_scale"]),
            shift=float(request["shift"]),
            t_thresh=float(request["t_thresh"]),
            sigma_tail_steps=int(request["sigma_tail_steps"]),
            scheduler=str(request["scheduler"]),
            device=str(device),
            dtype=dtype,
            conditioning=conditioning,
        )

    def has_refiner_weights(self) -> bool:
        return bool(self._refiner_assets().has_weights())

    def load_refiner(self, *, device: str, dtype: Any | None = None) -> None:
        if getattr(self, "_vsqa_policy", None) is not None:
            raise ValueError("Trainable VSQA does not support a separate LingBot refiner.")
        if getattr(self.transformer, "_mirai_basa_layout_factory", None) is not None:
            raise ValueError("BASA sparse attention does not support the LingBot refiner.")
        self._refiner_assets().load(
            device=device,
            dtype=dtype,
            residency=self.refiner_residency_request(),
            transformer_loader=self.load_refiner_transformer,
        )

    def refiner_residency_request(self) -> LingBotRefinerResidencyRequest | None:
        """Return the explicit inference residency policy for the refiner stage."""

        request = self._refiner_residency_request
        if request is not None and request.block_swap_transfer_strategy.strip().lower() in {
            "routed_experts",
            "split_block",
        }:
            return replace(request, block_swap_transfer_strategy="per_tensor")
        return request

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
        """Configure residency for the separate refiner without moving the base DiT."""

        enabled = (
            str(strategy).strip().lower() not in {"", "disabled", "none", "off"}
            and int(blocks_to_swap) > 0
        )
        self._refiner_residency_request = LingBotRefinerResidencyRequest(
            enabled=enabled,
            blocks_to_swap=max(0, int(blocks_to_swap)),
            mode=str(mode),
            block_residency_planner="uniform",
            block_swap_prefetch_depth=int(block_swap_prefetch_depth),
            block_residency_priority=str(block_residency_priority),
            block_swap_transfer_strategy=str(block_swap_transfer_strategy),
            offload_dir=(str(offload_dir) if offload_dir else None),
        )

    def release_refiner(self) -> None:
        if self._refiner is not None:
            self._refiner.release()
        self._expert_device_cache.clear()

    def release_base_transformer(self) -> None:
        """Move the base DiT off the compute device to free VRAM for the refiner.

        The refine flow calls this before ``load_refiner``. The base transformer
        remains on CPU, so refinement terminates the current denoising session.
        """
        if self._block_swap_manager is not None:
            self._block_swap_manager.release_device()
        self._expert_device_cache.clear()
        self.transformer.to(device=torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def refiner_forward(self, noisy_latents: Any, timesteps: Any, text_embeds: dict[str, Any]) -> Any:
        """One velocity forward through the loaded refiner DiT.

        Reuses the base forward's text-conditioning prep (the module-level
        ``_text_embeddings`` / ``_text_attention_mask`` / prefix-mask trim
        helpers) so the refiner sees identically-shaped conditioning; only the
        transformer weights differ. Timestep is ``sigma * 1000`` as upstream.
        """
        refiner = self._refiner_assets()
        if not refiner.loaded:
            raise RuntimeError(
                "LingBot-Video refiner is not loaded; call load_refiner() first."
            )
        config = refiner.transformer_config()
        latents = _as_lingbot_latents(noisy_latents, config, label="refiner_noisy_latents")
        timestep_tensor = as_latent_tensor(
            timesteps, dtype=latents.dtype, device=latents.device
        ).reshape(latents.shape[0])
        encoder_hidden_states = _text_embeddings(
            text_embeds,
            batch=int(latents.shape[0]),
            text_dim=int(config["text_dim"]),
            like=latents,
        )
        encoder_attention_mask = _text_attention_mask(
            text_embeds,
            batch=int(latents.shape[0]),
            like=latents,
        )
        encoder_hidden_states, encoder_attention_mask = _trim_encoder_states_to_prefix_mask(
            encoder_hidden_states,
            encoder_attention_mask,
        )
        set_lingbot_video_runtime_options(refiner.transformer, self._runtime_options)
        prediction = refiner.transformer(
            latents,
            timestep_tensor * 1000.0,
            encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            return_dict=False,
        )[0]
        _clear_router_runtime_state(refiner.transformer)
        return prediction

    def get_video_latent_layout(self) -> VideoLatentLayout:
        patch = _tuple_int(self.transformer_config.get("patch_size", (1, 2, 2)), length=3)
        _ = patch
        return VideoLatentLayout(
            latent_channels=int(self.transformer_config["in_channels"]),
            temporal_downsample=4,
            spatial_downsample=8,
            frame_count_modulus=4,
            frame_count_remainder=1,
            frame_count_rule="1 modulo 4 (4n+1)",
            request_spatial_multiple=16,
        )

    def apply_noise(self, clean_latents: Any, noise: Any, timesteps: Any) -> Any:
        clean = _as_lingbot_latents(
            clean_latents,
            self.transformer_config,
            label="clean_latents",
        )
        noise_tensor = _as_lingbot_latents(
            noise,
            self.transformer_config,
            label="noise",
            dtype=clean.dtype,
            device=clean.device,
        )
        timestep_tensor = as_latent_tensor(
            timesteps,
            dtype=clean.dtype,
            device=clean.device,
        ).reshape(clean.shape[0])
        shift: Any = float(self.model_config.params.flow_shift)
        if self._flow_shift_policy.enabled:
            shift = self._flow_shifts_for_latents(clean).to(
                dtype=timestep_tensor.dtype
            )
        return apply_rectified_flow_noise(
            clean_latents=clean,
            noise=noise_tensor.reshape(clean.shape),
            timesteps=timestep_tensor,
            shift=shift,
            timestep_eps=1e-5,
        )

    def _visual_token_count_from_latent_shape(
        self,
        latent_shape: tuple[int, ...],
    ) -> int:
        if len(latent_shape) != 5:
            raise ValueError(
                "LingBot-Video latent shape must be [batch, channels, frames, "
                "height, width]."
            )
        patch_t, patch_h, patch_w = (
            int(value) for value in self.transformer_config["patch_size"]
        )
        frames, height, width = (
            int(latent_shape[2]),
            int(latent_shape[3]),
            int(latent_shape[4]),
        )
        if (
            frames % patch_t != 0
            or height % patch_h != 0
            or width % patch_w != 0
        ):
            raise ValueError(
                "LingBot-Video latent dimensions must be divisible by the "
                "transformer patch size."
            )
        return (
            (frames // patch_t)
            * (height // patch_h)
            * (width // patch_w)
        )

    def _flow_shifts_for_latents(self, latents: Any) -> Any:
        token_count = self._visual_token_count_from_latent_shape(
            tuple(int(dim) for dim in latents.shape)
        )
        counts = torch.full(
            (int(latents.shape[0]),),
            token_count,
            device=latents.device,
            dtype=torch.int64,
        )
        return self._flow_shift_policy.shifts_for_token_counts(counts)

    def prepare_model_timesteps(self, timesteps: Any, *, latents: Any) -> Any:
        clean = _as_lingbot_latents(
            latents,
            self.transformer_config,
            label="clean_latents",
        )
        timestep_tensor = as_latent_tensor(
            timesteps,
            dtype=clean.dtype,
            device=clean.device,
        ).reshape(clean.shape[0])
        shifts: Any = float(self.model_config.params.flow_shift)
        if self._flow_shift_policy.enabled:
            shifts = self._flow_shifts_for_latents(clean).to(
                dtype=timestep_tensor.dtype
            )
        return shifted_sigma(
            clamp_timesteps(timestep_tensor, 1e-5),
            shifts,
        )

    def resolve_flow_shift_for_latent_shape(
        self,
        latent_shape: tuple[int, ...],
    ) -> float:
        token_count = self._visual_token_count_from_latent_shape(latent_shape)
        return self._flow_shift_policy.shift_for_token_count(token_count)

    def compute_target(self, noise: Any, clean_latents: Any, timesteps: Any) -> Any:
        _ = timesteps
        clean = _as_lingbot_latents(
            clean_latents,
            self.transformer_config,
            label="clean_latents",
        )
        noise_tensor = _as_lingbot_latents(
            noise,
            self.transformer_config,
            label="noise",
            dtype=clean.dtype,
            device=clean.device,
        )
        return rectified_flow_target(noise=noise_tensor.reshape(clean.shape), clean_latents=clean)

    def sage_alignment_layers(self) -> tuple[tuple[str, Any], ...]:
        return tuple(
            (name, module)
            for name, module in self.transformer.named_modules()
            if isinstance(module, LingBotVideoSparseMoeBlock)
        )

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

    def forward(
        self,
        noisy_latents: Any,
        timesteps: Any,
        text_embeds: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        routing_guidance_latents = kwargs.pop("routing_guidance_latents", None)
        loss_mask_input = kwargs.pop("loss_mask", None)
        self._last_balance_gradient_probe = None
        self._last_token_mask_plan = None
        latents = _as_lingbot_latents(
            noisy_latents,
            self.transformer_config,
            label="noisy_latents",
        )
        if routing_guidance_latents is not None:
            routing_guidance_latents = _as_lingbot_latents(
                routing_guidance_latents,
                self.transformer_config,
                label="routing_guidance_latents",
                dtype=latents.dtype,
                device=latents.device,
            )
            if tuple(routing_guidance_latents.shape) != tuple(latents.shape):
                raise ValueError(
                    "routing_guidance_latents must match noisy_latents shape."
                )
        _ = kwargs
        timestep_tensor = as_latent_tensor(
            timesteps,
            dtype=latents.dtype,
            device=latents.device,
        ).reshape(latents.shape[0])
        encoder_hidden_states = _text_embeddings(
            text_embeds,
            batch=int(latents.shape[0]),
            text_dim=int(self.transformer_config["text_dim"]),
            like=latents,
        )
        encoder_attention_mask = _text_attention_mask(
            text_embeds,
            batch=int(latents.shape[0]),
            like=latents,
        )
        encoder_hidden_states, encoder_attention_mask = _trim_encoder_states_to_prefix_mask(
            encoder_hidden_states,
            encoder_attention_mask,
        )
        # ``forward`` receives the model-conditioning coordinate. Both constant
        # and dynamic training paths pass post-shift sigma, as do inference
        # solvers, so downstream timestep-aware policies must consume it as-is.
        runtime_sigmas = timestep_tensor.detach().float().clamp(1e-5, 1.0 - 1e-5)
        timestep_adapter_stats = self._sync_timestep_adapter_masks(
            timestep_tensor,
            sigmas=runtime_sigmas,
        )
        if self._timestep_capacity_policy.enabled:
            self._expert_choice_runtime_sigmas = runtime_sigmas
            self._expert_choice_runtime_flow_shifts = (
                self._flow_shifts_for_latents(latents)
                if self._flow_shift_policy.enabled
                else None
            )
        token_mask_plan = None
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
                pf, ph, pw = (int(v) for v in self.transformer.config.patch_size)
                batch_sz, _c, t_dim, h_dim, w_dim = (int(v) for v in latents.shape)
                grid_shape = (t_dim // pf, h_dim // ph, w_dim // pw)
                protected_mask = None
                supervised_mask = None
                if isinstance(loss_mask_input, torch.Tensor) and loss_mask_input.ndim == 5:
                    protected_mask, supervised_mask = derive_patch_masks_from_latent_loss_mask(
                        loss_mask_input,
                        grid_shape=grid_shape,
                        patch_size=(pf, ph, pw),
                    )
                text_valid = (
                    int(encoder_attention_mask.sum().item())
                    if encoder_attention_mask is not None
                    else int(batch_sz * encoder_hidden_states.shape[1])
                )
                gen = getattr(self, "_maskdit_generator", None)
                candidate_plan = build_token_mask_plan(
                    batch_size=batch_sz,
                    grid_shape=grid_shape,
                    patch_size=(pf, ph, pw),
                    mask_ratio=eff_ratio,
                    protected_token_mask=protected_mask,
                    supervised_token_mask=supervised_mask,
                    conditioning_token_counts={"text": text_valid},
                    generator=gen,
                    device=latents.device,
                )
                if candidate_plan.active:
                    token_mask_plan = candidate_plan
                    self._last_token_mask_plan = token_mask_plan
        # Global-batch load balancing: prime each router with the load fraction
        # accumulated through prior micro-batches of this window (None on the
        # first). This serves the aggressive-checkpoint path, which computes the
        # aux term inline during the forward. Inert unless scope='global_batch'.
        self._global_batch_prime_injected_fractions()
        transformer_kwargs: dict[str, Any] = {
            "encoder_attention_mask": encoder_attention_mask,
            "routing_guidance_states": routing_guidance_latents,
            "return_dict": False,
        }
        if token_mask_plan is not None:
            transformer_kwargs["token_mask_plan"] = token_mask_plan
        prediction = self.transformer(
            latents,
            timestep_tensor * 1000.0,
            encoder_hidden_states,
            **transformer_kwargs,
        )[0]
        # Fold this micro-batch's dispatch counts into the window and refresh the
        # injected fraction so the standard (post-forward) aux collection below
        # reads the accumulated-through-current load. Inert in microbatch scope.
        self._global_batch_accumulate_and_inject()
        if not self.transformer.training:
            # Inference forwards skip the training telemetry below (routing
            # stats, aux terms, stability metrics): it costs hundreds of
            # GPU->CPU `.item()` syncs per forward and nothing in the denoise
            # loop consumes it. Training telemetry remains enabled below.
            #
            # Capture before clearing the router's transient assignment state.
            if self._inference_routing_telemetry:
                self._capture_inference_routing_trace(timestep_tensor)
            self._last_auxiliary_losses = {}
            self._last_diagnostics = {}
            _clear_router_runtime_state(self.transformer)
            return prediction
        routing_loads = {}
        sample_loads = []
        routing = _routing_stats(self.transformer, loads=routing_loads, sample_loads=sample_loads)
        if self._moe_bias_update_rate > 0.0:
            for name, counts in _router_assignment_counts(self.transformer, routing_loads).items():
                previous = self._pending_router_loads.get(name)
                self._pending_router_loads[name] = (
                    counts if previous is None else previous + counts
                )
        coverage_metrics = _expert_choice_coverage_metrics(
            self.transformer,
            alarm_threshold=self._expert_choice_coverage_alarm_threshold,
        )
        balance_terms, z_terms, z_weights = _collect_router_auxiliary_terms(
            self.transformer
        )
        self._last_auxiliary_losses = _weighted_router_auxiliary_losses(
            balance_terms,
            z_terms,
            load_balance_weight=self._moe_aux_loss_weight,
            z_loss_weight=self._moe_router_z_loss_weight,
            z_loss_weights=z_weights,
        )
        if self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"}:
            self._last_auxiliary_losses["moe_cache_aware_joint_aux"] = torch.stack(
                _joint_cache_auxiliary_terms(self.transformer)
            ).mean()
        balance_gradient_objectives: dict[str, Any] = {}
        if self._balance_gradient_ratio_enabled and balance_terms:
            balance_gradient_objectives["load_balance"] = (
                torch.stack(balance_terms).mean() * self._moe_aux_loss_weight
            )
        similarity_terms: list[Any] = []
        combination_usage: dict[str, dict[str, Any]] = {}
        if self._moe_router_similarity_loss_weight != 0.0:
            similarity_terms, combination_usage = _router_similarity_terms(
                self.transformer
            )
        if similarity_terms:
            self._last_auxiliary_losses["moe_router_similarity"] = (
                torch.stack(similarity_terms).mean()
                * self._moe_router_similarity_loss_weight
            )
        if self._moe_spatiotemporal_routing_weight != 0.0:
            patch_t, patch_h, patch_w = (
                int(value) for value in self.transformer_config["patch_size"]
            )
            grid = (
                int(latents.shape[2]) // patch_t,
                int(latents.shape[3]) // patch_h,
                int(latents.shape[4]) // patch_w,
            )
            video_tokens = grid[0] * grid[1] * grid[2]
            text_lengths = (
                encoder_attention_mask.sum(dim=-1).detach().long().cpu().tolist()
                if encoder_attention_mask is not None
                else [int(encoder_hidden_states.shape[1])] * int(latents.shape[0])
            )
            offsets: list[int] = []
            cursor = 0
            for text_length in text_lengths:
                offsets.append(cursor)
                cursor += video_tokens + int(text_length)
            spatial_terms = _spatiotemporal_routing_terms(
                self.transformer,
                video_offsets=tuple(offsets),
                grid=grid,
                max_edges=self._moe_spatiotemporal_routing_max_edges,
            )
            if spatial_terms:
                self._last_auxiliary_losses["moe_spatiotemporal_routing"] = (
                    torch.stack(spatial_terms).mean()
                    * self._moe_spatiotemporal_routing_weight
                )
        if self._phi_balance_controller is not None:
            phi_terms = _phi_balance_auxiliary_terms(
                self.transformer, self._phi_balance_controller
            )
            if phi_terms:
                self._last_auxiliary_losses["moe_phi_balance"] = (
                    torch.stack(phi_terms).mean() * self._moe_phi_balance_weight
                )
                if self._balance_gradient_ratio_enabled:
                    balance_gradient_objectives["phi_balance"] = (
                        self._last_auxiliary_losses["moe_phi_balance"]
                    )
        self._last_auxiliary_losses.update(
            self._router_specialization_runtime.auxiliary_losses(self.transformer)
        )
        self._last_auxiliary_losses.update(
            self._intermediate_specialization_runtime.auxiliary_losses(
                self.transformer
            )
        )
        prototypical_terms = collect_prototypical_routing_losses(self.transformer)
        if prototypical_terms:
            # The source attaches one RCL term to every MoE block, so the model
            # objective is their sum rather than their layer mean.
            self._last_auxiliary_losses["moe_routing_contrastive"] = torch.stack(
                prototypical_terms
            ).sum()
        if self._dispersive_loss_runtime is not None:
            self._last_auxiliary_losses.update(
                self._dispersive_loss_runtime.auxiliary_losses(self.transformer)
            )
        if self._simbal_runtime is not None:
            self._last_auxiliary_losses.update(
                self._simbal_runtime.auxiliary_losses()
            )
        if self._expert_output_orthogonality_capture is not None:
            self._last_auxiliary_losses.update(
                _orthogonality_losses(
                    self.transformer, self._expert_output_orthogonality_capture,
                    weight=self._moe_expert_orthogonality_loss_weight,
                )
            )
        # Raw (unweighted) per-step aux VALUES for telemetry -- emitted even
        # when the corresponding loss weights are 0.
        # Detached: never touches the loss graph, defaults stay bit-identical.
        metrics = [torch.stack(terms).mean().detach().float() for terms in (balance_terms, z_terms) if terms]
        values = iter(torch.stack(metrics).cpu().tolist() if metrics else ())
        moe_balance_raw = next(values) if balance_terms else None
        moe_z_raw = next(values) if z_terms else None
        # Stochastic expert-subset router-consistency loss (opt-in; only present
        # when a KL weight is set AND the router is trainable). Rides the same
        # auxiliary-loss seam as the balance/z terms -> added to the total loss.
        subset_kl_terms = [
            module.training_subset_kl
            for module in self.transformer.modules()
            if isinstance(module, LingBotVideoRouter)
            and getattr(module, "training_subset_kl", None) is not None
        ]
        if subset_kl_terms:
            self._last_auxiliary_losses = dict(self._last_auxiliary_losses)
            self._last_auxiliary_losses["moe_subset_router_kl"] = torch.stack(
                subset_kl_terms
            ).mean()
        distillation_terms = collect_lingbot_router_distillation_terms(self.transformer)
        if distillation_terms:
            self._last_auxiliary_losses["moe_router_distillation"] = torch.stack(
                distillation_terms
            ).mean()
        routing_summary = summarize_routing_stats(
            routing,
            include_expert_vectors=False,
        )
        # Routing-stability metrics (cheap, detached): entropy / utilization CV /
        # top-1 monopoly / KL vs a step-0 snapshot, plus the subset headline
        # (unique experts touched per layer per step).
        stability_metrics = self._routing_stability_metrics(routing_loads)
        if (
            self._router_temperature_controller is not None
            and "moe_routing_entropy" in stability_metrics
        ):
            self._router_temperature_controller.observe_entropy(
                stability_metrics["moe_routing_entropy"],
                training=True,
            )
        affinity_hit_rates = [
            float(module.last_dataset_affinity_hit_rate)
            for module in self.transformer.modules()
            if isinstance(module, LingBotVideoRouter)
            and getattr(module, "last_dataset_affinity_hit_rate", None) is not None
        ]
        routing_summary["diffusion_timestep_buckets"] = summarize_timestep_counts(
            sample_loads, timestep_tensor.detach().float().reshape(-1).cpu()
        )
        if combination_usage:
            routing_summary["expert_combination_usage"] = combination_usage
        self._last_diagnostics = {"moe_routing": routing_summary}
        if moe_balance_raw is not None:
            self._last_diagnostics["moe_balance_loss"] = moe_balance_raw
        if moe_z_raw is not None:
            self._last_diagnostics["moe_z_loss"] = moe_z_raw
        if timestep_adapter_stats is not None:
            self._last_diagnostics["timestep_adapter"] = timestep_adapter_stats
        for key, value in stability_metrics.items():
            self._last_diagnostics[key] = value
        for key, value in chain_of_experts_metrics(self.transformer).items():
            self._last_diagnostics[key] = value
        if self._dispersive_loss_runtime is not None:
            self._last_diagnostics.update(
                self._dispersive_loss_runtime.diagnostics()
            )
        if self._simbal_runtime is not None:
            self._last_diagnostics.update(self._simbal_runtime.diagnostics())
        if self._selective_sinkhorn_controller is not None:
            self._last_diagnostics.update(
                self._selective_sinkhorn_controller.diagnostics()
            )
        if self._prototypical_routing_spec is not None:
            self._last_diagnostics.update(
                prototypical_routing_diagnostics(self.transformer)
            )
        if self._mixture_of_depths_spec is not None:
            self._last_diagnostics.update(
                mixture_of_depths_diagnostics(self.transformer)
            )
        if self._router_temperature_controller is not None:
            self._last_diagnostics["moe_router_temperature"] = (
                self._router_temperature_controller.scheduled_temperature()
            )
            self._last_diagnostics["moe_router_temperature_frozen"] = float(
                self._router_temperature_controller.annealing_frozen
            )
        if self._progressive_sparsification_policy is not None:
            self._last_diagnostics["moe_progressive_sparsification_early"] = float(
                self._progressive_sparsification_policy.is_early(
                    step=self._progressive_sparsification_step
                )
            )
            self._last_diagnostics["moe_active_experts_per_token_mean"] = (
                sum(int(router.top_k) for router in self._moe_router_modules)
                / max(1, len(self._moe_router_modules))
            )
        if self._moe_balance_loss_schedule is not None:
            self._last_diagnostics["moe_balance_loss_exploration"] = float(
                self._moe_balance_loss_schedule.is_exploration(
                    step=self._moe_balance_loss_step
                )
            )
            self._last_diagnostics["moe_balance_loss_effective_weight"] = float(
                self._moe_aux_loss_weight
            )
        for key, value in coverage_metrics.items():
            self._last_diagnostics[key] = value
        if self._routing_health_enabled:
            for key, value in self._routing_health_metrics(
                timestep_tensor=timestep_tensor,
                latent_shape=tuple(int(dim) for dim in latents.shape),
            ).items():
                self._last_diagnostics[key] = value
        if affinity_hit_rates:
            self._last_diagnostics["moe_dataset_affinity_hit_rate"] = sum(
                affinity_hit_rates
            ) / len(affinity_hit_rates)
        if self._balance_gradient_ratio_enabled:
            self._last_balance_gradient_probe = _build_balance_gradient_probe(
                self.transformer,
                objectives=balance_gradient_objectives,
            )
        _clear_router_runtime_state(self.transformer)
        return prediction

    def _routing_stability_metrics(self, loads: dict[str, Any] | None = None) -> dict[str, float]:
        """Per-step routing-stability scalars from already-collected router loads.

        Entropy (of the per-expert assignment distribution), utilization CV,
        top-1 monopoly (max assignment fraction), KL vs a step-0 snapshot, and
        the subset headline ``moe_step_unique_experts`` (mean unique experts
        touched per layer). Detached -- never touches the loss graph. Absent when
        no router has produced a selection this forward.
        """
        entropies: list[float] = []
        cvs: list[float] = []
        monopolies: list[float] = []
        kls: list[float] = []
        uniques: list[float] = []
        canary_l2s: list[float] = []
        canary_sums: list[float] = []
        canary_peaks: list[int] = []
        canary_micro_vios: list[float] = []
        canary_global_vios: list[float] = []
        canary_flip_rates: list[float] = []
        canary_flip_ties: list[float] = []
        capture = self._routing_step0_snapshot is None
        snapshot: dict[str, Any] = {} if capture else self._routing_step0_snapshot
        for name, module in self.transformer.named_modules():
            if not isinstance(module, LingBotVideoRouter):
                continue
            indices = getattr(module, "last_top_indices", None)
            if indices is None:
                continue
            counts = loads.get(name) if loads is not None else None
            if counts is None:
                counts = active_assignment_counts(
                    indices, int(module.num_experts), getattr(module, "last_route_active_mask", None)
                )[0]
            if self._routing_canaries_enabled:
                canary_peaks.append(int(counts.max().item()))
                canary_micro_vios.append(load_max_violation(counts))
                combine_weights = getattr(module, "last_top_scores", None)
                if combine_weights is not None:
                    combine = combine_weight_scale_metrics(combine_weights)
                    canary_l2s.append(combine["moe_combine_weight_l2_norm"])
                    canary_sums.append(combine["moe_combine_weight_sum"])
                logits = getattr(module, "training_logits", None)
                fp32_ref_logits = getattr(module, "training_logits_fp32_reference", None)
                if logits is not None and fp32_ref_logits is not None:
                    flip = fp32_routing_flip_rate(
                        logits,
                        fp32_ref_logits,
                        top_k=int(indices.shape[1]),
                        bias=getattr(module, "e_score_correction_bias", None),
                    )
                    canary_flip_rates.append(flip["moe_fp32_routing_flip_rate"])
                    canary_flip_ties.append(flip["tie_fraction"])
                accumulator = self._routing_canary_load_accumulator
                if accumulator is not None and accumulator.has(name):
                    try:
                        canary_global_vios.append(
                            accumulator.max_violations(name)["moe_max_vio_global"]
                        )
                    except KeyError:
                        pass
            counts = counts.float()
            total = counts.sum().clamp_min(1.0)
            dist = counts / total
            probs = dist.clamp_min(1e-12)
            entropies.append(float(-(dist * probs.log()).sum()))
            mean = dist.mean().clamp_min(1e-20)
            cvs.append(float(dist.std(unbiased=False) / mean))
            monopolies.append(float(dist.max()))
            # Logical assignments can differ from physical transfers on cache hits.
            uniques.append(float((counts > 0).sum()))
            if capture:
                snapshot[name] = dist.detach() if dist.device.type == "cpu" else dist.detach().cpu()
            else:
                ref = snapshot.get(name)
                if ref is not None:
                    ref = ref.to(device=dist.device, dtype=dist.dtype)
                    kl = (dist * (dist.clamp_min(1e-12).log()
                                  - ref.clamp_min(1e-12).log())).sum()
                    kls.append(float(kl))
            if self._selection_margin_probe is not None:
                scores = getattr(module, "last_scores", None)
                if scores is not None and int(scores.shape[0]) == int(indices.shape[0]):
                    self._selection_margin_probe.observe(
                        scores, top_k=int(indices.shape[1])
                    )
        if capture and snapshot:
            self._routing_step0_snapshot = snapshot
        if not entropies:
            return {}
        metrics = {
            "moe_routing_entropy": float(sum(entropies) / len(entropies)),
            "moe_utilization_cv": float(sum(cvs) / len(cvs)),
            "moe_top1_monopoly": float(sum(monopolies) / len(monopolies)),
            "moe_step_unique_experts": float(sum(uniques) / len(uniques)),
        }
        if kls:
            metrics["moe_routing_kl_vs_step0"] = float(sum(kls) / len(kls))
        if self._selection_margin_probe is not None:
            metrics.update(
                self._selection_margin_probe.summary(
                    include_selection_margin=self._selection_margin_enabled,
                    include_gate_sharpness=self._routing_canaries_enabled,
                )
            )
        if self._routing_canaries_enabled:
            observer_rows = [
                observer.summary()
                for observer in self._routing_canary_output_observers.values()
            ]
            observer_keys = sorted(
                {key for row in observer_rows for key in row}
            )
            for key in observer_keys:
                values = [float(row[key]) for row in observer_rows if key in row]
                if values:
                    metrics[key] = float(sum(values) / len(values))
            if canary_l2s:
                metrics["moe_combine_weight_l2_norm"] = float(
                    sum(canary_l2s) / len(canary_l2s)
                )
            if canary_sums:
                metrics["moe_combine_weight_sum"] = float(
                    sum(canary_sums) / len(canary_sums)
                )
            if canary_peaks:
                metrics["moe_max_tokens_per_expert"] = float(max(canary_peaks))
            if canary_micro_vios:
                metrics["moe_max_vio_microbatch"] = float(max(canary_micro_vios))
            if canary_global_vios:
                metrics["moe_max_vio_global"] = float(max(canary_global_vios))
            if canary_flip_rates:
                metrics["moe_fp32_routing_flip_rate"] = float(
                    sum(canary_flip_rates) / len(canary_flip_rates)
                )
            if canary_flip_ties:
                metrics["moe_fp32_routing_tie_fraction"] = float(
                    sum(canary_flip_ties) / len(canary_flip_ties)
                )
        return metrics

    def _routing_health_metrics(
        self,
        *,
        timestep_tensor: Any | None = None,
        latent_shape: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        metrics = collect_lingbot_routing_health(
            self.transformer,
            deadlock_tracker=self._deadlock_tracker,
            drift_tracker=self._router_drift_tracker,
            training=bool(self.transformer.training),
            timesteps=timestep_tensor,
            latent_shape=latent_shape,
        )
        metrics.update(
            collect_lingbot_attention_monitoring(
                self.transformer,
                monitor=self._preemptive_attention_monitor,
                training=bool(self.transformer.training),
            )
        )
        return metrics

    def _sync_timestep_adapter_masks(
        self,
        timestep_tensor: Any,
        *,
        sigmas: Any | None = None,
    ) -> dict[str, Any] | None:
        """Distribute per-batch timestep-axis rank masks to adapter modules.

        Post-shift sigma via the SAME ``shifted_sigma(clamp(t, 1e-5), shift)``
        used by ``apply_noise``, so the T-LoRA schedule and the timestep band
        act on the coordinate AFTER flow_shift. No-op (None) when the policy
        is the default, adapter masks remain disabled.
        """
        policy = self._timestep_adapter_policy
        if policy is None or self._lora_report is None:
            return None
        if sigmas is None:
            sigmas = shifted_sigma(
                clamp_timesteps(timestep_tensor.detach().float(), 1e-5),
                float(self.model_config.params.flow_shift),
            )
        rank = int(self._lora_report.rank)
        # Non-differentiable schedule/band mask: applied as a
        # plain buffer, checkpoint-safe exactly like tlora/bands.
        mask = per_sample_rank_mask(sigmas, rank=rank, policy=policy)
        uniform = mask.amin(dim=0)
        set_lora_timestep_rank_masks(self._timestep_adapter_modules, mask, uniform)
        gate_stats: dict[str, float] = {}
        tc_gate = getattr(self, "_tc_gate", None)
        if tc_gate is not None:
            # TC-LoRA: distribute the gate PROVIDER (hypernet + detached sigma),
            # NOT a precomputed differentiable mask. Each adapter recomputes the
            # gate g(sigma) inside its own forward, so under gradient
            # checkpointing every recomputed block owns a segment-local gate
            # subgraph -- this avoids backwarding the one shared hypernet subgraph
            # once per checkpoint segment (the double-backward crash) while
            # gradient still reaches the hypernet. Telemetry uses a detached gate.
            set_lora_tc_gate(
                self._timestep_adapter_modules, tc_gate, sigmas.detach()
            )
            gate_stats = gate_summary(tc_gate(sigmas).detach())
        else:
            set_lora_tc_gate(self._timestep_adapter_modules, None, None)
        active_fraction = mask.sum(dim=1) / float(rank)
        band_gate = (mask.amax(dim=1) > 0.0).float()
        stats: dict[str, Any] = {
            "sigma": [float(v) for v in sigmas.detach().cpu().tolist()],
            "active_rank_fraction": [
                float(v) for v in active_fraction.detach().cpu().tolist()
            ],
            "band_gate": [float(v) for v in band_gate.detach().cpu().tolist()],
            "uniform_active_rank": int(
                (uniform.detach() > 0.0).sum().cpu().item()
            ),
        }
        stats.update(gate_stats)
        return stats

    def validate_config(self, config: TrainingConfig) -> list[str]:
        params = config.model.params
        errors: list[str] = []
        if self._vsqa_training and (
            str(config.adapter.type).strip().lower() != "lora"
            or str(config.model.attention_backend).strip().lower() != "auto"
            or bool(config.training.compile) or bool(params.moe_fused_qkv_linear)
            or bool(config.training.lazy_sparse_attention_backward)
            or bool(config.training.ema_enabled) or bool(config.training.posthoc_ema_enabled)
            or str(config.training.backward_compaction_mode).strip().lower() != "off"
        ):
            errors.append("Trainable VSQA requires LoRA and unfused, uncompiled auto attention without EMA or alternate backward policies.")
        if self._vsqa_inference and (
            str(config.adapter.type).strip().lower() != "lora"
            or bool(config.training.compile) or bool(params.moe_fused_qkv_linear)
            or bool(config.training.lazy_sparse_attention_backward)
        ):
            errors.append("VSQA inference requires LoRA, unfused QKV, eager execution, and no lazy backward policy.")
        variant = str(params.variant).strip().lower()
        if variant not in VALID_VARIANTS:
            errors.append(
                f"Unsupported LingBot-Video variant '{params.variant}'. "
                f"Expected one of: {', '.join(sorted(VALID_VARIANTS))}."
            )
        strategy_type = str(config.strategy.type).strip().lower()
        if strategy_type not in SUPPORTED_STRATEGIES:
            errors.append(
                f"Unsupported LingBot-Video strategy '{config.strategy.type}'. "
                f"Expected one of: {', '.join(sorted(SUPPORTED_STRATEGIES))}."
            )
        if int(self.transformer_config.get("num_experts", 0)) <= 1:
            errors.append("LingBot-Video requires transformer num_experts > 1.")
        if int(self.transformer_config.get("num_experts_per_tok", 0)) <= 0:
            errors.append("LingBot-Video requires num_experts_per_tok > 0.")
        if self._chain_of_experts_enabled:
            native_hidden = int(self.transformer_config.get("hidden_size", 0))
            native_experts = int(self.transformer_config.get("num_experts", 0))
            if self._moe_routing_mode != "token_choice":
                errors.append("Chain-of-Experts requires token-choice routing.")
            if str(config.adapter.type).strip().lower() != "lora":
                errors.append(
                    "Chain-of-Experts requires adapter.type='lora'."
                )
            if not 1 <= self._chain_router_rank <= min(
                native_hidden,
                native_experts,
            ):
                errors.append(
                    "model.params.moe_chain_router_rank must be in "
                    "[1, min(native hidden size, native expert count)]."
                )
            if self._lightweight_expert_count > 0:
                errors.append(
                    "Chain-of-Experts cannot compose with lightweight "
                    "experts."
                )
            if float(params.moe_spatiotemporal_routing_weight) != 0.0:
                errors.append(
                    "Chain-of-Experts cannot compose with the "
                    "single-pass spatiotemporal routing objective."
                )
        if self._expert_choice_timestep_weight > 0.0:
            if self._moe_routing_mode != "expert_choice":
                errors.append(
                    "Decoupled routing requires expert-choice routing."
                )
            if str(config.adapter.type).strip().lower() != "lora":
                errors.append(
                    "Decoupled routing requires adapter.type='lora'."
                )
        if self._lightweight_expert_count > 0:
            physical_experts = int(
                self.transformer_config.get("num_experts", 0)
            )
            if not (
                1
                <= self._lightweight_top_k
                <= physical_experts + self._lightweight_expert_count
            ):
                errors.append(
                    "model.params.moe_lightweight_top_k must be in "
                    "[1, native num_experts + all lightweight experts]."
                )
            if str(config.adapter.type).strip().lower() != "lora":
                errors.append(
                    "Lightweight experts require adapter.type='lora'."
                )
            if self._moe_routing_mode != "token_choice":
                errors.append(
                    "Lightweight experts require token-choice routing."
                )
            if self._moe_balance_scope != "microbatch":
                errors.append(
                    "Lightweight experts require "
                    "moe_balance_scope='microbatch'."
                )
            if float(params.expert_subset_fraction) != 1.0:
                errors.append(
                    "Lightweight experts cannot be combined with "
                    "stochastic expert-subset routing."
                )
            if int(params.moe_dynamic_topk_min) != 0:
                errors.append(
                    "Lightweight experts cannot be combined with "
                    "compute-budgeted dynamic top-k."
                )
            if float(params.moe_bias_update_rate) != 0.0:
                errors.append(
                    "Lightweight experts require moe_bias_update_rate=0; "
                    "their compute-budget controller uses a distinct update rule."
                )
            if str(config.dataset.moe_routing.specialization_mode) != "emergent":
                errors.append(
                    "Lightweight experts cannot be combined with dataset "
                    "routing affinity."
                )
            for policy_name in ("diversity_routing", "expert_dropout"):
                options = config.training.policy_options.get(policy_name, {})
                if bool(options.get("enabled", False)):
                    errors.append(
                        "Lightweight experts cannot be combined with "
                        f"training policy '{policy_name}'."
                    )
            incompatible_losses = {
                "moe_router_similarity_loss_weight": (
                    params.moe_router_similarity_loss_weight
                ),
                "moe_spatiotemporal_routing_weight": (
                    params.moe_spatiotemporal_routing_weight
                ),
                "moe_phi_balance_weight": params.moe_phi_balance_weight,
                "moe_router_variance_loss_weight": (
                    params.moe_router_variance_loss_weight
                ),
                "moe_expert_orthogonality_loss_weight": (
                    params.moe_expert_orthogonality_loss_weight
                ),
                "moe_swiglu_specialization_loss_weight": (
                    params.moe_swiglu_specialization_loss_weight
                ),
                "moe_cross_layer_coupling_loss_weight": (
                    params.moe_cross_layer_coupling_loss_weight
                ),
            }
            enabled_losses = sorted(
                name
                for name, value in incompatible_losses.items()
                if float(value) != 0.0
            )
            if enabled_losses:
                errors.append(
                    "Lightweight experts cannot be combined with "
                    + ", ".join(enabled_losses)
                    + "."
                )
        if self._adjugate_experts_enabled:
            native_experts = int(
                self.transformer_config.get("num_experts", 0)
            )
            groups = int(self._adjugate_expert_groups)
            if (
                groups <= 0
                or groups > native_experts
                or native_experts % groups != 0
            ):
                errors.append(
                    "model.params.moe_adjugate_expert_groups must divide "
                    f"the native expert count ({native_experts})."
                )
            elif float(self._adjugate_expert_scale) > (
                float(groups) / float(native_experts)
            ):
                errors.append(
                    "model.params.moe_adjugate_expert_scale must be <= "
                    "moe_adjugate_expert_groups / native num_experts "
                    f"({float(groups) / float(native_experts):g})."
                )
            if int(self._adjugate_expert_intermediate_size) <= 0:
                errors.append(
                    "model.params.moe_adjugate_expert_intermediate_size "
                    "must be > 0."
                )
        if self._moe_aux_loss_type not in {"disabled", "global", "sequence"}:
            errors.append(
                "model.params.moe_aux_loss_type must be one of: "
                "model_native, disabled, global, sequence."
            )
        if float(params.moe_aux_loss_weight) < 0.0:
            errors.append("model.params.moe_aux_loss_weight must be >= 0.")
        if float(params.moe_router_z_loss_weight) < 0.0:
            errors.append("model.params.moe_router_z_loss_weight must be >= 0.")
        if float(params.moe_router_similarity_loss_weight) < 0.0:
            errors.append(
                "model.params.moe_router_similarity_loss_weight must be >= 0."
            )
        if float(params.moe_spatiotemporal_routing_weight) < 0.0:
            errors.append(
                "model.params.moe_spatiotemporal_routing_weight must be >= 0."
            )
        if int(params.moe_spatiotemporal_routing_max_edges) <= 0:
            errors.append(
                "model.params.moe_spatiotemporal_routing_max_edges must be > 0."
            )
        native_top_k = int(self.transformer_config.get("num_experts_per_tok", 0))
        dynamic_min = int(params.moe_dynamic_topk_min)
        dynamic_average = float(params.moe_dynamic_topk_average)
        if dynamic_min < 0:
            errors.append("model.params.moe_dynamic_topk_min must be >= 0.")
        if dynamic_min == 0 and dynamic_average != 0.0:
            errors.append(
                "model.params.moe_dynamic_topk_average must be 0 when dynamic "
                "top-k is disabled."
            )
        if dynamic_min > 0 and not (
            dynamic_min <= dynamic_average <= native_top_k
        ):
            errors.append(
                "Dynamic top-k requires moe_dynamic_topk_min <= "
                "moe_dynamic_topk_average <= experts_per_token."
            )
        if self._moe_routing_mode == "expert_choice" and dynamic_min > 0:
            errors.append(
                "Expert-Choice routing cannot be combined with token-choice dynamic top-k."
            )
        if float(params.moe_bias_update_rate) < 0.0:
            errors.append("model.params.moe_bias_update_rate must be >= 0.")
        hidden = int(self.transformer_config.get("hidden_size", 0))
        heads = int(self.transformer_config.get("num_attention_heads", 0))
        if hidden <= 0 or heads <= 0 or hidden % heads != 0:
            errors.append("LingBot-Video hidden_size must be divisible by num_attention_heads.")
        layout = self.get_video_latent_layout()
        for frame_bucket in list(getattr(config.dataset, "frame_buckets", []) or []):
            _append_layout_request_error(
                errors,
                layout=layout,
                field=f"dataset.frame_buckets[{int(frame_bucket)}]",
                frame_count=int(frame_bucket),
                height=16,
                width=16,
            )
        for resolution in list(getattr(config.dataset, "bucket_resolutions", []) or []):
            try:
                height, width = _parse_dataset_bucket_resolution(resolution)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"dataset.bucket_resolutions contains invalid value: {exc}")
                continue
            _append_layout_request_error(
                errors,
                layout=layout,
                field=f"dataset.bucket_resolutions[{resolution}]",
                frame_count=1,
                height=height,
                width=width,
            )
        if int(config.logging.sample_every_n_steps) > 0:
            _append_layout_request_error(
                errors,
                layout=layout,
                field="logging.sample_frame_count",
                frame_count=int(config.logging.sample_frame_count),
                height=16,
                width=16,
            )
            try:
                resolution = _parse_resolution_pair(config.logging.sample_resolution)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"logging.sample_resolution is invalid: {exc}")
            else:
                if resolution is not None:
                    width, height = resolution
                    _append_layout_request_error(
                        errors,
                        layout=layout,
                        field="logging.sample_resolution",
                        frame_count=1,
                        height=height,
                        width=width,
                    )
        return errors

    def _vsqa_gates(self) -> dict[str, Any]:
        if self._vsqa_policy is None:
            return {}
        from mirai.core.models.nvfp4_sparse_attention import VSQACoarseGate

        return {name: module for name, module in self.transformer.named_modules()
                if isinstance(module, VSQACoarseGate)}

    def _enable_vsqa_gate_training(self) -> None:
        if not self._vsqa_training:
            return
        for gate in self._vsqa_gates().values():
            for parameter in gate.parameters():
                parameter.requires_grad_(True)

    def supports_vsqa_training_progress(self) -> bool:
        return self._vsqa_training

    def set_vsqa_training_progress(self, *, step: int) -> None:
        if self._vsqa_policy is None:
            return
        self._vsqa_policy.stage(step)
        self.transformer._mirai_vsqa_step = step

    def _vsqa_policy_lineage(self) -> dict[str, Any]:
        policy = self._vsqa_policy
        return {"cube": list(policy.cube), "sparsity": policy.sparsity,
                "quant_start_step": policy.quant_start_step,
                "sparse_start_step": policy.sparse_start_step,
                "max_score_elements": policy.max_score_elements}

    def _export_vsqa_training_state(self) -> dict[str, Any]:
        state = {"version": self._vsqa_checkpoint_version, "policy": self._vsqa_policy_lineage(),
                 "step": self.transformer._mirai_vsqa_step,
                 "gates": {name: {key: value.detach().cpu().clone()
                                   for key, value in gate.state_dict().items()}
                           for name, gate in self._vsqa_gates().items()}}
        if self._vsqa_checkpoint_version == 2:
            state["base_fingerprint"] = self._vsqa_base_fingerprint
        return state

    def _validate_vsqa_training_state(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if self._vsqa_policy is None:
            if "vsqa_training" in state:
                raise ValueError("VSQA adapter state requires model.params.vsqa_training=true.")
            return None
        saved = state.get("vsqa_training")
        expected_policy = self._vsqa_policy_lineage()
        saved_policy = saved.get("policy") if isinstance(saved, dict) else None
        policy_types_match = (
            isinstance(saved_policy, dict) and set(saved_policy) == set(expected_policy)
            and all(type(saved_policy[key]) is type(value) for key, value in expected_policy.items())
            and len(saved_policy["cube"]) == 3
            and all(type(value) is int for value in saved_policy["cube"])
        )
        if (not isinstance(saved, dict) or type(saved.get("version")) is not int or saved["version"] not in {1, 2}
                or not policy_types_match or saved_policy != expected_policy
                or type(saved.get("step")) is not int or saved["step"] < 0):
            raise ValueError("VSQA checkpoint is missing or has incompatible curriculum lineage.")
        if saved["version"] == 1:
            if self._vsqa_inference:
                raise ValueError("VSQA inference requires a v2 checkpoint with verified base lineage; v1 is training-resume only.")
        elif saved.get("base_fingerprint") != self._vsqa_base_fingerprint:
            raise ValueError("VSQA checkpoint base weight lineage does not match the loaded model.")
        if self._vsqa_inference and "model_type" in state and state["model_type"] != "lingbot-video":
            raise ValueError("VSQA checkpoint model family does not match LingBot.")
        if self._vsqa_inference and saved["step"] <= self._vsqa_policy.sparse_start_step:
            raise ValueError("VSQA inference requires a checkpoint after a committed sparse training update.")
        gates = self._vsqa_gates()
        payload = saved.get("gates")
        if not isinstance(payload, dict) or set(payload) != set(gates) or not gates:
            raise ValueError("VSQA checkpoint gate set does not match the model.")
        for name, gate in gates.items():
            values = payload[name]
            expected = gate.state_dict()
            if not isinstance(values, dict) or set(values) != set(expected):
                raise ValueError(f"VSQA checkpoint gate {name!r} is incomplete.")
            for key, parameter in expected.items():
                value = values[key]
                if (not isinstance(value, torch.Tensor) or not value.is_floating_point()
                        or value.layout != torch.strided or value.shape != parameter.shape
                        or not bool(torch.isfinite(value).all())):
                    raise ValueError(f"VSQA checkpoint gate {name!r} has invalid {key!r}.")
        return saved

    def validate_vsqa_resume_step(self, state: dict[str, Any], step: int) -> None:
        if self._vsqa_policy is None:
            return
        saved = self._validate_vsqa_training_state(state)
        if saved["step"] != step:
            raise ValueError("VSQA checkpoint step does not match the committed training step.")

    def get_trainable_parameters(self):
        if (
            self._lora_report is None
            and not self._direct_expert_tuning
            and not self._sparse_delta_tuning
        ):
            return self.transformer.parameters()
        return [param for param in self.transformer.parameters() if param.requires_grad]

    def get_named_trainable_parameters(self):
        if (
            self._lora_report is None
            and not self._direct_expert_tuning
            and not self._sparse_delta_tuning
        ):
            named = list(self.transformer.named_parameters())
        else:
            named = [
                (name, param)
                for name, param in self.transformer.named_parameters()
                if param.requires_grad
            ]
        # fp32 master: the optimizer groups over this list, so hand it the fp32
        # masters in place of the bf16 working router copies. Working copies keep
        # receiving grads in the forward; the pipeline bridges them each step.
        self._ensure_router_fp32_master()
        master = self._router_fp32_master
        if master:
            return master.substitute_named_params(named)
        return named

    def get_training_model(self) -> Any | None:
        return self.transformer

    def get_model_extension_capabilities(self) -> ModelExtensionCapabilities:
        return ModelExtensionCapabilities(
            adapter_target_presets=True,
            adapter_runtime_controls=True,
            rank_schedule_progress=True,
            adapter_allocation_policy=True,
            adapter_initialization=True,
            adapter_training_policy=True,
            hybrid_fp4_selected_experts=True,
            selected_expert_mixed_roles=True,
        )

    def uses_previous_clean_routing_guidance(self) -> bool:
        return self._sharp_moe_spec is not None

    def get_adapter_target_presets(self) -> dict[str, list[str]]:
        return {key: list(value) for key, value in LORA_TARGET_PRESETS.items()}

    def set_adapter_config(self, adapter_config: Any) -> None:
        if self._vsqa_inference:
            self.transformer._mirai_vsqa_loaded_lineage = None
        adapter_type = str(getattr(adapter_config, "type", "lora")).strip().lower()
        if self._vsqa_policy is not None and adapter_type != "lora":
            raise ValueError("Trainable VSQA requires a LoRA adapter.")
        if self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"} and (
            adapter_type != "lora"
            or str(getattr(adapter_config, "target_preset", "")).strip() != "attn_router_routed_experts"
            or getattr(adapter_config, "train_router", None) is not True
        ):
            raise ValueError("Joint auxiliary training requires router and routed-expert LoRA adapters.")
        if self._chain_of_experts_enabled and adapter_type != "lora":
            raise ValueError(
                "Chain-of-Experts requires adapter.type='lora'."
            )
        if adapter_type == "sparse_delta":
            preset = str(getattr(adapter_config, "target_preset", "attn_only")).strip()
            if preset not in LORA_TARGET_PRESETS:
                raise ValueError(f"Unsupported sparse-delta target preset '{preset}'.")
            for parameter in self.transformer.parameters():
                parameter.requires_grad_(False)
            matched = apply_sparse_delta_to_linear_modules(
                self.transformer,
                target_modules=LORA_TARGET_PRESETS[preset],
                density=float(getattr(adapter_config, "sparse_delta_density", 0.01)),
                selection=str(
                    getattr(adapter_config, "sparse_delta_selection", "magnitude")
                ),
                seed=0,
            )
            if not matched:
                raise ValueError("Sparse-delta target preset matched no dense linear modules.")
            self._sparse_delta_tuning = True
            self._adapter_type = adapter_type
            self._enable_adjugate_expert_training()
            self._enable_prototypical_routing_training()
            self._enable_cache_aware_training()
            self._enable_sharp_moe_training()
            return
        if adapter_type == "selected_expert":
            if self.has_quantized_frozen_weights():
                raise ValueError(
                    "Direct selected-expert tuning requires dense expert weights."
                )
            mixed_roles = bool(getattr(adapter_config, "selected_expert_mixed_roles", False))
            mixed_parameters = {}
            if mixed_roles:
                from mirai.core.models.lingbot_video.selected_expert_roles import bind_lingbot_selected_expert_roles

                mixed_parameters = bind_lingbot_selected_expert_roles(self.transformer)
            for parameter in self.transformer.parameters():
                parameter.requires_grad_(mixed_roles)
            matched = 0
            for module in self.transformer.modules():
                if not _is_lingbot_grouped_experts(module):
                    continue
                for key in ("w1", "w2", "w3"):
                    parameter = getattr(module, key, None)
                    if isinstance(parameter, torch.nn.Parameter):
                        parameter.requires_grad_(True)
                        matched += 1
            if not matched:
                raise ValueError("No grouped expert tensors are available for direct tuning.")
            self._direct_expert_tuning = True
            self._adapter_type = adapter_type
            self._enable_adjugate_expert_training()
            self._enable_prototypical_routing_training()
            self._enable_cache_aware_training()
            self._enable_sharp_moe_training()
            if mixed_roles:
                observed = bind_lingbot_selected_expert_roles(self.transformer)
                if (set(observed) != set(mixed_parameters)
                        or any(observed[name][0] is not entry[0] or observed[name][1] != entry[1]
                               for name, entry in mixed_parameters.items())
                        or any(not parameter.requires_grad for parameter, _ in observed.values())):
                    raise ValueError("Mixed selected-expert ownership changed during adapter configuration.")
            self._selected_expert_mixed_parameters = mixed_parameters
            return
        if adapter_type != "lora":
            raise ValueError(
                "LingBot-Video supports only adapter.type='lora'."
            )
        preset = str(getattr(adapter_config, "target_preset", "attn_only")).strip()
        if preset not in LORA_TARGET_PRESETS:
            raise ValueError(
                f"Unsupported LingBot-Video adapter.target_preset='{preset}'. "
                f"Expected one of: {', '.join(sorted(LORA_TARGET_PRESETS))}."
            )
        rank = int(getattr(adapter_config, "rank", 0))
        alpha = float(getattr(adapter_config, "alpha", rank))
        if rank <= 0:
            raise ValueError("adapter.rank must be > 0 for LingBot-Video LoRA.")
        self._sparse_expert_export = bool(
            getattr(adapter_config, "sparse_expert_export", False)
        )
        lora_init = validate_lora_initializer(
            str(getattr(adapter_config, "lora_init", "kaiming"))
        )
        if self._vsqa_policy is not None and lora_init in {"pissa", "lora_ga"}:
            raise ValueError("VSQA base lineage does not support initializers that modify base weights.")
        previous_lora_init = self._lora_init
        use_lora_fa = bool(getattr(adapter_config, "use_lora_fa", False))
        use_dora = bool(getattr(adapter_config, "use_dora", False))
        expert_tensor_lora_backend = str(
            getattr(adapter_config, "expert_tensor_lora_backend", "weight_space")
        ).strip().lower()
        basis_mode = getattr(adapter_config, "moe_adapter_basis_mode", "per_expert")
        if basis_mode == "shared_a":
            expert_tensor_lora_backend = "activation"
        if expert_tensor_lora_backend not in {"weight_space", "activation"}:
            raise ValueError(
                "adapter.expert_tensor_lora_backend must be 'weight_space' or "
                "'activation'."
            )

        previous_use_lora_fa = self._use_lora_fa
        previous_use_dora = self._use_dora
        if (
            initializer_requires_quantization_error(lora_init)
            and self.has_quantized_frozen_weights()
            and self._lora_report is None
        ):
            raise ValueError(
                "adapter.lora_init='loftq' requires adapter injection before "
                "frozen-weight quantization and cannot initialize from a packed base."
            )
        condenser_rank = int(getattr(adapter_config, "condenser_rank", 0))
        condenser_alpha_raw = float(getattr(adapter_config, "condenser_alpha", 0.0))
        condenser_alpha = (
            condenser_alpha_raw
            if condenser_alpha_raw > 0.0
            else float(max(1, condenser_rank))
        )
        self._condenser_rank = condenser_rank
        self._condenser_alpha = condenser_alpha
        self._condenser_init = lora_init
        self._train_router_override = getattr(adapter_config, "train_router", None)
        self._tc_gate_hidden_dim = int(
            getattr(adapter_config, "tc_gate_hidden_dim", 8)
        )
        # Timestep-axis policy (T-LoRA schedule / bands / tc_gate): resolved on
        # every (re)configuration; None for the do-nothing default.
        self._timestep_adapter_policy = TimestepAdapterPolicy.from_adapter_config(
            adapter_config
        )
        target_modules = LORA_TARGET_PRESETS[preset]
        expert_tensor_specs = self.get_expert_tensor_specs()
        linear_targets = collect_lora_linear_target_names(
            self.transformer,
            target_modules=target_modules,
            include=lambda name, module: self._matches_lora_target(
                name,
                target_modules=target_modules,
            ),
        )
        expert_targets = collect_lora_expert_target_names(
            target_specs=target_modules,
            expert_tensor_specs=expert_tensor_specs,
        )
        target_names = (
            tuple(self._lora_report.matched_modules)
            if self._lora_report is not None
            else tuple(dict.fromkeys((*linear_targets, *expert_targets)))
        )
        adaptive_rank_plan = resolve_adaptive_rank_plan(
            getattr(adapter_config, "adaptive_rank_plan_path", ""),
            configured_budget=int(getattr(adapter_config, "rank_budget", 0)),
        )
        allocation_plan = LoRAAllocationPolicy.from_adapter_config(
            adapter_config
        ).resolve(
            target_names,
            exact_ranks=(
                adaptive_rank_plan.ranks
                if adaptive_rank_plan is not None
                else None
            ),
        )
        resolved_ranks = {item.rank for item in allocation_plan.allocations.values()}
        schedule_rank = next(iter(resolved_ranks))
        if self._timestep_adapter_policy is not None and len(resolved_ranks) != 1:
            raise ValueError(
                "Heterogeneous adapter.rank_pattern cannot be combined with "
                "adapter.timestep_rank_schedule; timestep rank masks require one rank."
            )
        if self._lora_report is not None:
            report = self._lora_report
            if (
                report.target_preset != preset
                or report.rank != rank
                or report.alpha != alpha
                or self._lora_allocation_fingerprint != allocation_plan.fingerprint
                or previous_lora_init != lora_init
                or previous_use_lora_fa != use_lora_fa
                or previous_use_dora != use_dora
                or self._expert_tensor_lora_backend != expert_tensor_lora_backend
            ):
                raise ValueError(
                    "LingBot-Video LoRA is already configured with a different "
                    "target preset, allocation policy, or initializer."
                )
            if self._timestep_adapter_policy is not None:
                self._timestep_adapter_modules = collect_lora_adapter_modules(
                    self.transformer
                )
                self._ensure_tc_gate(schedule_rank)
            self._apply_train_router_policy(preset)
            bind_lingbot_router_stage_policy(
                self._router_stage_schedule_controller,
                self._router_adapter_bindings(),
            )
            bind_lingbot_router_distillation(self)
            bind_lingbot_simbal(self)
            self._enable_lightweight_expert_training()
            self._enable_adjugate_expert_training()
            self._enable_decoupled_router_training()
            self._enable_chain_of_experts_training()
            self._enable_prototypical_routing_training()
            self._enable_cache_aware_training()
            self._enable_sharp_moe_training()
            self._enable_vsqa_gate_training()
            return

        self._lora_init = lora_init
        self._use_lora_fa = use_lora_fa
        self._use_dora = use_dora
        self._expert_tensor_lora_backend = expert_tensor_lora_backend
        for param in self.transformer.parameters():
            param.requires_grad_(False)
        linear_report = apply_lora_to_linear_modules(
            self.transformer,
            target_preset=preset,
            target_modules=target_modules,
            rank=rank,
            alpha=alpha,
            include=lambda name, module: self._matches_lora_target(
                name,
                target_modules=target_modules,
            ),
            require_match=False,
            init=lora_init,
            target_allocations=allocation_plan.allocations,
            use_dora=use_dora,
        )
        expert_report = apply_lora_to_expert_tensors(
            self.transformer,
            moe_adapter_basis_mode=basis_mode,
            target_preset=preset,
            target_specs=target_modules,
            expert_tensor_specs=expert_tensor_specs,
            rank=rank,
            alpha=alpha,
            require_match=False,
            init=lora_init,
            target_allocations=allocation_plan.allocations,
            use_dora=use_dora,
        )
        if expert_tensor_lora_backend == "activation":
            matched_experts = set(expert_report.matched_modules)
            for module_name, module in self.transformer.named_modules():
                if not _is_lingbot_grouped_experts(module):
                    continue
                required = {f"{module_name}.{key}" for key in ("w1", "w2", "w3")}
                selected = required & matched_experts
                if selected and selected != required:
                    raise ValueError(
                        "Activation-space expert tensor LoRA requires w1, w2, and w3 "
                        f"for host {module_name!r}; selected {sorted(selected)!r}."
                    )
                if selected:
                    install_expert_tensor_lora_executor(module)
        matched = tuple(linear_report.matched_modules) + tuple(expert_report.matched_modules)
        skipped = tuple(linear_report.skipped_modules) + tuple(expert_report.skipped_modules)
        if not matched:
            raise ValueError(
                f"LoRA target_preset='{preset}' did not match any linear modules "
                "or expert tensors."
            )
        self._lora_report = LoRAApplicationReport(
            target_preset=preset,
            target_modules=tuple(target_modules),
            rank=rank,
            alpha=alpha,
            matched_modules=matched,
            skipped_modules=skipped,
            allocations=tuple(linear_report.allocations) + tuple(expert_report.allocations),
        )
        self._lora_allocation_fingerprint = allocation_plan.fingerprint
        self._adaptive_rank_plan = adaptive_rank_plan
        self._adapter_type = "lora"
        # Attach shared always-on condenser factors to routed-expert adapters.
        # BF16 parametrizations are attached after frozen-weight quantization.
        if condenser_rank > 0:
            attached = enable_expert_lora_condensers(
                self.transformer,
                rank=condenser_rank,
                alpha=condenser_alpha,
                init=lora_init,
            )
            if attached == 0:
                logger.info(
                    "adapter.condenser_rank=%d: no ActiveExpertLoRA hosts yet "
                    "(preset '%s'); condenser attach deferred to the "
                    "post-quantization migration.",
                    condenser_rank,
                    preset,
                )
        if self._use_lora_fa:
            apply_lora_fa(self.transformer)
        # Router policy under PEFT (DenseMixer analysis). Freeze/warn per the
        # train_router override; recommend freezing for the PCIe-bound regime.
        self._apply_train_router_policy(preset)
        bind_lingbot_router_stage_policy(
            self._router_stage_schedule_controller,
            self._router_adapter_bindings(),
        )
        bind_lingbot_router_distillation(self)
        bind_lingbot_simbal(self)
        self._enable_lightweight_expert_training()
        self._enable_adjugate_expert_training()
        self._enable_decoupled_router_training()
        self._enable_chain_of_experts_training()
        self._enable_prototypical_routing_training()
        self._enable_cache_aware_training()
        self._enable_sharp_moe_training()
        self._enable_vsqa_gate_training()
        # Cache MoE routers once for per-step expert-subset distribution.
        self._collect_moe_router_modules()
        if self._timestep_adapter_policy is not None:
            # Cache adapter modules once for per-step mask distribution.
            self._timestep_adapter_modules = collect_lora_adapter_modules(
                self.transformer
            )
            self._ensure_tc_gate(schedule_rank)

    def record_gora_allocation(
        self, *, ranks: dict[str, int], fingerprint: str
    ) -> None:
        """Persist calibrated ranks in provider reports without owning GoRA math."""

        if self._lora_report is None or self._lora_init != "gora":
            raise ValueError("GoRA allocation requires a configured GoRA adapter.")
        modules = dict(iter_lora_modules(self.transformer))
        modules.update(dict(iter_lora_expert_tensor_modules(self.transformer)))
        expected = set(self._lora_report.matched_modules)
        if set(ranks) != expected:
            raise ValueError(
                "GoRA allocation target set does not match configured adapters."
            )
        allocations = []
        for name in sorted(expected):
            module = modules.get(name)
            if module is None or int(module.rank) != int(ranks[name]):
                raise ValueError(
                    f"GoRA allocation rank for {name!r} was not applied."
                )
            alpha = float(module.lora_alpha.detach().float().item())
            allocations.append(
                (
                    name,
                    int(ranks[name]),
                    alpha,
                    "alpha_over_sqrt_rank",
                )
            )
        report = self._lora_report
        self._lora_report = LoRAApplicationReport(
            target_preset=report.target_preset,
            target_modules=report.target_modules,
            rank=report.rank,
            alpha=report.alpha,
            matched_modules=report.matched_modules,
            skipped_modules=report.skipped_modules,
            allocations=tuple(allocations),
        )
        self._gora_allocation_fingerprint = str(fingerprint)
        self._gora_ranks = {
            str(name): int(rank) for name, rank in sorted(ranks.items())
        }

    def get_adapter_calibration_root(self) -> nn.Module:
        return self.transformer

    def get_gora_allocation_metadata(self) -> dict[str, Any]:
        if not self._gora_ranks:
            return {}
        return {
            "ranks": dict(self._gora_ranks),
            "fingerprint": str(self._gora_allocation_fingerprint),
        }

    def _ensure_tc_gate(self, rank: int) -> None:
        """Build the TC-LoRA gate hypernetwork when the policy selects tc_gate.

        Attached as ``transformer.tc_lora_gate`` (a fresh trainable submodule
        with ``requires_grad=True`` even though the frozen base is frozen) so it
        rides ``transformer.to(device=...)`` device placement and is picked up by
        ``get_trainable_parameters`` automatically. Idempotent: an already-built
        gate (e.g. after a resume/reconfigure) is reused, never re-initialized.
        """
        policy = self._timestep_adapter_policy
        if policy is None or policy.schedule != "tc_gate":
            self._tc_gate = None
            return
        existing = getattr(self.transformer, "tc_lora_gate", None)
        if existing is None:
            existing = TimestepGateHypernet(
                rank=int(rank), hidden_dim=int(self._tc_gate_hidden_dim)
            )
            self.transformer.tc_lora_gate = existing
        self._tc_gate = existing

    def set_selected_expert_ids(self, expert_ids: Any) -> None:
        """Bind one manual expert set to every routed layer."""

        if not self._direct_expert_tuning:
            raise ValueError("Selected expert ids require direct selected-expert tuning.")
        ids = tuple(sorted(set(int(value) for value in expert_ids)))
        if not ids:
            raise ValueError("At least one selected expert id is required.")
        modules = {
            name: module
            for name, module in self.transformer.named_modules()
            if _is_lingbot_grouped_experts(module)
        }
        self.set_selected_expert_plan({name: ids for name in modules})

    def configure_selected_expert_backward_compaction(self, optimizer: Any) -> None:
        from mirai.core.training.objectives.backward_compaction import (
            NativeExpertBank, bind_native_expert_compaction,
        )

        if not self._direct_expert_tuning or not self._selected_expert_plan:
            raise ValueError("LRMoE requires a complete selected-expert plan.")
        blocks = [module for module in self.transformer.modules()
                  if isinstance(module, LingBotVideoSparseMoeBlock)]
        modules = dict(self.transformer.named_modules())
        if (not blocks or self._runtime_options.moe_expert_backend != "loop"
                or any(block._mirai_moe_kernel_backend is not None for block in blocks)
                or {id(block.experts) for block in blocks} != {
                    id(modules.get(name)) for name in self._selected_expert_plan}):
            raise ValueError("LRMoE requires native loop dispatch for every selected expert bank.")
        banks = {}
        for name, ids in sorted(self._selected_expert_plan.items()):
            experts = modules.get(name)
            if (not _is_lingbot_grouped_experts(experts)
                    or not callable(getattr(experts, "set_linear_extension", None))
                    or experts.linear_extension() is not None):
                raise ValueError(f"LRMoE requires an unmodified native expert bank at {name!r}.")
            banks[name] = NativeExpertBank(
                tuple(getattr(experts, key, None) for key in ("w1", "w2", "w3")), ids,
            )
        executors = bind_native_expert_compaction(optimizer, banks)
        for name, executor in executors.items():
            modules[name].set_linear_extension(executor)
        self._native_compaction_executors = tuple(executors.values())

    def configure_hybrid_fp4_selected_experts(self, format: str) -> None:
        from mirai.core.training.objectives.fp4_training_recipe import HybridFP4ExpertExecutor

        if not self._direct_expert_tuning or not self._selected_expert_plan:
            raise ValueError("Hybrid FP4 requires a complete selected-expert plan.")
        if getattr(self, "_hybrid_fp4_executors", None):
            raise ValueError("Hybrid FP4 expert execution is already configured.")
        blocks = [module for module in self.transformer.modules()
                  if isinstance(module, LingBotVideoSparseMoeBlock)]
        if (not blocks or self._runtime_options.moe_expert_backend != "loop"
                or any(block._mirai_moe_kernel_backend is not None for block in blocks)):
            raise ValueError("Hybrid FP4 requires native loop dispatch without a kernel override.")
        modules = dict(self.transformer.named_modules())
        if {id(block.experts) for block in blocks} != {
                id(modules.get(name)) for name in self._selected_expert_plan}:
            raise ValueError("Hybrid FP4 selection must cover every native routed expert bank.")
        pending = []
        for name, ids in sorted(self._selected_expert_plan.items()):
            experts = modules.get(name)
            if (not _is_lingbot_grouped_experts(experts)
                    or not callable(getattr(experts, "set_linear_extension", None))
                    or experts.linear_extension() is not None
                    or any(not isinstance(getattr(experts, key, None), torch.nn.Parameter)
                           for key in ("w1", "w2", "w3"))):
                raise ValueError(f"Hybrid FP4 requires an unmodified resident expert bank at {name!r}.")
            pending.append((experts, HybridFP4ExpertExecutor(format=format, layer=name, selected_ids=ids)))
        for experts, executor in pending:
            experts.set_linear_extension(executor)
        self._hybrid_fp4_executors = tuple(executor for _, executor in pending)

    def set_hybrid_fp4_microbatch_seed(self, seed: int | None, microbatch: int | None = None) -> None:
        executors = getattr(self, "_hybrid_fp4_executors", ())
        if not executors:
            raise RuntimeError("Hybrid FP4 expert execution has not been configured.")
        for executor in executors:
            executor.set_microbatch(seed, microbatch)

    def set_selected_expert_plan(self, plan: Any) -> None:
        """Bind a complete per-layer direct-update plan.

        Keys are provider-owned grouped-expert module names.  Routing remains
        unrestricted; the plan is consumed only by compact optimizer state and
        selected-row checkpoint export.
        """

        if not self._direct_expert_tuning:
            raise ValueError("Selected expert plan requires direct expert tuning.")
        if not isinstance(plan, dict) or not plan:
            raise ValueError("Selected expert plan must be a non-empty mapping.")
        modules = {
            name: module
            for name, module in self.transformer.named_modules()
            if _is_lingbot_grouped_experts(module)
        }
        if set(plan) != set(modules):
            missing = sorted(set(modules) - set(plan))
            extra = sorted(set(plan) - set(modules))
            raise ValueError(
                "Selected expert plan must cover every grouped expert module "
                f"exactly (missing={missing[:4]}, extra={extra[:4]})."
            )
        normalized: dict[str, tuple[int, ...]] = {}
        for name, values in sorted(plan.items()):
            ids = tuple(sorted(set(int(value) for value in values)))
            num_experts = int(getattr(modules[name], "num_experts"))
            if not ids or ids[0] < 0 or ids[-1] >= num_experts:
                raise ValueError(
                    f"Selected expert plan for {name!r} is empty or outside "
                    f"the [0, {num_experts}) expert axis."
                )
            normalized[str(name)] = ids
        if getattr(self, "_hybrid_fp4_executors", ()) and normalized != self._selected_expert_plan:
            raise ValueError("Cannot change the selected-expert plan after hybrid FP4 is configured.")
        if getattr(self, "_native_compaction_executors", ()) and normalized != self._selected_expert_plan:
            raise ValueError("Cannot change the selected-expert plan after LRMoE is configured.")
        self._selected_expert_plan = normalized

    def get_selected_expert_parameter_plan(self) -> dict[str, tuple[int, ...]]:
        """Expand the layer plan to exact named-parameter ownership."""

        return {
            f"{module_name}.{tensor_name}": ids
            for module_name, ids in sorted(self._selected_expert_plan.items())
            for tensor_name in ("w1", "w2", "w3")
        }

    def get_selected_expert_parameter_roles(self) -> dict[str, Any]:
        from mirai.core.models.lingbot_video.selected_expert_roles import bind_lingbot_selected_expert_roles
        from mirai.core.training.optim.selected_expert_skew_mesh import OptimizerParameterRole

        expected = self._selected_expert_mixed_parameters
        if not expected:
            raise ValueError("Mixed selected-expert roles are not configured.")
        observed = bind_lingbot_selected_expert_roles(self.transformer)
        if (set(observed) != set(expected)
                or any(observed[name][0] is not item[0] or observed[name][1] != item[1]
                       or not item[0].requires_grad for name, item in expected.items())):
            raise ValueError("Mixed selected-expert parameter ownership has changed.")
        roles = {name: role for name, (_, role) in observed.items()}
        if {name for name, role in roles.items() if role == OptimizerParameterRole.EXPERT} != set(self.get_selected_expert_parameter_plan()):
            raise ValueError("Mixed selected-expert roles do not match the physical expert plan.")
        return roles

    def _matches_lora_target(self, module_name: str, *, target_modules: list[str]) -> bool:
        if ".adjugate_experts." in f".{module_name}.":
            return False
        if target_modules == ["*"]:
            return True
        return any(module_name.endswith(target) for target in target_modules)

    def set_lora_scale(self, scale: float) -> None:
        self._lora_scale = float(scale)
        set_lora_scale(self.transformer, scale)

    def get_lora_scale(self) -> float:
        return float(self._lora_scale)

    def set_adapter_runtime(
        self, *, rank_dropout: float, lora_parameter_dropout: float
    ) -> None:
        set_lora_rank_dropout(self.transformer, float(rank_dropout))
        set_lora_parameter_dropout(
            self.transformer, float(lora_parameter_dropout)
        )

    def set_rank_schedule_progress(
        self,
        *,
        step: int,
        start_step: int,
        end_step: int,
        min_scale: float,
    ) -> None:
        start = int(start_step)
        end = int(end_step)
        if end <= start:
            self._rank_schedule_scale = 1.0
        else:
            progress = min(1.0, max(0.0, (int(step) - start) / float(end - start)))
            floor = float(min_scale)
            self._rank_schedule_scale = floor + ((1.0 - floor) * progress)
        set_lora_rank_schedule_scale(self.transformer, self._rank_schedule_scale)

    def get_rank_schedule_scale(self) -> float:
        return float(self._rank_schedule_scale)

    def _router_adapter_bindings(self) -> tuple[RouterAdapterBinding, ...]:
        bindings: list[RouterAdapterBinding] = []
        for module in self.transformer.modules():
            if not isinstance(module, LingBotVideoRouter):
                continue
            params = getattr(module, "parametrizations", None)
            if params is not None and "weight" in params:
                for sub in params["weight"]:
                    bindings.append(
                        RouterAdapterBinding(weight=module.weight, adapter=sub)
                    )
        return tuple(bindings)

    def _apply_train_router_policy(self, preset: str) -> None:
        """Freeze/warn on router adaptation per adapter.train_router (DenseMixer).

        Default (None) preserves the preset's behavior and only warns when the
        preset adapts the router. ``False`` force-freezes any router adapter;
        ``True`` is explicit opt-in (warns only if it has no effect).
        """
        RouterTrainingPolicy(self._train_router_override).apply(
            self._router_adapter_bindings(),
            target_preset=preset,
            logger=logger,
        )

    def _collect_moe_router_modules(self) -> None:
        named_routers = [
            (name, module)
            for name, module in self.transformer.named_modules()
            if isinstance(module, LingBotVideoRouter)
        ]
        if self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"}:
            self.transformer._mirai_joint_aux_enabled = True
        if self._cache_aware_routing_mode == "joint_spatiotemporal":
            ordered = [block.ffn.router for block in self.transformer.blocks
                       if isinstance(getattr(block, "ffn", None), LingBotVideoSparseMoeBlock)]
            if not named_routers or [id(router) for _, router in named_routers] != [id(router) for router in ordered]:
                raise ValueError("Spatial auxiliary training requires native sparse-layer execution order.")
            self.transformer._mirai_joint_aux_spatial_enabled = True
        if self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"} and any((
            self._moe_routing_mode != "token_choice",
            self._diversity_routing_controller is not None,
            self._expert_dropout_controller is not None,
            self._router_temperature_controller is not None,
            self._selective_sinkhorn_controller is not None,
            self._prototypical_routing_spec is not None,
            self._sharp_moe_spec is not None,
            self._dynamic_topk_controller is not None,
            self._chain_of_experts_enabled,
        )):
            raise ValueError("Joint auxiliary training requires the native token-choice selector.")
        for idx, (name, router) in enumerate(named_routers):
            router._subset_layer_index = int(idx)
            layer_settings = (
                self._layer_router_policy.resolve(idx)
                if self._layer_router_policy is not None
                else None
            )
            if layer_settings is not None:
                router.top_k = int(layer_settings.top_k)
                router._mirai_z_loss_weight = float(
                    layer_settings.z_loss_weight
                )
            elif hasattr(router, "_mirai_z_loss_weight"):
                delattr(router, "_mirai_z_loss_weight")
            router.set_balance_gradient_ratio_capture(
                self._balance_gradient_ratio_enabled
            )
            if self._moe_routing_mode == "expert_choice":
                def route(
                    logits,
                    output_dtype,
                    *,
                    layer_index=idx,
                    layer_name=name,
                    route_scale=float(router.route_scale),
                ):
                    capacity = resolve_capacity_schedule(
                        self._expert_choice_capacity_schedule,
                        step=int(self._expert_choice_step),
                        layer_index=int(layer_index),
                        fallback=float(self._expert_choice_capacity_factor),
                    )
                    capacity_per_sample = None
                    if self._timestep_capacity_policy.enabled:
                        sigmas = self._expert_choice_runtime_sigmas
                        if sigmas is None:
                            raise RuntimeError(
                                "Expert-Choice timestep capacity requires the "
                                "current post-shift diffusion noise levels."
                            )
                        capacity_per_sample = (
                            self._timestep_capacity_policy.capacities(
                                sigmas,
                                tokens_per_sample=int(logits.shape[1]),
                                num_experts=int(logits.shape[2]),
                                fallback_capacity_factor=capacity,
                                flow_shifts=(
                                    self._expert_choice_runtime_flow_shifts
                                ),
                            )
                        )
                    return route_expert_choice_logits(
                        logits,
                        capacity_factor=capacity,
                        capacity_per_sample=capacity_per_sample,
                        route_scale=route_scale,
                        layer_name=layer_name,
                        output_dtype=output_dtype,
                        z_loss_weight=1.0,
                    )

                router.set_expert_choice_extension(route)
            else:
                router.set_expert_choice_extension(None)
            prototypical = None
            if self._prototypical_routing_spec is not None:
                prototypical = getattr(router, "prototypical_routing", None)
                if prototypical is None:
                    prototypical = PrototypicalRouterExtension(
                        hidden_size=int(router.router_weight_shape()[1]),
                        num_experts=int(router.num_experts),
                        spec=self._prototypical_routing_spec,
                        initialization_seed=(
                            int(self._prototypical_routing_spec.seed)
                            + int(idx) * 1_000_003
                        ),
                        device=router.e_score_correction_bias.device,
                    )
                    router.prototypical_routing = prototypical
                elif not isinstance(prototypical, PrototypicalRouterExtension):
                    raise TypeError(
                        f"Router '{name}' has an incompatible prototypical extension."
                    )
                else:
                    expected_topology = {
                        "hidden_size": int(router.router_weight_shape()[1]),
                        "num_experts": int(router.num_experts),
                        "prototype_scale": float(
                            self._prototypical_routing_spec.prototype_scale
                        ),
                        "contrastive_weight": float(
                            self._prototypical_routing_spec.contrastive_weight
                        ),
                        "contrastive_temperature": float(
                            self._prototypical_routing_spec.contrastive_temperature
                        ),
                        "initialization_seed": (
                            int(self._prototypical_routing_spec.seed)
                            + int(idx) * 1_000_003
                        ),
                    }
                    if prototypical.topology() != expected_topology:
                        raise ValueError(
                            f"Router '{name}' has mismatched prototypical topology."
                        )
            if self._sharp_moe_spec is not None:
                saliency = getattr(router, "saliency_harnessing", None)
                expected_topology = {
                    "hidden_size": int(router.router_weight_shape()[1]),
                    "num_experts": int(router.num_experts),
                    "bottleneck_size": int(self._sharp_moe_spec.router_hidden_dim),
                    "initialization_seed": (
                        int(self._sharp_moe_spec.seed) + int(idx) * 1_000_003
                    ),
                }
                if saliency is None:
                    saliency = SaliencyHarnessingRouter(
                        hidden_size=expected_topology["hidden_size"],
                        num_experts=expected_topology["num_experts"],
                        bottleneck_size=expected_topology["bottleneck_size"],
                        initialization_seed=expected_topology["initialization_seed"],
                        device=router.e_score_correction_bias.device,
                    )
                    router.saliency_harnessing = saliency
                elif not isinstance(saliency, SaliencyHarnessingRouter):
                    raise TypeError(
                        f"Router '{name}' has an incompatible saliency extension."
                    )
                elif saliency.topology() != expected_topology:
                    raise ValueError(
                        f"Router '{name}' has mismatched SharpMoE topology."
                    )
            cache_aware = None
            if self._cache_aware_routing_mode in {"joint_aux", "joint_spatiotemporal"}:
                from mirai.core.moe.adaptation.cache_aware_router import SpatialCacheRouter, TemporalCacheRouter

                if router._expert_deletion_plan is not None:
                    raise ValueError("Joint auxiliary training cannot use deleted expert routes.")
                scorer = getattr(router, "cache_aware_joint_aux", None)
                if scorer is None:
                    scorer = TemporalCacheRouter(
                        router._execution_weight(device=router.e_score_correction_bias.device, dtype=torch.float32),
                        capacity=self._cache_aware_working_set,
                        temperature=self._cache_aware_aux_temperature,
                        loss_weight=self._cache_aware_aux_weight,
                    )
                    router.cache_aware_joint_aux = scorer
                if (not isinstance(scorer, TemporalCacheRouter)
                        or tuple(scorer.weight.shape) != router.router_weight_shape()
                        or scorer.capacity != self._cache_aware_working_set
                        or scorer.temperature != self._cache_aware_aux_temperature
                        or scorer.loss_weight != self._cache_aware_aux_weight
                        or int(router.top_k) > scorer.capacity):
                    raise ValueError(f"Router '{name}' has an invalid joint auxiliary topology.")
                if self._cache_aware_routing_mode == "joint_spatiotemporal":
                    target_name, target_router = named_routers[(idx + 1) % len(named_routers)]
                    spatial = getattr(router, "cache_aware_joint_spatial", None)
                    target_weight = target_router._execution_weight(
                        device=router.e_score_correction_bias.device, dtype=torch.float32,
                    )
                    if target_weight.shape[1] != router.router_weight_shape()[1]:
                        raise ValueError("Spatial auxiliary routers require compatible hidden sizes.")
                    if spatial is None:
                        spatial = SpatialCacheRouter(target_weight, target_layer=target_name)
                        router.cache_aware_joint_spatial = spatial
                    if (not isinstance(spatial, SpatialCacheRouter)
                            or tuple(spatial.weight.shape) != tuple(target_weight.shape)
                            or spatial.target_layer != target_name):
                        raise ValueError(f"Router '{name}' has an invalid spatial auxiliary topology.")
            if self._cache_aware_routing_mode == "maskcoft":
                from mirai.core.moe.adaptation.cache_aware_router import MaskCoFT

                if router._expert_deletion_plan is not None:
                    raise ValueError("MaskCoFT cannot compose with deleted expert routes.")
                cache_aware = getattr(router, "cache_aware_maskcoft", None)
                if cache_aware is None:
                    cache_aware = MaskCoFT(
                        int(router.num_experts), self._cache_aware_working_set,
                        device=router.e_score_correction_bias.device,
                    )
                    router.cache_aware_maskcoft = cache_aware
                if (not isinstance(cache_aware, MaskCoFT)
                        or cache_aware.num_experts != int(router.num_experts)
                        or cache_aware.working_set != self._cache_aware_working_set
                        or int(router.top_k) > cache_aware.working_set):
                    raise ValueError(f"Router '{name}' has an invalid MaskCoFT topology.")
            bind_lingbot_route_extensions(
                router,
                layer_name=name,
                diversity=self._diversity_routing_controller,
                expert_dropout=self._expert_dropout_controller,
                dynamic_topk=self._dynamic_topk_controller,
                router_temperature=self._router_temperature_controller,
                selective_sinkhorn=self._selective_sinkhorn_controller,
                prototypical=prototypical,
                cache_aware=cache_aware,
            )
        self._moe_router_modules = [router for _name, router in named_routers]
        target_top_k = tuple(
            int(router.top_k) for router in self._moe_router_modules
        )
        num_experts = int(self.transformer_config.get("num_experts", 0))
        self._progressive_sparsification_policy = (
            ProgressiveSparsificationPolicy.from_model_params(
                self.model_config.params,
                target_top_k=target_top_k,
                num_experts=num_experts,
            )
        )
        policy = self._progressive_sparsification_policy
        if policy is not None:
            for layer_index, router in enumerate(self._moe_router_modules):
                n_group = int(router.n_group or 1)
                topk_group = int(router.topk_group or n_group)
                available = topk_group * (num_experts // n_group)
                early_top_k = policy.top_k(layer_index=layer_index, step=0)
                if early_top_k > available:
                    raise ValueError(
                        "Progressive-sparsification top_k exceeds the provider's "
                        f"group-limited candidate count in routed layer {layer_index}."
                    )
                layer_settings = (
                    self._layer_router_policy.resolve(layer_index)
                    if self._layer_router_policy is not None
                    else None
                )
                subset_fraction = (
                    float(layer_settings.subset_fraction)
                    if layer_settings is not None
                    else float(self.model_config.params.expert_subset_fraction)
                )
                if math.ceil(subset_fraction * num_experts) < early_top_k:
                    raise ValueError(
                        "Progressive-sparsification top_k exceeds the provider's "
                        f"resolved expert subset in routed layer {layer_index}."
                    )

    def _router_repair_targets(self) -> dict[str, RouterRepairTarget]:
        targets: dict[str, RouterRepairTarget] = {}
        for module_name, module in self.transformer.named_modules():
            if not isinstance(module, LingBotVideoRouter):
                continue
            parameter = module._parameters.get("weight")
            parametrizations = getattr(module, "parametrizations", None)
            if parametrizations is not None and "weight" in parametrizations:
                parameter = parametrizations.weight.original
            if not isinstance(parameter, nn.Parameter):
                raise TypeError(
                    f"LingBot router {module_name!r} has no weight parameter."
                )
            name = f"{module_name}.weight" if module_name else "weight"
            targets[name] = RouterRepairTarget(
                name=name,
                parameter=parameter,
            ).validate()
        if not targets:
            raise ValueError("LingBot router repair found no router weights.")
        return targets

    def _install_decoupled_router_conditioners(self) -> None:
        """Attach independent timestep projections after base checkpoint load."""

        if self._expert_choice_timestep_weight <= 0.0:
            return
        for module in self.transformer.modules():
            if not isinstance(module, LingBotVideoRouter):
                continue
            existing = getattr(module, "decoupled_routing", None)
            if existing is None:
                weight = module._execution_weight(
                    device=module.e_score_correction_bias.device,
                    dtype=torch.float32,
                )
                existing = DecoupledRouterConditioner(
                    hidden_size=int(weight.shape[1]),
                    num_experts=int(weight.shape[0]),
                    timestep_weight=self._expert_choice_timestep_weight,
                    device=weight.device,
                )
            module.set_decoupled_routing(existing)

    def _install_lightweight_expert_pools(self) -> None:
        """Attach model-agnostic lightweight routes after checkpoint loading."""

        if self._lightweight_expert_count <= 0:
            return
        for module in self.transformer.modules():
            if not isinstance(module, LingBotVideoSparseMoeBlock):
                continue
            router = module.router
            existing = getattr(router, "lightweight_experts", None)
            if existing is None:
                physical_weight = router._execution_weight(
                    device=router.e_score_correction_bias.device,
                    dtype=torch.float32,
                )
                existing = LightweightExpertPool.from_physical_router(
                    physical_weight,
                    zero_experts=self._zero_expert_count,
                    copy_experts=self._copy_expert_count,
                    constant_experts=self._constant_expert_count,
                    top_k=self._lightweight_top_k,
                    balance_mode=self._moe_aux_loss_type,
                )
                router.lightweight_experts = existing
            router.set_lightweight_expert_extension(existing)

    def _enable_lightweight_expert_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, LightweightExpertPool):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _install_adjugate_expert_pools(self) -> None:
        """Attach Grove group experts without modifying the native router."""

        if not self._adjugate_experts_enabled:
            return
        for module in list(self.transformer.modules()):
            if not isinstance(module, LingBotVideoSparseMoeBlock):
                continue
            existing = module.adjugate_experts
            if existing is None:
                topology = AdjugateExpertTopology(
                    num_experts=int(module.num_experts),
                    num_groups=int(self._adjugate_expert_groups),
                    scale=float(self._adjugate_expert_scale),
                ).validate()

                def expert_factory(
                    _group_index: int,
                    *,
                    hidden_size=int(module.hidden_size),
                    intermediate_size=int(
                        self._adjugate_expert_intermediate_size
                    ),
                ) -> Any:
                    return LingBotVideoMLP(hidden_size, intermediate_size)

                def zero_output(expert: Any) -> None:
                    with torch.no_grad():
                        expert.down_proj.weight.zero_()

                existing = AdjugateExpertPool(
                    topology=topology,
                    hidden_size=int(module.hidden_size),
                    intermediate_size=int(
                        self._adjugate_expert_intermediate_size
                    ),
                    expert_kind="swiglu",
                    expert_factory=expert_factory,
                    zero_output_initializer=zero_output,
                )
                module.adjugate_experts = existing
            module.set_adjugate_expert_extension(existing)

    def _enable_adjugate_expert_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, AdjugateExpertPool):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _enable_decoupled_router_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, DecoupledRouterConditioner):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _install_chain_of_experts_extensions(self) -> None:
        """Attach one independent low-rank continuation router per MoE layer."""

        if not self._chain_of_experts_enabled:
            return
        for module in list(self.transformer.modules()):
            if not isinstance(module, LingBotVideoSparseMoeBlock):
                continue
            extension = module.chain_of_experts
            if extension is None:
                extension = ChainOfExpertsExtension(
                    ChainOfExpertsSpec(
                        hidden_size=int(module.hidden_size),
                        num_experts=int(module.num_experts),
                        router_rank=int(self._chain_router_rank),
                    ),
                    device=module.router.e_score_correction_bias.device,
                )
            module.set_chain_of_experts_extension(extension)
            for parameter in extension.parameters():
                parameter.requires_grad_(False)

    def _enable_chain_of_experts_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, ChainOfExpertsExtension):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _enable_prototypical_routing_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, PrototypicalRouterExtension):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def _enable_cache_aware_training(self) -> None:
        if self._cache_aware_routing_mode == "off":
            return
        from mirai.core.moe.adaptation.cache_aware_router import MaskCoFT, SpatialCacheRouter, TemporalCacheRouter

        for module in self.transformer.modules():
            if isinstance(module, MaskCoFT):
                module.mask_logits.requires_grad_(not bool(module.mask_is_fixed))
            elif isinstance(module, (TemporalCacheRouter, SpatialCacheRouter)):
                module.weight.requires_grad_(True)

    def fix_maskcoft_working_sets(self) -> None:
        """Freeze learned concentration sets for the second adaptation stage."""
        if self._cache_aware_routing_mode != "maskcoft":
            raise ValueError("MaskCoFT is not configured.")
        from mirai.core.moe.adaptation.cache_aware_router import MaskCoFT

        for module in self.transformer.modules():
            if isinstance(module, MaskCoFT):
                if not module.observed_training:
                    raise ValueError("A learned MaskCoFT prior is required before fixing its set.")
                indices = torch.argsort(module.mask_logits.detach(), descending=True, stable=True)
                module.fix_mask(indices[:module.working_set].cpu().tolist())

    def _export_cache_aware_state(self) -> dict[str, Any]:
        if self._cache_aware_routing_mode == "off":
            return {}
        from mirai.core.moe.adaptation.cache_aware_router import (
            export_maskcoft_state, export_spatial_cache_state, export_temporal_cache_state,
        )
        state = export_maskcoft_state(self.transformer)
        state.update(export_temporal_cache_state(self.transformer))
        state.update(export_spatial_cache_state(self.transformer))
        return state

    def _load_cache_aware_state(self, state: dict[str, Any]) -> None:
        self._joint_cache_checkpoint_loaded = False
        if (self._cache_aware_routing_mode == "off"
                and not any(str(key).startswith(("cache_aware_maskcoft.", "cache_aware_joint_aux.",
                                                 "cache_aware_joint_spatial."))
                            for key in state)):
            return
        from mirai.core.moe.adaptation.cache_aware_router import (
            load_maskcoft_state, load_spatial_cache_state, load_temporal_cache_state,
        )
        load_maskcoft_state(self.transformer, state)
        load_temporal_cache_state(self.transformer, state)
        load_spatial_cache_state(self.transformer, state)
        self._joint_cache_checkpoint_loaded = self._cache_aware_routing_mode in {
            "joint_aux", "joint_spatiotemporal"
        }

    def _enable_sharp_moe_training(self) -> None:
        for module in self.transformer.modules():
            if isinstance(module, SaliencyHarnessingRouter):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)

    def supports_expert_choice_progress(self) -> bool:
        return self._moe_routing_mode == "expert_choice"

    def set_expert_choice_progress(self, *, step: int) -> None:
        self._expert_choice_step = int(step)

    def configure_mixture_of_depths(self, policy: MixtureOfDepthsSpec) -> None:
        configure_lingbot_depth_policy(self, policy)

    def configure_dispersive_loss(self, policy: DispersiveLossController) -> None:
        configure_lingbot_dispersive_loss(self, policy)

    def configure_simbal(self, policy: SimBalController) -> None:
        configure_lingbot_simbal(self, policy)

    def configure_preemptive_monitoring(
        self, policy: PreemptiveAttentionMonitor
    ) -> None:
        self._preemptive_attention_monitor = policy

    def configure_moe_token_chunking(self, policy: MoETokenChunkPolicy) -> None:
        for block in self.transformer.blocks:
            setter = getattr(block.ffn, "set_token_chunk_policy", None)
            if not callable(setter):
                raise ValueError(
                    "LingBot-Video MoE block does not expose token chunking."
                )
            setter(policy)

    def cecar_lineage(self, *, device: Any, scope: dict[str, Any]) -> dict[str, Any]:
        from mirai.core.models.lingbot_video.cecar import cecar_lineage

        return cecar_lineage(self, device=device, scope=scope)

    def cecar_execution(self, *, device: Any, scope: dict[str, Any], artifact_path: str):
        from mirai.core.models.lingbot_video.cecar import cecar_execution

        return cecar_execution(self, device=device, scope=scope, artifact_path=artifact_path)

    @contextmanager
    def temporal_expert_execution(self, inference: Any, device: Any, *,
                                  scope: dict[str, Any] | None = None, pair_observer: Any = None):
        """Bind one generation to the supported packed expert execution seam."""
        from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer, TemporalExpertRun
        from mirai.core.moe.storage.physical_weights import PhysicalExpertPairSource

        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("Temporal expert execution requires CUDA.")
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        use_features = bool(inference.temporal_expert_feature_cache)
        use_prefetch = self._moe_optimization_policy.expert_device_cache_policy in {"oled_temporal", "mira_hot_stage"}
        use_learned = bool(getattr(inference, "learned_expert_prefetch", False))
        spec_path = str(getattr(inference, "spec_prefetch_artifact_path", "") or "").strip()
        predictor_path = str(getattr(inference, "learned_expert_prefetch_predictor_path", "") or "").strip()
        if (predictor_path or pair_observer is not None) and not use_learned:
            raise ValueError("Cross-step prediction requires learned expert prefetch.")
        if predictor_path and pair_observer is not None:
            raise ValueError("Cross-step calibration requires an empty predictor path.")
        recovery_path = str(getattr(inference, "expert_miss_surrogate_path", "") or "").strip()
        folding_mode = str(getattr(inference, "expert_folding_mode", "off")).strip().lower()
        if folding_mode not in {"off", "video_warmup_pruning", "scalar_folding"}:
            raise ValueError("Unsupported expert folding mode.")
        if recovery_path and (use_features or use_learned or folding_mode != "off"
                              or self._moe_optimization_policy.expert_device_cache_policy != "oled_temporal"
                              or int(getattr(inference, "temporal_expert_cpu_max_misses", 0))):
            raise ValueError("Expert recovery requires oled_temporal weights and excludes other expert policies.")
        if folding_mode == "scalar_folding":
            if use_features or use_prefetch or use_learned:
                raise ValueError("Scalar folding cannot be combined with temporal feature or weight caching.")
            if torch.cuda.get_device_capability(target) < (8, 0):
                raise ValueError("Scalar folding requires CUDA SM80+.")
            from mirai.core.models.lingbot_video.scalar_expert_folding import scalar_folding_execution

            with scalar_folding_execution(self, inference.expert_folding_bundle_path, target) as run:
                yield run
            return
        use_pruning = folding_mode == "video_warmup_pruning"
        if use_learned and (
            not use_prefetch or use_features or use_pruning
            or self._cache_aware_routing_mode not in {"joint_aux", "joint_spatiotemporal"}
            or not self._joint_cache_checkpoint_loaded
        ):
            raise ValueError("Learned prefetch requires matching loaded joint scorer state and temporal weights without feature reuse or pruning.")
        if spec_path and (
            not use_prefetch or self._moe_optimization_policy.expert_device_cache_policy != "oled_temporal"
            or use_features or use_pruning or use_learned or recovery_path
            or self._cache_aware_routing_mode != "off"
        ):
            raise ValueError("Speculative prefetch requires OLED weights and unmodified native routing.")
        if not (use_features or use_prefetch or use_pruning):
            raise ValueError("Temporal expert execution requires an enabled temporal policy.")
        if use_features and use_pruning:
            raise ValueError("Temporal feature reuse cannot be combined with warmup pruning.")
        if torch.cuda.get_device_capability(target) < (8, 0):
            raise ValueError("Temporal expert execution requires CUDA SM80+.")
        if use_features or recovery_path:
            import importlib.util

            if importlib.util.find_spec("triton") is None:
                raise ValueError("Temporal feature reuse requires Triton.")
        policy = self._moe_optimization_policy
        if (self._moe_routing_mode != "token_choice"
                or policy.moe_routed_gemm != "disabled"
                or policy.moe_expert_autograd != "standard"
                or policy.moe_activation_backend != "torch"
                or (policy.moe_gemm_backend_forward or policy.moe_gemm_backend) not in {"auto", "bmm"}):
            raise ValueError("Temporal expert execution requires the standard direct token-choice backend.")
        layers = []
        projection_names = None
        cache_namespaces: set[str] = set()
        for index, block in enumerate(self.transformer.blocks):
            ffn = block.ffn
            if not isinstance(ffn, LingBotVideoSparseMoeBlock):
                continue
            owner = ffn.experts
            if type(owner) is not CompressedGroupedExperts:
                raise ValueError("Temporal expert execution requires compressed grouped experts.")
            physical_source = owner._physical_weight_provider
            factor_source = (isinstance(physical_source, PhysicalExpertPairSource)
                             and physical_source.representation == "svd_u_vt.v1"
                             and policy.expert_device_cache_policy == "mira_hot_stage"
                             and not use_pruning and not use_features and not use_learned)
            if (type(owner) is not CompressedGroupedExperts
                    or owner._quant_format != "int8"
                    or owner.expert_weight_access != "chunked_dequant"
                    or int(owner.expert_dequant_chunk_size) < 2
                    or getattr(ffn._mirai_moe_kernel_backend, "name", "") != "torch_chunked"
                    or (owner.expert_lora and not use_learned) or owner._routed_adapter_gate is not None
                    or (physical_source is not None and not factor_source)
                    or owner.has_logical_expert_aliases() or owner._expert_deletion_plan is not None
                    or owner._expert_rotation_keys or owner.has_ragged_intermediate_widths()
                    or owner._flexmoe_channel_mask is not None
                    or owner._prototype_calibration_observer is not None
                    or owner._whitening_calibration_observer is not None
                    or owner._flexmoe_taylor_observer is not None
                    or owner.active_routed_output_observer() is not None
                    or owner.active_routed_intermediate_observer() is not None
                    or ffn.chain_of_experts is not None or ffn._mirai_token_chunk_policy is not None
                    or ffn.router._expert_choice_extension is not None
                    or ffn.router._lightweight_expert_extension is not None
                    or ffn.adjugate_experts is not None
                    or ffn._mirai_adjugate_expert_extension is not None
                    or ffn._mirai_expert_input_scale is not None
                    or any(getattr(ffn, name, None) is not None for name in (
                        "_mirai_importance_calibration_observer", "_mirai_expert_output_observer",
                        "_mirai_expert_intermediate_observer"))
                    or not owner.expert_mlp_spec.uses_gated_product
                    or owner.expert_mlp_spec.activation != "silu"):
                raise ValueError("Temporal expert execution requires compatible packed INT8 or SVD SwiGLU experts.")
            if use_pruning and owner._packed_source is not None:
                raise ValueError("Video warmup pruning requires materialized packed model tensors.")
            if spec_path and owner._packed_source is not None:
                raise ValueError("Speculative prefetch requires materialized packed expert tensors.")
            names = tuple(owner.expert_mlp_spec.tensor_names)
            if projection_names is not None and names != projection_names:
                raise ValueError("Temporal expert layers must share projection identities.")
            projection_names = names
            if use_prefetch:
                namespace = owner._expert_device_cache_namespace
                if (owner._expert_device_cache is not self._expert_device_cache
                        or not namespace or namespace in cache_namespaces):
                    raise ValueError("Temporal prefetch requires unique bindings to the shared expert cache.")
                cache_namespaces.add(namespace)
            if use_features and not use_prefetch:
                if owner._expert_device_cache.enabled:
                    raise ValueError("Temporal feature reuse requires an inactive expert weight cache.")
                for key in names:
                    for suffix in ("int8", "scale"):
                        tensor = getattr(owner, f"{key}_{suffix}", None)
                        if not isinstance(tensor, torch.Tensor) or tensor.device != target:
                            raise ValueError("Temporal feature reuse requires CUDA-resident packed expert tensors.")
            layers.append(TemporalExpertLayer(f"blocks.{index}.ffn.experts", owner))
        if any(getattr(layer.owner, "_temporal_expert_run", None) is not None for layer in layers):
            raise RuntimeError("Temporal expert execution is already active.")
        if use_pruning:
            from mirai.core.moe.runtime.dynamic_expert_folding import require_warmup_pruning_evidence

            require_warmup_pruning_evidence(self.transformer)
        run = TemporalExpertRun(
            tuple(layers), model=str(id(self.transformer)), device=target,
            planner=self._device_residency_planner,
            feature_threshold=(float(inference.temporal_expert_feature_cache_cosine_threshold)
                               if use_features else None),
            feature_span=int(inference.temporal_expert_feature_cache_max_reuse_span),
            feature_capacity_bytes=int(inference.temporal_expert_feature_cache_capacity_gib * (1024 ** 3)),
            prefetch_cache=self._expert_device_cache if use_prefetch else None,
            cpu_max_misses=int(getattr(inference, "temporal_expert_cpu_max_misses", 0)),
            warmup_pruning=use_pruning,
            version_module=self.transformer if use_pruning else None,
            route_history=not use_learned,
            lookahead_layers=getattr(inference, "temporal_expert_lookahead_layers", 1),
            tier_profile_path=policy.expert_device_cache_cost_profile_path,
        )
        learned_run = None
        spec_run = None
        try:
            if recovery_path:
                from mirai.core.models.lingbot_video.expert_miss_surrogate import (
                    recovery_layout, recovery_runtime_identity,
                )

                run.configure_recovery(
                    recovery_path, module=self.transformer,
                    runtime=lambda: recovery_runtime_identity(self, target),
                    layout=lambda: recovery_layout(self, tuple(layers)),
                )
            for layer in layers:
                if getattr(layer.owner, "_temporal_expert_run", None) is not None:
                    raise RuntimeError("Temporal expert execution is already active.")
                layer.owner._temporal_expert_run = run
            if use_learned:
                from mirai.core.models.lingbot_video.learned_expert_prefetch import LearnedExpertPrefetchRun

                predictor = None
                if predictor_path:
                    from mirai.core.models.lingbot_video.learned_expert_predictor import (
                        load_predictor, predictor_lineage,
                    )

                    lineage = predictor_lineage(self, tuple(layers), target, scope)
                    predictor = load_predictor(predictor_path, lineage=lineage, device=target)
                learned_run = LearnedExpertPrefetchRun(self.transformer, run, predictor=predictor,
                                                       pair_observer=pair_observer)
                learned_run.attach()
            if spec_path:
                from mirai.core.models.lingbot_video.spec_prefetch import SpecPrefetchRun, spec_prefetch_lineage
                from mirai.core.moe.runtime.spec_prefetch import SpecPrefetchArtifact

                lineage = spec_prefetch_lineage(self, tuple(layers), target, scope)
                artifact = SpecPrefetchArtifact.load(spec_path, expected_lineage=lineage)
                spec_run = SpecPrefetchRun(self.transformer, run, artifact, self._device_residency_planner)
                spec_run.attach()
            yield spec_run if spec_run is not None else (learned_run if learned_run is not None else run)
        finally:
            try:
                if spec_run is not None:
                    spec_run.close()
                if learned_run is not None:
                    learned_run.close()
            finally:
                try:
                    for layer in layers:
                        if getattr(layer.owner, "_temporal_expert_run", None) is run:
                            del layer.owner._temporal_expert_run
                finally:
                    run.close()

    def configure_domain_expert_specialization(
        self, policy: DomainExpertSpecializationController
    ) -> None:
        configure_lingbot_domain_expert_specialization(self, policy)

    def configure_router_distillation(
        self, policy: RouterDistillationController
    ) -> None:
        configure_lingbot_router_distillation(self, policy)

    def configure_router_stage_schedule(
        self, policy: RouterStageScheduleController
    ) -> None:
        configure_lingbot_router_stage_policy(self, policy)

    def configure_diversity_routing(
        self, policy: DiversityAwareRoutingController
    ) -> None:
        configure_lingbot_diversity_routing(self, policy)

    def configure_expert_dropout(self, policy: ExpertDropoutController) -> None:
        configure_lingbot_expert_dropout(self, policy)

    def configure_router_temperature(
        self, policy: RouterTemperatureController
    ) -> None:
        configure_lingbot_router_temperature(self, policy)

    def configure_selective_sinkhorn(
        self, policy: SelectiveSinkhornController
    ) -> None:
        configure_lingbot_selective_sinkhorn(self, policy)

    def configure_prototypical_routing(
        self, policy: PrototypicalRoutingSpec
    ) -> None:
        configure_lingbot_prototypical_routing(self, policy)

    def configure_sharp_moe(self, policy: SharpMoESpec) -> None:
        configure_lingbot_sharp_moe(self, policy)

    def configure_dataset_routing(self, policy: DatasetRoutingPolicy) -> None:
        errors = policy.validate_model_contract(
            num_experts=int(self.transformer_config.get("num_experts", 0)),
            top_k=int(self.transformer_config.get("num_experts_per_tok", 0)),
        )
        if errors:
            raise ValueError("Invalid LingBot dataset routing policy:\n- " + "\n- ".join(errors))
        self._dataset_routing_policy = policy

    def set_dataset_routing_context(self, context: DatasetRoutingBatch) -> None:
        domains = context.domains
        step = context.step
        training = context.training
        policy = self._dataset_routing_policy
        if not self._moe_router_modules:
            self._collect_moe_router_modules()
        active = bool(training and policy.uses_affinity)
        domain_experts = tuple(
            tuple(policy.expert_affinity[domain]) for domain in domains
        ) if active else ()
        prior_scale = (
            float(policy.routing_prior_weight) * policy.warmup_scale(step)
            if active and policy.specialization_mode == "soft_affinity"
            else 0.0
        )
        hard_active = bool(active and policy.hard_affinity_active(step))
        for router in self._moe_router_modules:
            router.set_dataset_routing_runtime(
                mode=policy.specialization_mode if active else "emergent",
                domain_experts=domain_experts,
                prior_scale=prior_scale,
                hard_active=hard_active,
            )

    def supports_router_subset_progress(self) -> bool:
        return self._router_subset_policy is not None

    def supports_balance_loss_schedule_progress(self) -> bool:
        return self._moe_balance_loss_schedule is not None

    def set_balance_loss_schedule_progress(self, *, step: int) -> None:
        schedule = self._moe_balance_loss_schedule
        if schedule is None:
            return
        current_step = int(step)
        self._moe_aux_loss_weight = schedule.weight(
            self._moe_aux_loss_base_weight,
            step=current_step,
        )
        self._moe_balance_loss_step = current_step

    def supports_progressive_sparsification_progress(self) -> bool:
        return self._progressive_sparsification_policy is not None

    def set_progressive_sparsification_progress(self, *, step: int) -> None:
        policy = self._progressive_sparsification_policy
        if policy is None:
            return
        current_step = int(step)
        for layer_index, router in enumerate(self._moe_router_modules):
            router.top_k = policy.top_k(
                layer_index=layer_index,
                step=current_step,
            )
        self._progressive_sparsification_step = current_step

    def set_router_subset_progress(self, *, step: int, seed: int) -> None:
        """Distribute the per-step expert-subset routing state to all routers.

        Computes the annealed subset size once and installs a deterministic
        per-(seed, step, layer) sampling seed on each router. No-op when the
        subset policy is disabled or has annealed to spanning every expert.
        """
        policy = self._router_subset_policy
        if policy is None:
            return
        if not self._moe_router_modules:
            self._collect_moe_router_modules()
        num_experts = int(self.transformer_config.get("num_experts", 0))
        if num_experts <= 1:
            return
        base = int(seed)
        for idx, router in enumerate(self._moe_router_modules):
            settings = (
                self._layer_router_policy.resolve(idx)
                if self._layer_router_policy is not None
                else None
            )
            top_k = int(router.top_k)
            initial_fraction = (
                None if settings is None else float(settings.subset_fraction)
            )
            size = policy.subset_size(
                num_experts=num_experts,
                top_k=top_k,
                step=int(step),
                initial_fraction=initial_fraction,
            )
            active = size < num_experts
            layer_seed = (
                base * 1000003 + int(step) * 9176 + idx * 61
            ) & 0x7FFFFFFF
            router.set_subset_runtime(
                active=active,
                size=size,
                pool_factor=float(policy.pool_factor),
                seed=int(layer_seed),
                kl_weight=float(policy.kl_weight),
            )

    def _mutable_routing_state_dict(
        self,
        *,
        include_router_bias: bool = True,
    ) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if include_router_bias:
            for name, module in self.transformer.named_modules():
                if isinstance(module, LingBotVideoRouter):
                    state[f"moe_router_bias.{name}"] = (
                        module.e_score_correction_bias.detach().cpu().clone()
                    )
        self._ensure_router_fp32_master()
        if self._router_fp32_master:
            for name, tensor in self._router_fp32_master.state_dict().items():
                state[f"router_fp32_master.{name}"] = tensor
        if self._routing_health_enabled:
            state.update(router_drift_checkpoint_state(self._router_drift_tracker))
        state.update(
            phi_balance_state.optional_phi_balance_checkpoint_state(
                self._phi_balance_controller
            )
        )
        return state

    def _load_mutable_routing_state(self, state: dict[str, Any]) -> None:
        modules = dict(self.transformer.named_modules())
        adapter_type = str(state.get("adapter_type", "lora")).strip().lower()
        checkpoint_owned = str(state.get("model_type", "")).strip().lower() == "lingbot-video"
        require_router_bias = (
            adapter_type not in {"selected_expert", "sparse_delta"}
            or self._moe_bias_update_rate > 0.0
        )
        expected_bias_keys = (
            {
                f"moe_router_bias.{name}"
                for name, module in modules.items()
                if isinstance(module, LingBotVideoRouter)
            }
            if require_router_bias
            else set()
        )
        provided_bias_keys = {
            str(key) for key in state if str(key).startswith("moe_router_bias.")
        }
        if checkpoint_owned and provided_bias_keys != expected_bias_keys:
            missing = sorted(expected_bias_keys - provided_bias_keys)
            extra = sorted(provided_bias_keys - expected_bias_keys)
            raise ValueError(
                "Mutable router-bias state must match the configured routers "
                f"exactly (missing={missing[:4]}, extra={extra[:4]})."
            )
        with torch.no_grad():
            for key, value in state.items():
                if not str(key).startswith("moe_router_bias."):
                    continue
                name = str(key)[len("moe_router_bias.") :]
                router = modules.get(name)
                if not isinstance(router, LingBotVideoRouter):
                    raise ValueError(
                        f"Adapter state contains correction bias for unknown router '{name}'."
                    )
                tensor = torch.as_tensor(value).to(
                    device=router.e_score_correction_bias.device,
                    dtype=router.e_score_correction_bias.dtype,
                )
                if tensor.shape != router.e_score_correction_bias.shape:
                    raise ValueError(
                        f"Router correction bias '{name}' has shape {tuple(tensor.shape)}, "
                        f"expected {tuple(router.e_score_correction_bias.shape)}."
                    )
                router.e_score_correction_bias.copy_(tensor)
        prefix = "router_fp32_master."
        master_state = {
            str(key)[len(prefix) :]: value
            for key, value in state.items()
            if str(key).startswith(prefix)
        }
        self._ensure_router_fp32_master()
        expected_master_keys = (
            set(self._router_fp32_master.state_dict())
            if self._router_fp32_master
            else set()
        )
        if checkpoint_owned and set(master_state) != expected_master_keys:
            missing = sorted(expected_master_keys - set(master_state))
            extra = sorted(set(master_state) - expected_master_keys)
            raise ValueError(
                "Router FP32-master state must match the configured trainable "
                f"routers exactly (missing={missing[:4]}, extra={extra[:4]})."
            )
        if self._router_fp32_master:
            self._router_fp32_master.load_state_dict(master_state)
        load_router_drift_checkpoint_state(self._router_drift_tracker, state)
        phi_balance_state.load_optional_phi_balance_checkpoint_state(
            self._phi_balance_controller, state
        )

    def load_adapter_state(self, state: dict[str, Any]) -> None:
        if self._vsqa_inference:
            self.transformer._mirai_vsqa_loaded_lineage = None
        payload = state.get("adapter_state") if isinstance(state, dict) else None
        if isinstance(payload, dict):
            state = payload
        if isinstance(state, dict) and state.get("adapter_type") in {
            "selected_expert",
            "sparse_delta",
        }:
            self.load_state_dict(state)
            return
        if self._lora_report is None:
            raise ValueError(
                "LingBot-Video adapter config must be applied before loading "
                "adapter state."
            )
        vsqa_state = self._validate_vsqa_training_state(state)
        # The fp32 router master is namespaced but its leaf names embed the LoRA
        # module names (lora_a/lora_b), so strip it before the LoRA loader, which
        # rejects unknown lora-shaped keys. It is restored separately below.
        lora_state = {
            key: value
            for key, value in state.items()
            if key != "vsqa_training" and not str(key).startswith(
                (
                    "router_fp32_master.",
                    "router_drift.",
                    "phi_balance.",
                    LIGHTWEIGHT_EXPERT_STATE_PREFIX,
                    ADJUGATE_EXPERT_STATE_PREFIX,
                    DECOUPLED_ROUTING_STATE_PREFIX,
                    CHAIN_OF_EXPERTS_STATE_PREFIX,
                    PROTOTYPICAL_ROUTING_STATE_PREFIX,
                    "cache_aware_maskcoft.",
                    "cache_aware_joint_aux.",
                    "cache_aware_joint_spatial.",
                    SHARP_MOE_STATE_PREFIX,
                )
            )
        }
        load_lora_state_dict(self.transformer, lora_state)
        load_lightweight_expert_state(self.transformer, state)
        load_adjugate_expert_state(self.transformer, state)
        load_decoupled_routing_state(self.transformer, state)
        load_chain_of_experts_state(self.transformer, state)
        load_prototypical_routing_state(self.transformer, state)
        self._load_cache_aware_state(state)
        load_sharp_moe_state(self.transformer, state)
        if self._tc_gate is not None:
            gate_prefix = "tc_gate."
            gate_state = {
                str(key)[len(gate_prefix) :]: value
                for key, value in state.items()
                if str(key).startswith(gate_prefix)
            }
            if gate_state:
                self._tc_gate.load_state_dict(gate_state)
        self._load_mutable_routing_state(state)
        if vsqa_state is not None:
            for name, gate in self._vsqa_gates().items():
                gate.load_state_dict(vsqa_state["gates"][name], strict=True)
                gate._mirai_vsqa_name = name
            self.set_vsqa_training_progress(step=vsqa_state["step"])
            self._vsqa_checkpoint_version = vsqa_state["version"]
            if self._vsqa_inference:
                self.transformer._mirai_vsqa_loaded_lineage = (
                    f"lingbot-vsqa:v2:{vsqa_state['base_fingerprint']}:{vsqa_state['step']}:"
                    f"{self._vsqa_policy.cube}:{self._vsqa_policy.sparsity!r}"
                )

    def get_adapter_quantization_modules(self) -> list[Any]:
        return [module for _, module in iter_lora_modules(self.transformer)]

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
            router_quantization_policy=True,
            moe_kernel_backend=True,
            trainable_parameter_offload=True,
        )

    def configure_trainable_parameter_offload(self, enabled: bool) -> None:
        self._trainable_parameter_offload = bool(enabled)

    def get_expert_tensor_specs(self) -> list[ExpertTensorSpec]:
        specs: list[ExpertTensorSpec] = []
        for module_name, module in self.transformer.named_modules():
            if isinstance(module, LingBotVideoRouter):
                specs.append(
                    ExpertTensorSpec(
                        name=f"{module_name}.weight",
                        owner_module=module_name,
                        tensor_name="weight",
                        role="router",
                        layout=("out", "in"),
                        shape=module.router_weight_shape(),
                        dtype=module.router_weight_dtype(),
                        quantizable=False,
                        adapter_targetable=True,
                        routed=False,
                        router=True,
                    )
                )
                continue
            if not (
                _is_lingbot_grouped_experts(module)
                or isinstance(module, CompressedGroupedExperts)
            ):
                continue
            execution_spec = getattr(
                module,
                "mirai_expert_mlp_spec",
                LINGBOT_EXPERT_MLP_EXECUTION_SPEC,
            )
            for projection in execution_spec.projections:
                tensor_name = projection.tensor_name
                role = projection.role
                specs.append(
                    ExpertTensorSpec(
                        name=f"{module_name}.{tensor_name}",
                        owner_module=module_name,
                        tensor_name=tensor_name,
                        role=role,
                        layout=("expert", "out", "in"),
                        shape=_shape_of_expert_tensor(module, tensor_name),
                        dtype=_dtype_of_expert_tensor(module, tensor_name),
                        quantizable=True,
                        adapter_targetable=True,
                        routed=True,
                    )
                )
        return list(validate_expert_tensor_specs(specs))

    def configure_moe_optimization_policy(self, policy: MoEOptimizationPolicy) -> None:
        if (policy.moe_packed_backward != "reference" or policy.moe_activation_quant != "none"
                or policy.moe_packed_autotune_warmup or policy.moe_capture_packed_compute_island):
            raise ValueError("LingBot does not implement the packed grouped MoE policy.")
        if self._vsqa_policy is not None and policy.router_quantization != "disabled":
            raise ValueError("VSQA base lineage does not support runtime router quantization.")
        if policy.expert_cpu_offload_policy != "static_tokens":
            raise ValueError("LingBot does not implement heterogeneous expert scheduling.")
        if policy.moe_expert_autograd == "relay_per_expert":
            access = _expert_access_from_policy(policy)
            if (
                self._frozen_weight_quantization not in {"int8", "nf4"}
                or access not in {"active_dequant", "chunked_dequant"}
                or policy.kernel_backend not in {"auto", "torch"}
                or policy.moe_routed_gemm != "disabled"
                or policy.moe_routed_gemm_tuning != "off"
                or policy.moe_dispatch_counting_sort
                or policy.moe_dispatch != "vectorized"
                or policy.moe_dispatch_preprocess != "host"
                or policy.moe_gemm_backend != "auto"
                or policy.moe_gemm_backend_forward not in {"", "auto"}
                or policy.moe_gemm_backend_dx not in {"", "auto"}
                or policy.moe_gemm_backend_dw not in {"", "auto"}
                or policy.pytorch_grouped_mm_dw
                or policy.moe_activation_backend != "torch"
            ):
                raise ValueError(
                    "Relay requires INT8 or NF4 compressed LingBot experts, active/chunked "
                    "dequant, host routing, and the default unfused GEMM backend."
                )
        if policy.router_quantization == "int8_per_channel":
            if self._router_fp32_master_enabled:
                raise ValueError(
                    "INT8 router storage cannot be combined with "
                    "model.params.router_fp32_master=true."
                )
            calibration_path = str(
                policy.router_quantization_calibration_path
            ).strip()
            if calibration_path:
                artifact = load_router_quantization_calibration(calibration_path)
                apply_router_quantization_calibration(
                    _build_router_quantization_targets(self.transformer),
                    artifact,
                )
            else:
                for module in self.transformer.modules():
                    if isinstance(module, LingBotVideoRouter):
                        module.enable_int8_weight()
        access = _expert_access_from_policy(policy)
        if policy.moe_dispatch_counting_sort:
            if self._frozen_weight_quantization in {"", "none"}:
                raise ValueError("counting-sort dispatch requires compressed LingBot-Video experts.")
            if access not in {"chunked_dequant", "fused_kernel"} or policy.expert_dequant_chunk_size <= 1:
                raise ValueError("counting-sort dispatch requires chunked expert access with chunk size > 1.")
            if policy.kernel_backend not in {"auto", "torch", "compiled_packed", "rotated_int8"}:
                raise ValueError("counting-sort dispatch requires a direct-routed compressed expert backend.")
            if (policy.moe_gemm_backend_forward or policy.moe_gemm_backend) == "deepgemm_fp8":
                raise ValueError("counting-sort dispatch is not implemented by DeepGEMM FP8 routing.")
            if policy.moe_routed_gemm != "disabled":
                raise ValueError("counting-sort dispatch cannot be combined with routed GEMM.")
        self._moe_optimization_policy = policy
        routed_mode = str(policy.moe_routed_gemm)
        if policy.moe_permutation_elision or policy.moe_tile_skip_null_experts:
            routed_mode = "triton"
        routed_backend = None
        if routed_mode != "disabled":
            failures = []
            if self._frozen_weight_quantization not in {"", "none"}:
                failures.append("resident uncompressed BF16 experts")
            if access not in {"auto", "disabled", "full_dequant"}:
                failures.append("resident expert access")
            if policy.kernel_backend not in {"auto", "torch"}:
                failures.append("no competing MoE kernel backend")
            observer_active = any(
                (
                    getattr(block.ffn, "_mirai_importance_calibration_observer", None) is not None
                    or getattr(block.ffn, "_mirai_expert_output_observer", None) is not None
                    or getattr(block.ffn, "_mirai_expert_intermediate_observer", None) is not None
                )
                for block in self.transformer.blocks
            )
            if observer_active:
                failures.append("no active routed expert observers")
            if failures and routed_mode == "triton":
                raise ValueError(
                    "memory.moe_routed_gemm='triton' requires "
                    + ", ".join(failures)
                    + "."
                )
            if not failures:
                routed_backend = LingBotRoutedTritonBackend(routed_mode)
        if (
            float(policy.expert_device_cache_gib) > 0.0
            and self._frozen_weight_quantization != "int8"
        ):
            raise ValueError(
                "memory.expert_device_cache_gib > 0 requires "
                "memory.frozen_weight_quantization='int8'."
            )
        if policy.kernel_backend == "megablocks" and access != "full_dequant":
            raise ValueError(
                "LingBot-Video MegaBlocks requires expert_weight_access='full_dequant'; "
                "use moe_kernel_backend='torch' for active/chunked direct routing."
            )
        if policy.kernel_backend == "rotated_int8" and access not in {
            "chunked_dequant",
            "fused_kernel",
        }:
            raise ValueError(
                "LingBot-Video rotated_int8 requires "
                "expert_weight_access='chunked_dequant'."
            )
        if policy.kernel_backend == "rotated_int8" and self._frozen_weight_quantization != "int8":
            raise ValueError(
                "memory.moe_kernel_backend='rotated_int8' requires "
                "memory.frozen_weight_quantization='int8'."
            )
        if policy.kernel_backend == "compiled_packed":
            if self._frozen_weight_quantization not in {
                "gguf_iq4",
                "gguf_iq3",
                "gguf_iq2",
                "mxfp8_e4m3",
                "mxfp4",
                "nvfp4",
            }:
                raise ValueError(
                    "memory.moe_kernel_backend='compiled_packed' requires GGUF, "
                    "MXFP4, or NVFP4 frozen experts."
                )
            if access not in {"active_dequant", "chunked_dequant"}:
                raise ValueError(
                    "compiled_packed requires active_dequant or chunked_dequant."
                )
        effective_kernel_backend = policy.kernel_backend
        if access == "fused_kernel":
            if self._frozen_weight_quantization != "int8":
                raise ValueError(
                    "LingBot-Video fused_kernel expert access requires "
                    "memory.frozen_weight_quantization='int8'."
                )
            if policy.kernel_backend not in {"auto", "rotated_int8"}:
                raise ValueError(
                    "fused_kernel expert access owns its packed INT8 operation; "
                    "memory.moe_kernel_backend must be 'auto' or 'rotated_int8'."
                )
            effective_kernel_backend = "rotated_int8"
        kernel_backend = routed_backend or build_moe_kernel_backend(
            effective_kernel_backend,
            direct_routed=access in {"active_dequant", "chunked_dequant", "fused_kernel"},
            flashinfer_graph_max_tokens=policy.flashinfer_graph_max_tokens,
        )
        old_backends = {id(block.ffn._mirai_moe_kernel_backend): block.ffn._mirai_moe_kernel_backend
                        for block in self.transformer.blocks}
        for old_backend in old_backends.values():
            close = getattr(old_backend, "close", None)
            if callable(close):
                close()
        for block in self.transformer.blocks:
            block.ffn._mirai_moe_kernel_backend = kernel_backend
        self._device_residency_planner = DeviceResidencyPlanner(
            int(policy.device_residency_budget_gib * (1024**3))
        )
        self._expert_device_cache = ExpertDeviceCache(
            int(policy.expert_device_cache_gib * (1024**3)),
            admission_policy=policy.expert_device_cache_policy,
            hysteresis_ratio=policy.expert_device_cache_hysteresis_ratio,
            hysteresis_margin=policy.expert_device_cache_hysteresis_margin,
            hot_fraction=policy.expert_device_cache_hot_fraction,
        )
        self._device_residency_planner.replace(
            "expert_device_cache",
            self._expert_device_cache.snapshot()["capacity_bytes"],
        )
        self._bind_compressed_expert_runtime_policy()

    def _bind_compressed_expert_runtime_policy(self) -> None:
        policy = self._moe_optimization_policy
        access = _expert_access_from_policy(policy)
        for module_name, module in self.transformer.named_modules():
            if isinstance(module, (CompressedGroupedExperts, MixedPrecisionGroupedExperts)):
                module.set_expert_weight_access_policy(
                    expert_weight_access=access,
                    expert_dequant_chunk_size=policy.expert_dequant_chunk_size,
                )
                bind_cache = getattr(module, "bind_expert_device_cache", None)
                if callable(bind_cache):
                    bind_cache(self._expert_device_cache, namespace=module_name)

    def enable_quantized_frozen_weights(
        self,
        quant_type: str,
        **kwargs: Any,
    ) -> None:
        scheme = str(quant_type).strip().lower()
        if scheme not in {
            "fp8",
            "int8",
            "nf4",
            "gguf_iq4",
            "gguf_iq3",
            "gguf_iq2",
            "mxfp8_e4m3",
            "mxfp4",
            "nvfp4",
            "w4a8",
        }:
            raise ValueError(
                "LingBot-Video quantized frozen weights support only "
                "memory.frozen_weight_quantization='fp8', 'int8', 'nf4', 'gguf_iq4', "
                "'gguf_iq3', 'gguf_iq2', 'mxfp8_e4m3', 'mxfp4', 'nvfp4', or "
                "expert-only 'w4a8'."
            )
        quant_format = normalize_quant_format(scheme)
        strategy = normalize_compressed_weights_strategy(kwargs.pop("strategy", "auto"))
        if strategy in {"auto", "disabled", "none"}:
            strategy = "compressed_weights"
        if strategy != "compressed_weights":
            raise ValueError(
                "LingBot-Video frozen-weight quantization strategy must be "
                "'auto' or 'compressed_weights'."
            )
        policy = self._moe_optimization_policy
        if quant_format != "int8" and policy.kernel_backend == "rotated_int8":
            raise ValueError(
                "memory.moe_kernel_backend='rotated_int8' requires "
                "memory.frozen_weight_quantization='int8'."
            )
        block_size = int(kwargs.pop("block_size", self._nf4_blocksize))
        group_sizes = kwargs.pop("group_sizes", "auto")
        precision_plan_path = str(kwargs.pop("precision_plan_path", "")).strip()
        expert_input_scale_path = str(kwargs.pop("expert_input_scale_path", "")).strip()
        learn_expert_rotations = bool(
            kwargs.pop("learn_expert_rotations", False)
        )
        if quant_format == "w4a8":
            if policy.expert_weight_access != "chunked_dequant":
                raise ValueError(
                    "W4A8 requires memory.expert_weight_access='chunked_dequant'."
                )
            if int(policy.expert_dequant_chunk_size) <= 0:
                raise ValueError("W4A8 requires memory.expert_dequant_chunk_size > 0.")
            if precision_plan_path:
                raise ValueError("W4A8 does not support mixed expert precision plans.")
            if learn_expert_rotations:
                raise ValueError("W4A8 does not support learned expert rotations.")
        rotation_optimization_steps = int(
            kwargs.pop("rotation_optimization_steps", 200)
        )
        rotation_learning_rate = float(
            kwargs.pop("rotation_learning_rate", 0.01)
        )
        rotation_row_chunk_size = int(
            kwargs.pop("rotation_row_chunk_size", 4096)
        )
        rotation_checkpoint_interval = int(
            kwargs.pop("rotation_checkpoint_interval", 25)
        )
        rotation_device = kwargs.pop("rotation_device", "cpu")
        rotation_max_workspace_gib = float(
            kwargs.pop("rotation_max_workspace_gib", 2.0)
        )
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(f"Unsupported LingBot-Video compressed_weights options: {unsupported}.")
        if self.has_quantized_frozen_weights() and expert_input_scale_path:
            raise ValueError("Expert input scales require the floating-source precision-plan path.")
        if self.has_quantized_frozen_weights():
            return
        if self._vsqa_policy is not None:
            raise ValueError("VSQA base lineage does not support runtime base quantization.")
        expert_formats = None
        expert_tensor_formats = None
        scale_targets = None
        scale_artifact = None
        if precision_plan_path:
            precision_plan = load_precision_plan(precision_plan_path)
            if isinstance(precision_plan, ExpertPrecisionPlan):
                expert_formats = precision_plan.formats
            elif isinstance(precision_plan, TensorPrecisionPlan):
                source_tensors = {
                    f"{module_name}.experts.{projection}": getattr(
                        module.experts, projection
                    )
                    for module_name, module in self.transformer.named_modules()
                    if isinstance(module, LingBotVideoSparseMoeBlock)
                    for projection in ("w1", "w2", "w3")
                }
                if (
                    router_tensor_fingerprint(source_tensors)
                    != precision_plan.source_weight_fingerprint
                ):
                    source_tensors.update({
                        f"{module_name}.experts.router": module.router.weight
                        for module_name, module in self.transformer.named_modules()
                        if isinstance(module, LingBotVideoSparseMoeBlock)
                    })
                    if router_tensor_fingerprint(source_tensors) != precision_plan.source_weight_fingerprint:
                        raise ValueError(
                            "Tensor precision plan source-weight fingerprint does "
                            "not match the loaded model."
                        )
                if set(precision_plan.module_names()) != {
                    name.rsplit(".", 1)[0]
                    for name in source_tensors
                    if name.endswith(".w1")
                }:
                    raise ValueError(
                        "Tensor precision plan module topology does not match "
                        "the loaded model."
                    )
                expert_tensor_formats = {
                    name: precision_plan.formats_for_module(name)
                    for name in precision_plan.module_names()
                }
            else:  # pragma: no cover - load_precision_plan is exhaustive
                raise TypeError("Unsupported expert precision plan type.")
            if expert_input_scale_path:
                from mirai.core.moe.calibration.expert_input_scale import ExpertInputScaleArtifact
                from mirai.core.moe.calibration.expert_input_scale import validate_scale_lineage

                if not isinstance(precision_plan, TensorPrecisionPlan):
                    raise ValueError("Expert input scales require a schema-v2 tensor precision plan.")
                if group_sizes != "auto" or self._nvfp4_scale_rule != "standard":
                    raise ValueError("Expert input scales require auto group sizes and standard NVFP4 scaling.")
                provider = get_model_family_provider("lingbot-video")
                scale_targets = provider.build_expert_input_scale_targets(self)
                scale_artifact = ExpertInputScaleArtifact.load(expert_input_scale_path)
                validate_scale_lineage(scale_artifact, precision_plan, scale_targets)
        elif expert_input_scale_path:
            raise ValueError("Expert input scales require a tensor precision plan.")
        report = quantize_compressed_weights_modules(
            self.transformer,
            group_sizes=group_sizes,
            expert_weight_access=_expert_access_from_policy(policy),
            expert_dequant_chunk_size=policy.expert_dequant_chunk_size,
            quant_format=quant_format,
            nf4_blocksize=block_size,
            nvfp4_scale_rule=self._nvfp4_scale_rule,
            replace_linear=quant_format != "w4a8",
            expert_formats=expert_formats,
            expert_tensor_formats=expert_tensor_formats,
            learn_expert_rotations=learn_expert_rotations,
            rotation_optimization_steps=rotation_optimization_steps,
            rotation_learning_rate=rotation_learning_rate,
            rotation_row_chunk_size=rotation_row_chunk_size,
            rotation_checkpoint_interval=rotation_checkpoint_interval,
            rotation_device=rotation_device,
            rotation_max_workspace_gib=rotation_max_workspace_gib,
            expert_mlp_execution_spec=get_model_family_provider(
                "lingbot-video"
            ).expert_mlp_execution_spec,
        )
        if quant_format == "w4a8" and (
            report.linear_modules != 0 or report.grouped_expert_modules <= 0
        ):
            raise ValueError(
                "W4A8 must replace routed grouped experts only; dense replacement "
                "or an empty expert set is unsupported."
            )
        combined = combine_compressed_weights_reports(self._compressed_weights_report, report)
        if combined is None or combined.replaced_modules <= 0:
            raise ValueError("LingBot-Video compressed_weights found no quantizable frozen weights.")
        self._compressed_weights_report = combined
        self._bind_compressed_expert_runtime_policy()
        if precision_plan_path:
            mixed_backend = build_moe_kernel_backend(
                "torch_chunked",
                direct_routed=True,
            )
            for transformer_block in self.transformer.blocks:
                transformer_block.ffn._mirai_moe_kernel_backend = mixed_backend
        if scale_targets is not None and scale_artifact is not None:
            from mirai.core.moe.calibration.expert_input_scale import ExpertInputScale

            for name, target in scale_targets.items():
                if not isinstance(target.host.experts, MixedPrecisionGroupedExperts):
                    raise ValueError("Expert input scale requires mixed packed expert projections.")
            for name, target in scale_targets.items():
                scale = ExpertInputScale(scale_artifact.scales[name]).to(target.host.router.weight.device)
                target.host.set_expert_input_scale(scale)
        # Frozen-weight quantization exposes ActiveExpertLoRA hosts. Attach any
        # configured shared condenser factors idempotently.
        if self._condenser_rank > 0 and self._lora_report is not None:
            attached = enable_expert_lora_condensers(
                self.transformer,
                rank=self._condenser_rank,
                alpha=self._condenser_alpha,
                init=self._condenser_init,
            )
            if attached == 0:
                logger.warning(
                    "adapter.condenser_rank=%d set but no routed-expert adapters "
                    "accept a condenser after quantization (target_preset may "
                    "not include expert tensors).",
                    self._condenser_rank,
                )
            else:
                logger.info(
                    "Condenser LoRA attached to %d routed-expert adapters "
                    "post-quantization (rank=%d).",
                    attached,
                    self._condenser_rank,
                )
        if self._use_lora_fa and self._lora_report is not None:
            apply_lora_fa(self.transformer)

    def enable_structured_expert_sparsity(self, mode: str) -> None:
        normalized = str(mode).strip().lower()
        if normalized != "2:4":
            raise ValueError("LingBot-Video structured expert sparsity supports only '2:4'.")
        if self.has_quantized_frozen_weights():
            raise ValueError("2:4 expert execution cannot be combined with packed quantization.")
        replaced = apply_structured_2_4_experts(self.transformer, backend="auto")
        if replaced <= 0:
            raise ValueError("No native grouped expert tensors were available for 2:4 sparsity.")
        kernel_backend = build_moe_kernel_backend("torch_chunked", direct_routed=True)
        for block in self.transformer.blocks:
            block.ffn._mirai_moe_kernel_backend = kernel_backend

    def has_quantized_frozen_weights(self) -> bool:
        return self._compressed_weights_report is not None

    def get_quantized_frozen_weight_report(self) -> dict[str, Any] | None:
        if self._compressed_weights_report is None:
            return None
        report = self._compressed_weights_report
        quant_format = normalize_quant_format(self._frozen_weight_quantization)
        return {
            "strategy": "compressed_weights",
            "quant_format": quant_format,
            "linear_modules": report.linear_modules,
            "grouped_expert_modules": report.grouped_expert_modules,
            "quantized_tensors": report.quantized_tensors,
            "quantized_numel": report.quantized_numel,
            "expert_weight_access": report.expert_weight_access,
            "expert_dequant_chunk_size": report.expert_dequant_chunk_size,
            "quantized_experts_on_load": self._quantized_experts_on_load,
        }

    def get_sparse_moe_capabilities(self) -> SparseMoECapabilities:
        return SparseMoECapabilities(
            is_sparse_moe=True,
            architecture="lingbot_video",
            routing=(
                "expert_choice_capacity"
                if self._moe_routing_mode == "expert_choice"
                else "token_choice_top_k_group_limited"
            ),
            routing_granularity="joint_video_text_token",
            num_routed_experts=int(self.transformer_config.get("num_experts", 0)),
            num_shared_experts=int(self.transformer_config.get("n_shared_experts") or 0),
            num_activated_experts=int(self.transformer_config.get("num_experts_per_tok", 0)),
            emits_router_metrics=True,
            notes=(
                "Native Apache-2.0 LingBot-Video transformer port.",
                "Training path consumes cached video latents and cached text embeddings.",
                "Expert-parallel cross-rank dispatch is outside the supported surface.",
                "Native VAE/text encoder loading is provider-owned.",
            ),
        )

    def get_training_auxiliary_losses(self) -> dict[str, Any]:
        losses = self._last_auxiliary_losses
        self._last_auxiliary_losses = {}
        return dict(losses)

    def get_training_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)

    def collect_moe_routing_canaries(self) -> dict[str, float]:
        """Return already-computed detached routing-canary scalars for this step."""
        keys = (
            "moe_expert_output_norm_max_over_median",
            "moe_expert_output_norm_min_over_median",
            "moe_expert_output_norm_coverage",
            "moe_combine_weight_l2_norm",
            "moe_combine_weight_sum",
            "moe_max_tokens_per_expert",
            "moe_gate_max1_over_max2",
            "moe_fp32_routing_flip_rate",
            "moe_fp32_routing_tie_fraction",
            "moe_max_vio_microbatch",
            "moe_max_vio_global",
            "moe_activation_outlier_tail_fraction",
        )
        return {
            key: float(self._last_diagnostics[key])
            for key in keys
            if key in self._last_diagnostics
        }

    def take_balance_gradient_probe(self) -> BalanceGradientProbe | None:
        probe = self._last_balance_gradient_probe
        self._last_balance_gradient_probe = None
        return probe

    def _capture_inference_routing_trace(self, timestep_tensor: Any) -> None:
        """Snapshot each router's last_top_indices for offline routing analysis.

        Called only on configured eval forwards before the router runtime state
        is cleared. Each entry is tagged with an
        auto-incremented forward index and the router's layer index (its ordinal
        among LingBotVideoRouter modules, stable across forwards). Indices go to
        CPU int16. The configured layer stride bounds retained trace volume.
        """
        stride = self._inference_routing_telemetry_layer_stride
        forward_idx = self._inference_routing_forward_idx
        # One scalar timestep per forward: the denoise loop drives a uniform
        # timestep across the batch. NaN when unavailable keeps entries alignable.
        timestep_value = float("nan")
        try:
            if torch.is_tensor(timestep_tensor) and timestep_tensor.numel() > 0:
                timestep_value = float(
                    timestep_tensor.detach().float().reshape(-1)[0].cpu().item()
                )
        except Exception:  # pragma: no cover - telemetry must never break a forward
            timestep_value = float("nan")
        layer_idx = 0
        for module in self.transformer.modules():
            if not isinstance(module, LingBotVideoRouter):
                continue
            current = layer_idx
            layer_idx += 1
            if stride > 1 and (current % stride) != 0:
                continue
            indices = getattr(module, "last_top_indices", None)
            if indices is None:
                continue
            snapshot = (
                indices.detach().to(device="cpu", dtype=torch.int16).contiguous()
            )
            self._inference_routing_trace.append(
                {
                    "forward_idx": forward_idx,
                    "layer_idx": current,
                    "timestep": timestep_value,
                    "num_experts": int(module.num_experts),
                    "top_indices": snapshot,
                }
            )
        self._inference_routing_forward_idx = forward_idx + 1

    def get_inference_routing_trace(self) -> list[dict[str, Any]]:
        """Captured inference routing entries (see _capture_inference_routing_trace)."""
        return list(self._inference_routing_trace)

    def reset_inference_routing_trace(self) -> None:
        """Drop accumulated routing entries and reset the forward counter."""
        self._inference_routing_trace = []
        self._inference_routing_forward_idx = 0

    def get_checkpoint_report(self) -> dict[str, Any] | None:
        if self._checkpoint_report is None:
            return None
        report = self._checkpoint_report
        return {
            "path": report.path,
            "matched_keys": report.matched_keys,
            "missing_keys": list(report.missing_keys),
            "unexpected_keys": list(report.unexpected_keys),
        }

    def set_compute_autocast_dtype(self, dtype: Any) -> None:
        self._compute_autocast_dtype = dtype
        setattr(self.transformer, "_mirai_compute_dtype", dtype)
        for block in self.transformer.blocks:
            setattr(block, "_mirai_compute_dtype", dtype)

    def set_gradient_checkpointing(self, enabled: bool | str) -> None:
        if enabled is True:
            mode = "standard"
        elif enabled is False:
            mode = "off"
        else:
            mode = str(enabled).strip().lower()
        if self._cache_aware_routing_mode in {"maskcoft", "joint_aux", "joint_spatiotemporal"} and mode != "off":
            raise ValueError("Cache-aware training requires gradient checkpointing to be off.")
        self._gradient_checkpointing = mode
        if mode == "moe_only" or getattr(self.transformer, "_mirai_gradient_checkpointing", None) == "moe_only":
            from mirai.core.training.residency.selective_checkpoint import checkpoint_moe

            for block in self.transformer.blocks:
                block._checkpoint_moe = checkpoint_moe if mode == "moe_only" else None
        setattr(self.transformer, "_mirai_gradient_checkpointing", mode)
        if mode == "selective":
            from mirai.core.training.residency.selective_checkpoint import (
                make_selective_checkpoint_context_fn,
            )

            setattr(
                self.transformer,
                "_mirai_selective_checkpoint_context_fn",
                make_selective_checkpoint_context_fn(),
            )
        elif hasattr(self.transformer, "_mirai_selective_checkpoint_context_fn"):
            delattr(self.transformer, "_mirai_selective_checkpoint_context_fn")

    def set_block_swap(
        self,
        *,
        blocks_to_swap: int,
        mode: str,
        block_swap_backward: bool = True,
    ) -> None:
        self.set_weight_residency_strategy(
            strategy="block_swap" if int(blocks_to_swap) > 0 else "disabled",
            blocks_to_swap=blocks_to_swap,
            mode=mode,
            block_swap_backward=block_swap_backward,
        )

    def _block_residency_scores(self) -> dict[int, float] | None:
        """Best-effort per-block hot-mass scores for routing_hot residency.

        Derived from accumulated router assignment counts when present (populated
        during calibration / when moe_bias_update_rate>0). Returns None at cold
        start, so block_residency_priority='routing_hot' safely degrades to
        index-ordered residency until routing stats exist.
        """
        loads = getattr(self, "_pending_router_loads", None)
        if not loads:
            return None
        as_lists: dict[str, list[float]] = {}
        for name, counts in loads.items():
            try:
                as_lists[str(name)] = [float(v) for v in counts.detach().cpu().tolist()]
            except AttributeError:
                as_lists[str(name)] = [float(v) for v in counts]
        return block_scores_from_router_loads(as_lists)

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
        execution_mode: WeightResidencyExecutionMode | str = (
            WeightResidencyExecutionMode.TRAINING
        ),
    ) -> None:
        phase = WeightResidencyExecutionMode.coerce(execution_mode)
        resolved = str(strategy or "disabled").strip().lower()
        if resolved in {"", "none", "off"}:
            resolved = "disabled"
        if resolved not in {"disabled", "block_swap", "stream_disk"}:
            raise ValueError(
                "LingBot-Video weight residency supports disabled, block_swap, "
                "or stream_disk."
            )
        if (
            resolved == "stream_disk"
            and str(block_swap_transfer_strategy).strip().lower() != "per_tensor"
        ):
            raise ValueError(
                "LingBot-Video stream_disk requires "
                "memory.block_swap_transfer_strategy='per_tensor'."
            )
        block_count = len(self.transformer.blocks)
        requested_swap_count = int(blocks_to_swap)
        if resolved == "stream_disk" and requested_swap_count <= 0:
            requested_swap_count = block_count
        swap_count = max(0, min(requested_swap_count, block_count))
        enabled = resolved != "disabled" and swap_count > 0
        # Both preconditions below exist because a training forward feeds a
        # backward: the adapter is what keeps the streamed base frozen, and
        # recompute is what re-materializes an evicted block's weights before
        # backward reads them. An inference forward has neither, so neither
        # precondition describes it.
        if enabled and phase is WeightResidencyExecutionMode.TRAINING:
            if self._lora_report is None:
                raise ValueError(
                    "LingBot-Video H2D residency requires a configured LoRA adapter."
                )
            if self._gradient_checkpointing in {"off", "false", "none", "0", "", "moe_only"}:
                raise ValueError(
                    "LingBot-Video H2D residency requires training.gradient_checkpointing "
                    "to be standard or aggressive."
                )
        resolved_offload_dir = (
            str(offload_dir).strip()
            if resolved == "stream_disk" and offload_dir is not None
            else None
        )
        if resolved == "stream_disk" and not resolved_offload_dir:
            raise ValueError(
                "LingBot-Video stream_disk requires a non-empty offload_dir."
            )
        manager = (
            BlockSwapManager(
                total_blocks=block_count,
                blocks_to_swap=swap_count,
                mode=str(mode),
                block_swap_backward=bool(block_swap_backward),
                block_residency_planner=str(block_residency_planner),
                block_swap_prefetch_depth=int(block_swap_prefetch_depth),
                block_residency_priority=str(block_residency_priority),
                block_swap_transfer_strategy=str(block_swap_transfer_strategy),
                block_scores=self._block_residency_scores(),
                disk_offload_dir=resolved_offload_dir,
            )
            if enabled
            else None
        )
        if self._block_swap_manager is not None:
            self._block_swap_manager.release_device()
        self._weight_residency_strategy = resolved
        self._weight_residency_execution_mode = phase
        self._block_swap_manager = manager
        if self._block_swap_manager is None:
            self._device_residency_planner.replace_many(
                {"block_resident_set": 0, "block_transfer_window": 0}
            )
        self._block_swap_state = {
            "enabled": enabled,
            "blocks_to_swap": swap_count,
            "mode": str(mode).strip().lower(),
            "block_swap_backward": bool(block_swap_backward),
            "weight_residency_strategy": resolved,
            "weight_residency_execution_mode": phase.value,
            "h2d_only_frozen_base": enabled,
            "block_residency_planner": str(block_residency_planner),
            "block_swap_prefetch_depth": int(block_swap_prefetch_depth),
            "block_residency_priority": str(block_residency_priority),
            "block_swap_transfer_strategy": str(
                block_swap_transfer_strategy
            ).strip().lower(),
            "disk_offload_dir": resolved_offload_dir,
            "events": [],
        }
        setattr(self.transformer, "_mirai_block_swap_manager", self._block_swap_manager)
        self._refiner_residency_request = (
            LingBotRefinerResidencyRequest(
                enabled=True,
                blocks_to_swap=swap_count,
                mode=str(mode),
                block_residency_planner=str(block_residency_planner),
                block_swap_prefetch_depth=int(block_swap_prefetch_depth),
                block_residency_priority=str(block_residency_priority),
                block_swap_transfer_strategy=str(block_swap_transfer_strategy),
                offload_dir=(str(offload_dir) if offload_dir else None),
            )
            if enabled and phase is WeightResidencyExecutionMode.INFERENCE
            else None
        )

    def feature_tap_width(self) -> int:
        return int(self.transformer_config["hidden_size"])

    def get_block_swap_units(self) -> list[tuple[int, Any]]:
        return [(idx, block) for idx, block in enumerate(self.transformer.blocks)]

    def get_device_residency_planner(self) -> DeviceResidencyPlanner:
        return self._device_residency_planner

    def get_compilation_regions(self) -> list[CompilationRegion]:
        return [
            CompilationRegion(
                name=f"transformer.blocks.{idx}",
                owner=block,
            )
            for idx, block in enumerate(self.transformer.blocks)
        ]

    def get_activation_offload_regions(self) -> list[ActivationOffloadRegion]:
        return [
            ActivationOffloadRegion(
                name=f"transformer.blocks.{idx}",
                owner=block,
            )
            for idx, block in enumerate(self.transformer.blocks)
        ]

    def configure_compilation_token_buckets(
        self,
        plan: TokenBucketPlan | None,
    ) -> None:
        setattr(self.transformer, "_mirai_compile_token_bucket_plan", plan)

    def get_block_swap_state(self) -> dict[str, Any]:
        state = dict(self._block_swap_state)
        manager = self._block_swap_manager
        if manager is not None:
            state.update(manager.snapshot())
            state["enabled"] = True
            state["weight_residency_strategy"] = self._weight_residency_strategy
            state["weight_residency_execution_mode"] = (
                self._weight_residency_execution_mode.value
            )
            state["h2d_only_frozen_base"] = True
        return state

    def get_device_residency_state(self) -> dict[str, object]:
        return self._device_residency_planner.snapshot()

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
        expert_format = (
            "bf16"
            if quantization in {"", "none", "off", "disabled"}
            else normalize_quant_format(quantization)
        )
        validate_expert_transfer_profile_identity(
            load_expert_transfer_profile(profile_path),
            device=index, volume_path=getattr(self, "_transfer_volume_path", None),
            gpu_name=torch.cuda.get_device_name(index),
            compute_capability=f"{capability[0]}.{capability[1]}",
            expert_format=expert_format,
        )

    def place_offloaded_modules(self, *, device: Any, strategy: str) -> None:
        resolved = str(strategy or "disabled").strip().lower()
        if resolved in {"", "none", "off", "disabled"}:
            self.transformer.to(device=device)
            return
        if resolved not in {"block_swap", "stream_disk"}:
            raise ValueError(
                "LingBot-Video offloaded placement supports block_swap or stream_disk."
            )
        inference_phase = (
            self._weight_residency_execution_mode
            is WeightResidencyExecutionMode.INFERENCE
        )
        if inference_phase:
            # The whole relaxation rests on there being no autograd graph. A
            # module left in training mode would build one, and the block this
            # manager evicts after its forward would then be read again during
            # backward from host memory.
            if bool(self.transformer.training):
                raise RuntimeError(
                    "Inference-mode LingBot-Video block residency requires the "
                    "denoiser in eval(); a training-mode forward retains evicted "
                    "block weights in the autograd graph."
                )
        else:
            if self._lora_report is None:
                raise ValueError("LingBot-Video offloaded placement requires LoRA.")
            if not self.has_quantized_frozen_weights():
                raise ValueError(
                    "LingBot-Video H2D residency requires "
                    "a compressed_weights frozen-weight quantization format."
                )
        manager = self._block_swap_manager
        if manager is None:
            raise RuntimeError(
                "LingBot-Video block residency manager is not configured: "
                f"weight residency strategy '{resolved}' was requested but "
                "no block count was resolved (training.blocks_to_swap for a "
                "training run, inference.blocks_to_swap for an inference run)."
            )
        block_units = self.get_block_swap_units()
        manager.set_block_scores(self._block_residency_scores())
        routed = None
        if manager.uses_intra_block_split:
            strategy_name = manager.snapshot()["block_swap_transfer_strategy"]
            if torch.device(device).type != "cuda":
                raise ValueError(f"{strategy_name} block swap requires CUDA.")
            if self._trainable_parameter_offload or self._moe_optimization_policy.expert_device_cache_gib:
                raise ValueError(
                    f"{strategy_name} cannot share LingBot expert residency with trainable offload or an expert cache."
                )
            if self._runtime_options.moe_expert_backend in {
                "sglang_triton", "triton", "sglang", "sglang_triton_fp8", "triton_fp8", "sglang_fp8",
            }:
                raise ValueError(
                    f"{strategy_name} cannot share LingBot expert residency with SGLang weight caches."
                )
            routed = {
                index: RoutedSwapRegion(block.ffn.experts, block.ffn)
                for index, block in block_units if isinstance(block.ffn, LingBotVideoSparseMoeBlock)
            }
            if any(
                isinstance(module, CompressedGroupedExperts) and module.has_external_weight_storage()
                for index, region in routed.items() if index not in manager.plan.resident_set
                for module in region.weights.modules()
            ):
                raise ValueError(
                    f"{strategy_name} requires registered expert weight buffers in swapped LingBot blocks."
                )
        reservations = manager.estimate_device_residency_reservations(block_units, routed_units=routed)
        self._device_residency_planner.replace_many(reservations)
        excluded = (
            [region.weights for region in routed.values()]
            if manager.uses_routed_experts and routed is not None
            else [module for _, module in block_units]
        )
        self._optimizer_compute_device = torch.device(device)
        if self._trainable_parameter_offload:
            cast_trainable_tensors(
                self.transformer,
                dtype=self._compute_autocast_dtype,
            )
        else:
            move_trainable_tensors(
                self.transformer,
                device=device,
                dtype=self._compute_autocast_dtype,
            )
        move_tensors_outside_modules(
            self.transformer,
            excluded_modules=excluded,
            device=device,
        )
        manager.bind(block_units, device=device, routed_units=routed)
        self._device_residency_planner.replace_many(
            manager.device_residency_reservations()
        )
        setattr(self.transformer, "_mirai_block_swap_manager", manager)

    def flush_runtime_offloads(self) -> None:
        if self._block_swap_manager is not None:
            self._block_swap_manager.reset_step()

    def finish_backward_offloads(self) -> None:
        _clear_router_runtime_state(self.transformer)
        clear_checkpoint_auxiliary_terms(self.transformer)
        clear_checkpoint_intermediate_terms(self.transformer)
        if self._block_swap_manager is not None:
            self._block_swap_manager.finish_backward()

    def sync_optimizer_gradients(self) -> None:
        if self._router_fp32_master:
            self._router_fp32_master.sync_grads_to_master()

    def clear_working_gradients(self) -> None:
        if self._router_fp32_master:
            self._router_fp32_master.clear_working_grads()

    def prepare_optimizer_step(self) -> None:
        if not self._trainable_parameter_offload:
            return
        move_trainable_tensors(
            self.transformer,
            device=self._optimizer_compute_device,
            dtype=self._compute_autocast_dtype,
        )

    def finish_optimizer_step(self) -> None:
        self._apply_router_bias_update()
        # fp32 master: re-materialize the bf16 working router copies from the
        # freshly stepped fp32 masters, then drop the consumed working grads (the
        # optimizer's zero_grad only reaches the masters it holds).
        master = self._router_fp32_master
        if master:
            master.materialize()
            master.clear_working_grads()
        # A completed optimizer step closes the accumulation window; start the
        # next global-batch load window fresh.
        if self._global_batch_load_accumulator is not None:
            self._global_batch_load_accumulator.reset()
        if self._routing_canary_load_accumulator is not None:
            self._routing_canary_load_accumulator.reset()
        if self._trainable_parameter_offload:
            move_trainable_tensors(
                self.transformer,
                device="cpu",
                dtype=self._compute_autocast_dtype,
            )

    def discard_optimizer_step(self) -> None:
        """Discard mutable state accumulated by a skipped optimizer step."""
        self._pending_router_loads = {}
        self.clear_working_gradients()
        if self._global_batch_load_accumulator is not None:
            self._global_batch_load_accumulator.reset()
        if self._routing_canary_load_accumulator is not None:
            self._routing_canary_load_accumulator.reset()
        if self._trainable_parameter_offload:
            move_trainable_tensors(
                self.transformer,
                device="cpu",
                dtype=self._compute_autocast_dtype,
            )

    def _global_batch_prime_injected_fractions(self) -> None:
        """Set each router's injected load fraction from the window-so-far.

        Runs only in global_batch scope. On the first micro-batch of a window the
        accumulator is empty -> the injected fraction is cleared to None, so the
        aux term falls back to the local per-micro-batch bincount (this is what
        keeps accumulation == 1 equivalent to microbatch scope).
        """
        accumulator = self._global_batch_load_accumulator
        if accumulator is None or not self.transformer.training:
            return
        for name, module in self.transformer.named_modules():
            if isinstance(module, LingBotVideoRouter):
                module._mirai_global_batch_load_fraction = accumulator.fraction(name)

    def _global_batch_accumulate_and_inject(self) -> None:
        """Fold this micro-batch's counts into the window and refresh injections."""
        accumulator = self._global_batch_load_accumulator
        if accumulator is not None and self.transformer.training:
            for name, module in self.transformer.named_modules():
                if not isinstance(module, LingBotVideoRouter):
                    continue
                indices = getattr(module, "training_top_indices", None)
                if indices is not None:
                    accumulator.accumulate(
                        name, dispatch_counts(indices, int(module.num_experts))
                    )
                module._mirai_global_batch_load_fraction = accumulator.fraction(name)
        canary_accumulator = self._routing_canary_load_accumulator
        if canary_accumulator is not None and self.transformer.training:
            for name, module in self.transformer.named_modules():
                if not isinstance(module, LingBotVideoRouter):
                    continue
                indices = getattr(module, "training_top_indices", None)
                if indices is not None:
                    canary_accumulator.accumulate(
                        name, dispatch_counts(indices, int(module.num_experts))
                    )

    def _ensure_router_fp32_master(self) -> None:
        """Lazily build the fp32 router master once trainability is resolved.

        Inert (no master, no memory) unless ``router_fp32_master`` is enabled AND
        at least one trainable router parameter exists (train_router on).
        """
        if self._router_fp32_master_built or not self._router_fp32_master_enabled:
            return
        self._router_fp32_master_built = True
        named = [
            (name, param)
            for name, param in self.transformer.named_parameters()
            if param.requires_grad
        ]
        master = RouterFp32Master(named)
        self._router_fp32_master = master if master else None

    def get_router_fp32_master_names(self) -> frozenset[str]:
        """Qualified names whose effective storage is the fp32 master (or empty)."""
        self._ensure_router_fp32_master()
        master = self._router_fp32_master
        return master.mastered_names if master else frozenset()

    def _apply_router_bias_update(self) -> None:
        rate = float(self._moe_bias_update_rate)
        pending = self._pending_router_loads
        self._pending_router_loads = {}
        if rate <= 0.0 or not pending:
            return
        modules = dict(self.transformer.named_modules())
        with torch.no_grad():
            for name, counts_cpu in pending.items():
                router = modules.get(name)
                if not isinstance(router, LingBotVideoRouter):
                    raise RuntimeError(
                        f"Router load state references missing module '{name}'."
                    )
                deviation = counts_cpu - counts_cpu.mean()
                bias = router.e_score_correction_bias
                updated = bias.float().cpu() - rate * deviation.sign().float()
                if self._moe_bias_centering:
                    updated = updated - updated.mean()
                bias.copy_(updated.to(device=bias.device, dtype=bias.dtype))

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if args or kwargs:
            return super().state_dict(*args, **kwargs)
        if self._direct_expert_tuning:
            if not self._selected_expert_plan:
                raise RuntimeError("Direct expert tuning has no bound expert selection.")
            state: dict[str, Any] = {
                "model_type": "lingbot-video",
                "adapter_type": "selected_expert",
                "selected_expert_plan": {
                    name: torch.tensor(ids, dtype=torch.long)
                    for name, ids in sorted(self._selected_expert_plan.items())
                },
            }
            if self._selected_expert_mixed_parameters:
                from mirai.core.training.optim.selected_expert_skew_mesh import OptimizerParameterRole

                roles = self.get_selected_expert_parameter_roles()
                state["selected_expert_mixed_roles"] = {
                    "version": 1,
                    "roles": {name: role.value for name, role in roles.items()},
                }
                for name, role in roles.items():
                    if role != OptimizerParameterRole.EXPERT:
                        parameter = self._selected_expert_mixed_parameters[name][0]
                        state[f"selected_expert_mixed.{name}"] = parameter.detach().cpu().clone()
            for name, module in self.transformer.named_modules():
                if not _is_lingbot_grouped_experts(module):
                    continue
                ids = torch.tensor(
                    self._selected_expert_plan[name],
                    dtype=torch.long,
                )
                for tensor_name in ("w1", "w2", "w3"):
                    weight = getattr(module, tensor_name)
                    state[f"selected_expert.{name}.{tensor_name}"] = (
                        weight.detach().index_select(0, ids.to(weight.device)).cpu().clone()
                    )
            state.update(export_adjugate_expert_state(self.transformer))
            state.update(export_prototypical_routing_state(self.transformer))
            state.update(self._export_cache_aware_state())
            state.update(export_sharp_moe_state(self.transformer))
            state.update(
                self._mutable_routing_state_dict(
                    include_router_bias=self._moe_bias_update_rate > 0.0
                )
            )
            return state
        if self._sparse_delta_tuning:
            state: dict[str, Any] = {
                "model_type": "lingbot-video",
                "adapter_type": "sparse_delta",
            }
            for name, module in self.transformer.named_modules():
                if isinstance(module, SparseDeltaLinear):
                    state[f"sparse_delta.{name}.values"] = (
                        module.values.detach().cpu().clone()
                    )
                    state[f"sparse_delta.{name}.indices"] = (
                        module.indices.detach().cpu().clone()
                    )
            state.update(export_adjugate_expert_state(self.transformer))
            state.update(export_prototypical_routing_state(self.transformer))
            state.update(self._export_cache_aware_state())
            state.update(export_sharp_moe_state(self.transformer))
            state.update(
                self._mutable_routing_state_dict(
                    include_router_bias=self._moe_bias_update_rate > 0.0
                )
            )
            return state
        if self._lora_report is not None:
            state = lora_state_dict(
                self.transformer,
                sparse_expert_export=self._sparse_expert_export,
            )
            state.update(export_lightweight_expert_state(self.transformer))
            state.update(export_adjugate_expert_state(self.transformer))
            state.update(export_decoupled_routing_state(self.transformer))
            state.update(export_chain_of_experts_state(self.transformer))
            state.update(export_prototypical_routing_state(self.transformer))
            state.update(self._export_cache_aware_state())
            state.update(export_sharp_moe_state(self.transformer))
            if self._tc_gate is not None:
                # TC-LoRA gate hypernetwork params (namespaced; not a LoRA
                # module, so lora_state_dict skips them). Round-trips on resume.
                for gate_key, gate_value in self._tc_gate.state_dict().items():
                    state[f"tc_gate.{gate_key}"] = gate_value.detach().cpu().clone()
            state.update(self._mutable_routing_state_dict())
            state["model_type"] = "lingbot-video"
            state["adapter_type"] = self._adapter_type
            state["target_preset"] = self._lora_report.target_preset
            state["rank"] = self._lora_report.rank
            state["alpha"] = self._lora_report.alpha
            if self._vsqa_policy is not None:
                state["vsqa_training"] = self._export_vsqa_training_state()
            return state
        return {
            "transformer": self.transformer.state_dict(),
            "model_type": "lingbot-video",
        }

    def load_state_dict(self, state: dict[str, Any], strict: bool = True):
        if self._vsqa_inference:
            self.transformer._mirai_vsqa_loaded_lineage = None
        if self._vsqa_policy is not None and isinstance(state, dict) and (
            state.get("adapter_type") in {"selected_expert", "sparse_delta"}
            or isinstance(state.get("transformer"), dict)
        ):
            raise ValueError("VSQA base lineage does not permit replacing base weights from a checkpoint.")
        if isinstance(state, dict) and state.get("adapter_type") == "selected_expert":
            raw_plan = state.get("selected_expert_plan")
            if not isinstance(raw_plan, dict) or not raw_plan:
                raise ValueError("Selected-expert checkpoint has no per-layer plan.")
            checkpoint_plan: dict[str, tuple[int, ...]] = {}
            for name, ids_value in raw_plan.items():
                if not isinstance(ids_value, torch.Tensor):
                    raise ValueError(
                        "Selected-expert checkpoint plan values must be tensors."
                    )
                checkpoint_plan[str(name)] = tuple(
                    int(value) for value in ids_value.tolist()
                )
            if checkpoint_plan != self._selected_expert_plan:
                raise ValueError("Selected-expert checkpoint selection mismatch.")
            mixed_values = {}
            mixed_prefix = "selected_expert_mixed."
            mixed_keys = {str(key) for key in state if str(key).startswith(mixed_prefix)}
            mixed_metadata = state.get("selected_expert_mixed_roles")
            if self._selected_expert_mixed_parameters:
                from mirai.core.training.optim.selected_expert_skew_mesh import OptimizerParameterRole

                roles = self.get_selected_expert_parameter_roles()
                expected_metadata = {"version": 1, "roles": {name: role.value for name, role in roles.items()}}
                if mixed_metadata != expected_metadata:
                    raise ValueError("Mixed selected-expert checkpoint roles or topology mismatch.")
                expected_mixed = {mixed_prefix + name for name, role in roles.items()
                                  if role != OptimizerParameterRole.EXPERT}
                if mixed_keys != expected_mixed:
                    raise ValueError("Mixed selected-expert checkpoint must contain every backbone and router parameter exactly.")
                for key in expected_mixed:
                    name = key[len(mixed_prefix):]
                    parameter = self._selected_expert_mixed_parameters[name][0]
                    value = state[key]
                    if (not isinstance(value, torch.Tensor) or value.dtype != parameter.dtype
                            or value.layout != torch.strided or tuple(value.shape) != tuple(parameter.shape)):
                        raise ValueError(f"Mixed selected-expert checkpoint parameter {name!r} has incompatible dtype or shape.")
                    mixed_values[name] = value
            elif mixed_metadata is not None or mixed_keys:
                raise ValueError("Mixed selected-expert checkpoint requires mixed-role training.")
            modules = dict(self.transformer.named_modules())
            expected_keys = {
                f"selected_expert.{module_name}.{tensor_name}"
                for module_name in checkpoint_plan
                for tensor_name in ("w1", "w2", "w3")
            }
            provided_keys = {
                str(key)
                for key in state
                if str(key).startswith("selected_expert.")
            }
            if provided_keys != expected_keys:
                missing = sorted(expected_keys - provided_keys)
                extra = sorted(provided_keys - expected_keys)
                raise ValueError(
                    "Selected-expert checkpoint must contain every selected "
                    f"expert tensor exactly (missing={missing[:4]}, extra={extra[:4]})."
                )
            expert_values = []
            for key in sorted(expected_keys):
                value = state[key]
                qualified = key[len("selected_expert.") :]
                module_name, tensor_name = qualified.rsplit(".", 1)
                module = modules.get(module_name)
                if module is None or tensor_name not in {"w1", "w2", "w3"}:
                    raise ValueError(f"Unknown selected-expert checkpoint target '{qualified}'.")
                weight = getattr(module, tensor_name)
                expected_shape = (
                    len(checkpoint_plan[module_name]),
                    *tuple(int(dim) for dim in weight.shape[1:]),
                )
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected_shape:
                    raise ValueError(
                        f"Selected-expert checkpoint tensor '{qualified}' has "
                        f"shape {getattr(value, 'shape', None)}; expected {expected_shape}."
                    )
                if self._selected_expert_mixed_parameters and (value.dtype != weight.dtype or value.layout != torch.strided):
                    raise ValueError(f"Mixed selected-expert checkpoint tensor '{qualified}' has incompatible dtype or layout.")
                expert_values.append((weight, checkpoint_plan[module_name], value))
            with torch.no_grad():
                for weight, ids, value in expert_values:
                    index = torch.tensor(ids, dtype=torch.long, device=weight.device)
                    weight.index_copy_(0, index, value.to(device=weight.device, dtype=weight.dtype))
                for name, value in mixed_values.items():
                    parameter = self._selected_expert_mixed_parameters[name][0]
                    parameter.copy_(value.to(device=parameter.device))
            load_adjugate_expert_state(self.transformer, state)
            load_prototypical_routing_state(self.transformer, state)
            self._load_cache_aware_state(state)
            load_sharp_moe_state(self.transformer, state)
            self._load_mutable_routing_state(state)
            return None
        if isinstance(state, dict) and state.get("adapter_type") == "sparse_delta":
            modules = dict(self.transformer.named_modules())
            sparse_modules = {
                name: module
                for name, module in modules.items()
                if isinstance(module, SparseDeltaLinear)
            }
            expected_keys = {
                f"sparse_delta.{name}.{field}"
                for name in sparse_modules
                for field in ("values", "indices")
            }
            provided_keys = {
                str(key) for key in state if str(key).startswith("sparse_delta.")
            }
            if provided_keys != expected_keys:
                missing = sorted(expected_keys - provided_keys)
                extra = sorted(provided_keys - expected_keys)
                raise ValueError(
                    "Sparse-delta checkpoint must contain every configured target "
                    f"exactly (missing={missing[:4]}, extra={extra[:4]})."
                )
            for name, module in sorted(sparse_modules.items()):
                key = f"sparse_delta.{name}.values"
                value = state[key]
                indices_key = f"sparse_delta.{name}.indices"
                indices = state[indices_key]
                if not isinstance(indices, torch.Tensor) or not torch.equal(
                    module.indices.cpu(), indices.cpu()
                ):
                    raise ValueError(
                        f"Sparse-delta support mismatch for target '{name}'."
                    )
                if not isinstance(value, torch.Tensor) or value.shape != module.values.shape:
                    raise ValueError(
                        f"Sparse-delta values shape mismatch for target '{name}'."
                    )
                module.values.data.copy_(
                    value.to(device=module.values.device, dtype=module.values.dtype)
                )
            load_adjugate_expert_state(self.transformer, state)
            load_prototypical_routing_state(self.transformer, state)
            self._load_cache_aware_state(state)
            load_sharp_moe_state(self.transformer, state)
            self._load_mutable_routing_state(state)
            return None
        adapter_payload = state.get("adapter_state") if isinstance(state, dict) else None
        if isinstance(adapter_payload, dict):
            self.load_adapter_state(adapter_payload)
            return None
        if isinstance(state, dict) and any(
            key.endswith(".lora_a") or key.endswith(".lora_b")
            for key in state
        ):
            self.load_adapter_state(state)
            return None
        if self._vsqa_policy is not None:
            raise ValueError("VSQA base lineage requires an adapter checkpoint.")
        payload = state.get("transformer") if isinstance(state, dict) else None
        if isinstance(payload, dict):
            return self.transformer.load_state_dict(payload, strict=bool(strict))
        return super().load_state_dict(state, strict=bool(strict))


_lingbot_provider = LingBotVideoModelFamilyProvider("lingbot-video")
_lingbot_provider.pipeline_type = LingBotVideoPipeline
register_model_family_provider("lingbot-video", _lingbot_provider)
