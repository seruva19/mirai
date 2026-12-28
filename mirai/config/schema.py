"""Strict config schema with unknown-key rejection."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from difflib import get_close_matches
import math
from typing import Any

from mirai.core.models.bsa_selector_names import SELECTORS


class ConfigError(ValueError):
    """Raised for invalid config payloads."""


def _require_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"Expected integer for '{field_name}', got {type(value).__name__} ({value!r})."
        )
    return int(value)


def validate_lrmoe_settings(*, model, memory, training, adapter, optimizer) -> None:
    """Validate the common and selected-expert LRMoE execution contracts."""
    if str(training.backward_compaction_mode).strip().lower() != "lrmoe":
        return
    kind = str(adapter.type).strip().lower()
    if (kind not in {"lora", "selected_expert"}
            or str(model.params.moe_expert_backend).strip().lower() != "loop"
            or str(memory.moe_expert_autograd).strip().lower() != "standard"
            or str(memory.moe_routed_gemm).strip().lower() != "disabled"
            or optimizer.in_backward_expert_step or training.compile
            or str(training.gradient_checkpointing).strip().lower() != "off"
            or training.moe_token_chunk_size != 0
            or (kind == "lora" and str(adapter.expert_tensor_lora_backend).strip().lower() != "activation")):
        raise ConfigError("lrmoe requires loop experts, activation-space LoRA or selected experts, standard autograd, no checkpointing or token chunking, disabled routed GEMM and compile, and deferred optimizer steps.")
    if kind != "selected_expert":
        return
    params = model.params
    if (str(optimizer.type).strip().lower() == "selected_expert_mesh"
            or str(params.moe_routing_mode).strip().lower() != "token_choice"
            or str(params.moe_reorder_backend).strip().lower() not in {"sort", "argsort", "default"}
            or str(memory.moe_kernel_backend).strip().lower() not in {"auto", "torch"}
            or str(memory.frozen_weight_quantization).strip().lower() != "none"
            or bool(memory.quantize_experts_on_load)
            or str(memory.expert_structured_sparsity).strip().lower() not in {"", "disabled", "none", "off"}
            or str(params.expert_weight_compression).strip().lower() != "off"
            or str(memory.weight_residency_strategy).strip().lower() != "disabled"
            or bool(memory.trainable_parameter_offload) or bool(memory.microbatch_weight_cache)
            or bool(memory.moe_dispatch_counting_sort) or bool(memory.moe_fused_gated_mlp)
            or training.blocks_to_swap != 0 or training.optimizer_cpu_offload
            or training.gradient_cpu_offload or training.activation_cpu_offload
            or training.activation_compression
            or str(training.fp4_training_recipe).strip().lower() not in {"off", "mxfp4_grad", "nvfp4_grad"}):
        raise ConfigError("lrmoe selected experts require resident dense token-choice loop execution with stable sort, no offload, fused execution, or hidden MESH gradient buffer; FP4 is limited to the mxfp4_grad and nvfp4_grad accumulator modes.")


def _unknown_key_error(path: str, key: str, allowed: set[str]) -> ConfigError:
    suggestion = get_close_matches(key, sorted(allowed), n=1)
    hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
    return ConfigError(f"Unknown config key '{path}.{key}'.{hint}")


def _forbid_unknown(path: str, payload: dict[str, Any], allowed: set[str]) -> None:
    for key in payload:
        if key not in allowed:
            raise _unknown_key_error(path, key, allowed)


def _expect_table(path: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Expected table at '{path}', got {type(value).__name__}.")
    return value


def _validate_no_control_path(path_key: str, value: str) -> str:
    text = str(value)
    if any(ch in text for ch in ("\n", "\r", "\t")):
        raise ConfigError(
            f"{path_key} contains control characters. On Windows, use forward slashes "
            "(e.g. `/path/to/moe_dataset`) or escape backslashes (`\\\\`)."
        )
    return text


_MODEL_DTYPE_NAMES = frozenset(
    {
        "fp32",
        "float32",
        "f32",
        "fp16",
        "float16",
        "f16",
        "half",
        "bf16",
        "bfloat16",
    }
)


def _validate_model_dtype(value: Any) -> str:
    dtype = str(value).strip().lower()
    if dtype not in _MODEL_DTYPE_NAMES:
        allowed = ", ".join(sorted(_MODEL_DTYPE_NAMES))
        raise ConfigError(f"model.dtype must be one of: {allowed}; got '{value}'.")
    return dtype


def _parse_expert_choice_capacity_schedule(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ConfigError(
            "model.params.moe_expert_choice_capacity_schedule must be an array of tables."
        )
    allowed = {"start_step", "end_step", "first_layer", "end_layer", "capacity_factor"}
    schedule: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ConfigError(
                "model.params.moe_expert_choice_capacity_schedule"
                f"[{index}] must be a table."
            )
        _forbid_unknown(
            f"model.params.moe_expert_choice_capacity_schedule[{index}]",
            item,
            allowed,
        )
        schedule.append(dict(item))
    return schedule


def _parse_layer_router_policy(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ConfigError(
            "model.params.moe_layer_router_policy must be an array of tables."
        )
    allowed = {
        "first_layer",
        "end_layer",
        "top_k",
        "subset_fraction",
        "z_loss_weight",
    }
    policy: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ConfigError(
                f"model.params.moe_layer_router_policy[{index}] must be a table."
            )
        _forbid_unknown(
            f"model.params.moe_layer_router_policy[{index}]",
            item,
            allowed,
        )
        policy.append(dict(item))
    return policy


def _parse_progressive_sparsification_policy(
    value: Any,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ConfigError(
            "model.params.moe_progressive_sparsification_policy must be an "
            "array of tables."
        )
    allowed = {"first_layer", "end_layer", "top_k"}
    policy: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ConfigError(
                "model.params.moe_progressive_sparsification_policy"
                f"[{index}] must be a table."
            )
        _forbid_unknown(
            f"model.params.moe_progressive_sparsification_policy[{index}]",
            item,
            allowed,
        )
        policy.append(dict(item))
    return policy


@dataclass
class ModelParams:
    variant: str = "lingbot-video-moe-30b-a3b"
    allow_distilled_training: bool = False
    vidu_s3_training_objective: str = "euler_2step"
    vsqa_training: bool = False
    vsqa_cube: list[int] = field(default_factory=lambda: [1, 4, 4])
    vsqa_sparsity: float = 0.9
    vsqa_quant_start_step: int = 0
    vsqa_sparse_start_step: int = 100
    vsqa_max_score_elements: int = 1048576
    flow_shift: float = 3.0
    flow_shift_mode: str = "constant"
    flow_shift_base_seq_len: int = 256
    flow_shift_max_seq_len: int = 4096
    flow_shift_max: float = 12.0
    vae_chunk_size: int = 16
    lora_dropout: float = 0.0
    strict_native_assets: bool = True
    moe_expert_backend: str = "grouped_mm"
    moe_pad_backend: str = "auto"
    moe_reorder_backend: str = "sort"
    moe_restore_backend: str = "chunked_scatter"
    moe_restore_chunk_size: int = 128
    moe_fused_qkv_linear: bool = False
    inference_bf16_fastmath: bool = False
    inference_routing_telemetry: bool = False
    inference_routing_telemetry_layer_stride: int = 1
    num_experts: int = 4
    experts_per_token: int = 2
    shared_experts: int = 1
    hidden_size: int = 32
    num_layers: int = 2
    attention_heads: int = 4
    latent_channels: int = 1
    patch_size: int = 1
    moe_routing_mode: str = "token_choice"
    cache_aware_routing_mode: str = "off"
    cache_aware_working_set: int = 0
    cache_aware_aux_weight: float = 0.0
    cache_aware_aux_temperature: float = 0.1
    moe_chain_of_experts: bool = False
    moe_chain_router_rank: int = 0
    moe_layer_router_policy: list[dict[str, Any]] = field(default_factory=list)
    moe_progressive_sparsification_transition_step: int = 0
    moe_progressive_sparsification_policy: list[dict[str, Any]] = field(
        default_factory=list
    )
    moe_expert_choice_capacity_factor: float = 1.0
    moe_expert_choice_capacity_schedule: list[dict[str, Any]] = field(
        default_factory=list
    )
    moe_expert_choice_timestep_capacity_schedule: str = "disabled"
    moe_expert_choice_timestep_capacity_span: float = 0.0
    moe_expert_choice_coverage_alarm_threshold: float = 0.0
    moe_zero_experts: int = 0
    moe_copy_experts: int = 0
    moe_constant_experts: int = 0
    moe_lightweight_top_k: int = 0
    moe_adjugate_experts: bool = False
    moe_adjugate_expert_groups: int = 0
    moe_adjugate_expert_intermediate_size: int = 128
    moe_adjugate_expert_scale: float = 0.05
    moe_router_timestep_weight: float = 0.0
    moe_aux_loss_type: str = "model_native"
    moe_aux_loss_weight: float = 0.01
    moe_router_z_loss_weight: float = 0.0
    moe_router_similarity_loss_weight: float = 0.0
    moe_dynamic_topk_min: int = 0
    moe_dynamic_topk_average: float = 0.0
    moe_spatiotemporal_routing_weight: float = 0.0
    moe_spatiotemporal_routing_max_edges: int = 4096
    moe_bias_update_rate: float = 0.0
    moe_bias_centering: bool = True
    # Load-balance mode: "aux_loss" (default, aux term in the loss graph +
    # optional online bias), "bias_only" (online bias only, aux term dropped
    # from backward), "off" (no balance pressure -- frozen-router LoRA).
    moe_balance_mode: str = "aux_loss"
    # Optional DMEP-style phase boundary: retain auxiliary balance pressure
    # before this global step, then disable only that loss term.
    moe_balance_loss_disable_step: int = 0
    # Load-balance scope: "microbatch" uses a per-micro-batch load estimate;
    # "global_batch" accumulates the
    # token-fraction load is accumulated across the gradient-accumulation window,
    # matching what one large global batch would see). At accumulation == 1 the
    # two are exactly equivalent. See mirai/core/moe/adaptation/global_balance.py.
    moe_balance_scope: str = "microbatch"
    moe_balance_grad_ratio_telemetry: bool = False
    moe_balance_grad_ratio_threshold: float = 0.1
    # Population-level phi-balancing (arXiv:2605.15403). A zero weight is fully
    # disabled. The EMA tracks pre-top-k soft routing probabilities per layer.
    moe_phi_balance_weight: float = 0.0
    moe_phi_balance_ema_rate: float = 0.01
    moe_phi_balance_potential: str = "negative_entropy"
    moe_router_variance_loss_weight: float = 0.0
    moe_expert_orthogonality_loss_weight: float = 0.0
    moe_swiglu_specialization_loss_weight: float = 0.0
    moe_cross_layer_coupling_loss_weight: float = 0.0
    moe_specialization_max_tokens: int = 256
    # Opt-in fp32 master copy of trainable router parameters (default off). When
    # the router is trainable, sub-ULP bf16 router updates truncate to zero; the
    # fp32 master accumulates them losslessly and re-materializes the bf16 working
    # copy each step. Inert (zero cost) when train_router is off/absent. See
    # mirai/core/training/router_fp32_master.py.
    router_fp32_master: bool = False
    # Stochastic per-step expert-subset routing (Mirai variant of EMoE,
    # arXiv 2509.21892). Disabled settings leave routing unchanged. Per step per MoE
    # layer, restrict routing to a hot-biased sampled subset of size
    # ceil(fraction*num_experts) so the PCIe working set shrinks by `fraction`.
    # fraction == 1.0 (default) disables it. See mirai/core/moe/routing/subset.py.
    expert_subset_fraction: float = 1.0
    # Candidate pool = top ceil(pool_factor*size) hottest experts by routing mass
    # (>= 1; 1.0 = deterministic hottest-size, larger = more warm-tail exploration).
    expert_subset_pool_factor: float = 2.0
    # Anneal fraction -> 1.0 over this many steps (0 = constant fraction).
    expert_subset_anneal_steps: int = 0
    # Optional reverse-KL router-consistency loss weight (only applied when the
    # router is trainable; default 0 = off).
    expert_subset_router_kl_weight: float = 0.0
    # Routing-health diagnostics pack (opt-in, default off). When True the active
    # model provider emits three extra detached per-step alarms alongside the
    # routing-stability metrics: expert-output homogenization cosine proxy,
    # per-depth single-expert deadlock duration, and a bf16 router-update
    # underflow fraction. Telemetry only -- never touches the loss/gradient path.
    # See mirai/core/moe/routing_health.py.
    moe_routing_health: bool = False
    # Additional silent-failure routing/expert-health canaries. Telemetry only,
    # strictly opt-in, and never part of routing or gradient computation.
    moe_routing_canaries: bool = False
    moe_selection_margin: bool = False
    # Offline paired evidence: identical batch/noise/timestep, first with
    # training-time routing behavior and then with inference-time behavior.
    # "off" is inert; "report" arms only the calibration CLI/provider seam.
    moe_routing_agreement_evidence: str = "off"
    # Dataset-conditioned structured expert pruning gate (offline, default off).
    # "off" (default) = no pruning; the trainer/model do not branch
    # on this key; it is a marker consumed only by scripts/tools/prune_experts.py, which
    # removes cold experts from the frozen base and re-emits a smaller packed-state
    # + reduced num_experts). "prune" arms that offline script. Numeric knobs
    # (keep-fraction / score-threshold / min-keep / calibration-steps) are CLI args
    # on the script, keeping the hot-path schema surface to one gate. See
    # Consumed by the offline structured-pruning workflow.
    expert_pruning: str = "off"
    # Exact offline ranking criterion: route frequency, REAP, MAN, or MSAN.
    # Inert while expert_pruning="off".
    expert_pruning_criterion: str = "frequency"
    # Offline packed-expert consolidation: retained prototypes or HC-SMoE-style
    # output clustering with frequency-weighted physical weight merging.
    expert_consolidation: str = "off"
    # Data-free physical expert expansion. The dedicated offline transform
    # interleaves uniform copies, diversifies shared SwiGLU channels, and
    # expands sibling router rows in one lineage-bound packed artifact.
    expert_upcycling: str = "off"
    expert_upcycling_copies: int = 0
    expert_upcycling_reinit_ratio: float = 0.5
    expert_upcycling_seed: int = 42
    # Offline physical expert-weight compression. "off" is inert;
    # Provider-backed schema-v4 packed artifacts require an exact explicit
    # selection. Selecting such an artifact without its gate fails before load.
    expert_weight_compression: str = "off"
    # Offline FlexMoE ranking/action calibration runs against the complete
    # schema-v1/v2/v3 expert source before a ragged provider is exported.
    flexmoe_calibration: str = "off"
    # Offline Router-KD repair is armed separately from runtime patch loading.
    # The artifact path remains empty by default, preserving the packed base.
    post_compression_router_repair: str = "off"
    router_repair_artifact_path: str = ""
    # Offline MoEQuant-style route-affinity evidence collection. "off" is
    # inert; "affinity" arms only the calibration CLI/provider hook.
    expert_quantization_calibration: str = "off"
    # Offline learned orthogonal rotation of grouped expert weights. "learned"
    # is consumed while exporting a new packed artifact; "hadamard" selects the
    # fixed groupwise transform for families that implement one.
    expert_quantization_rotation: str = "off"
    # Offline EAQuant router-scale calibration. Runtime consumption is armed
    # separately by memory.router_quantization_calibration_path.
    router_quantization_calibration: str = "off"
    # Offline projection-input covariance collection for shared-basis SVD.
    expert_factorization_calibration: str = "off"
    # Offline routed input-square collection and per-tensor precision planning.
    expert_precision_calibration: str = "off"
    expert_precision_alphaq_gamma: float = 0.0
    expert_precision_router_norm_fraction: float = 0.0
    expert_precision_router_norm_min_format: str = ""
    # Optional path to a separate text-encoder directory for sparse-MoE families
    # that distribute text assets apart from the main checkpoint.
    text_encoder_path: str = ""
    # Component subfolder that owns the trainable denoiser checkpoint when a
    # model root packages multiple DiT components.
    denoiser_subfolder: str = "transformer"
    # Provider-owned extension namespace. Core preserves its typed TOML value
    # tree and delegates semantic validation to the active provider.
    family_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.allow_distilled_training) is not bool:
            raise ConfigError("model.params.allow_distilled_training must be a boolean.")
        if (
            not isinstance(self.vidu_s3_training_objective, str)
            or self.vidu_s3_training_objective not in {"euler_2step", "grid_velocity_1step", "causal_single_chunk"}
        ):
            raise ConfigError(
                "model.params.vidu_s3_training_objective must be 'euler_2step', 'grid_velocity_1step' or 'causal_single_chunk'."
            )
        if type(self.moe_routing_canaries) is not bool:
            raise ConfigError("model.params.moe_routing_canaries must be a boolean.")


@dataclass
class ModelConfig:
    type: str = "lingbot-video"
    path: str = "./models/lingbot_video"
    dtype: str = "bf16"
    attention_backend: str = "auto"
    hash_snapshot_contents: bool = False
    provider_module: str = ""
    params: ModelParams = field(default_factory=ModelParams)


@dataclass
class StrategyConfig:
    type: str = "text_to_video"
    params: dict[str, Any] = field(default_factory=dict)


# Standalone policy inputs remain parseable for explicit policy construction.
STANDALONE_INFERENCE_POLICY_FIELDS = {
    "picard_k2_enabled": ("PicardBatchPolicy", ("picard_k2_tol", "picard_k2_max_iters")),
    "hybrid_relay_enabled": ("HybridRelayPolicy", ("hybrid_relay_sigma_switch", "hybrid_relay_draft_provider")),
    "multi_seed_layer_reuse": ("MultiSeedLayerReusePolicy", ()),
    "resident_first_enabled": (
        "ResidentFirstRouterPolicy", ("resident_first_max_dropped_mass", "resident_first_min_score_ratio"),
    ),
    "lookahead_residual_mlp": (
        "ResidualExpertLookaheadCorrector", ("lookahead_residual_max_active_ratio", "lookahead_residual_refresh_interval"),
    ),
}


@dataclass
class InferenceConfig:
    task: str = "text_to_video"
    flashinfer_dit_ops: bool = False
    cecar_predictor_path: str = ""
    spec_prefetch_artifact_path: str = ""
    learned_expert_prefetch: bool = False
    learned_expert_prefetch_predictor_path: str = ""
    rhymeflow_keyframe_density: float = 1.0
    rhymeflow_similarity_threshold: float | None = None
    rhymeflow_cache_budget_gib: float = 24.0
    esea_schedule_path: str = ""
    allot_plan_path: str = ""
    input_audio: str = ""
    preserve_input_audio: bool = False
    reference_images: list[str] = field(default_factory=list)
    denoising_strength: float = 1.0
    prompt_rewriter: str = "none"
    cfg_mode: str = "sequential"
    cfg_interval: list[float] = field(default_factory=lambda: [0.0, 1.0])
    uncond_reuse_stride: int = 1
    diffusion_cache_threshold: float = 0.0
    diffusion_cache_max_reuse: int = 1
    diffusion_cache_stable_threshold: float = 0.0
    diffusion_cache_stability_delta: float = 0.0
    diffusion_cache_linear_forecast: bool = False
    diffusion_cache_mode: str = "auto"
    diffusion_cache_teacache_coefficients: tuple[float, ...] = (1.0, 0.0)
    diffusion_cache_magcache_ratios: tuple[float, ...] = ()
    diffusion_cache_retention_steps: int = 1
    diffusion_cache_forecast_order: int = 1
    resident_first_enabled: bool = False
    resident_first_max_dropped_mass: float = 0.0
    resident_first_min_score_ratio: float = 0.0
    picard_k2_enabled: bool = False
    picard_k2_tol: float = 1e-3
    picard_k2_max_iters: int = 8
    multi_seed_layer_reuse: bool = False
    hybrid_relay_enabled: bool = False
    hybrid_relay_sigma_switch: float = 0.5
    hybrid_relay_draft_provider: str = ""
    lookahead_residual_mlp: bool = False
    lookahead_residual_max_active_ratio: float = 0.35
    lookahead_residual_refresh_interval: int = 8
    sparse_attention_mode: str = "dense"
    hva_anchor_backend: str = "torch"
    sparse_attention_density: float = 0.5
    spade_mass_target: float = 0.0
    sparse_attention_selector: str = "none"
    sparse_attention_west_prior_path: str = ""
    bsa_execution_planner: str = "off"
    bsa_execution_profile_path: str = ""
    sparse_attention_layout: str = "3d"
    sparse_attention_window: tuple[int, int, int] = (0, 8, 8)
    sparse_attention_window_1d: int = 256
    sparse_cache_coupling: str = "off"
    sparse_cache_mass: float = 0.99
    sparse_cache_block_size: int = 128
    sparse_cache_max_age: int = 2
    sparse_cache_drift_threshold: float = 0.1
    sparse_cache_residual_decay: float = 1.0
    keep_text_encoder_resident: bool = False
    stage_text_encoder_before_denoiser: bool = False
    stage_vae_after_denoiser: bool = False
    text_encoder_weight_quantization: str = "none"
    keep_vae_resident: bool = False
    vae_tiling: bool = False
    vae_tile_size: int = 256
    vae_tile_stride: int = 192
    # Cross-timestep expert-branch feature reuse (default-off, lossy). See
    # mirai/core/moe/runtime/expert_feature_cache.py.
    expert_feature_cache: str = "off"
    expert_feature_cache_drift_threshold: float = 0.05
    expert_feature_cache_max_reuse_span: int = 2
    expert_feature_cache_slots: int = 2
    temporal_expert_feature_cache: bool = False
    temporal_expert_feature_cache_cosine_threshold: float = 0.99
    temporal_expert_feature_cache_max_reuse_span: int = 2
    temporal_expert_feature_cache_capacity_gib: float = 0.0
    temporal_expert_cpu_max_misses: int = 0
    temporal_expert_lookahead_layers: int = field(default=1, kw_only=True)
    expert_miss_surrogate_path: str = ""
    expert_folding_mode: str = "off"
    expert_folding_bundle_path: str = ""
    # Inference-only decoupled routed-expert top-k. 0 keeps the checkpoint's
    # training top-k; when enabled k1 executes and k2 normalizes.
    moe_inference_topk: int = 0
    moe_inference_norm_topk: int = 0
    moe_inference_topk_schedule: str = ""
    # Bound routed-expert activation workspace without changing routing.
    moe_token_chunk_size: int = 0
    # Inference-entrypoint frozen-weight block residency. 0 keeps the denoiser
    # fully resident; above 0 it requires memory.weight_residency_strategy.
    blocks_to_swap: int = 0
    block_swap_mode: str = "sync"
    # Optional refiner-only override. 0 inherits the denoiser residency request.
    refiner_blocks_to_swap: int = 0
    refiner_block_swap_mode: str = "sync"

    def __post_init__(self) -> None:
        high = self.diffusion_cache_stable_threshold
        delta = self.diffusion_cache_stability_delta
        for key, value in (("stable_threshold", high), ("stability_delta", delta)):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ConfigError(f"inference.diffusion_cache_{key} must be finite and nonnegative.")
        if type(self.diffusion_cache_linear_forecast) is not bool:
            raise ConfigError("inference.diffusion_cache_linear_forecast must be a boolean.")
        mode = self.diffusion_cache_mode
        if mode not in ("auto", "drift", "taylorseer", "teacache", "magcache"):
            raise ConfigError("Invalid inference.diffusion_cache_mode.")
        if mode != "auto" and not self.diffusion_cache_threshold > 0:
            raise ConfigError("Explicit diffusion cache modes require a positive diffusion_cache_threshold.")
        if mode in ("teacache", "magcache", "drift") and (high or self.diffusion_cache_linear_forecast):
            raise ConfigError("Adaptive thresholds and forecasts require auto or taylorseer mode.")
        if mode in ("teacache", "magcache") and self.sparse_cache_coupling != "off":
            raise ConfigError("Accumulated caching requires sparse_cache_coupling='off'.")
        if type(self.diffusion_cache_retention_steps) is not int or self.diffusion_cache_retention_steps < 1:
            raise ConfigError("diffusion_cache_retention_steps must be a positive integer.")
        if self.diffusion_cache_retention_steps != 1 and mode not in ("teacache", "magcache"):
            raise ConfigError("Retention requires teacache or magcache mode.")
        for name, required, default in (
            ("diffusion_cache_teacache_coefficients", "teacache", (1., 0.)),
            ("diffusion_cache_magcache_ratios", "magcache", ()),
        ):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or (required == "teacache" and not values)
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           or (required == "magcache" and v < 0) for v in values)
                    or (mode != required and tuple(values) != default)):
                raise ConfigError(f"Invalid inference.{name} for {mode} mode.")
            setattr(self, name, tuple(map(float, values)))
        if mode == "taylorseer":
            self.diffusion_cache_linear_forecast = True
        if delta and not high:
            raise ConfigError("diffusion_cache_stability_delta requires diffusion_cache_stable_threshold.")
        if high and high <= self.diffusion_cache_threshold:
            raise ConfigError("diffusion_cache_stable_threshold must exceed diffusion_cache_threshold.")
        if high or self.diffusion_cache_linear_forecast:
            if not self.diffusion_cache_threshold:
                raise ConfigError("Adaptive caching and forecasting require positive diffusion_cache_threshold.")
            if self.sparse_cache_coupling != "off":
                raise ConfigError("Adaptive caching and forecasting require sparse_cache_coupling='off'.")
        if type(self.diffusion_cache_forecast_order) is not int or self.diffusion_cache_forecast_order not in (1, 2, 3):
            raise ConfigError("inference.diffusion_cache_forecast_order must be 1, 2, or 3.")
        if self.diffusion_cache_forecast_order > 1 and (
            not self.diffusion_cache_linear_forecast or not self.diffusion_cache_threshold
        ):
            raise ConfigError(
                "Higher-order diffusion forecasting requires diffusion_cache_linear_forecast=true "
                "and positive diffusion_cache_threshold."
            )
        if type(self.resident_first_enabled) is not bool:
            raise ConfigError("inference.resident_first_enabled must be a boolean.")
        for rf_key, rf_val in (
            ("resident_first_max_dropped_mass", self.resident_first_max_dropped_mass),
            ("resident_first_min_score_ratio", self.resident_first_min_score_ratio),
        ):
            if type(rf_val) not in (int, float) or not math.isfinite(float(rf_val)) or not 0.0 <= float(rf_val) <= 1.0:
                raise ConfigError(f"inference.{rf_key} must be finite and in [0, 1].")
        if type(self.picard_k2_enabled) is not bool:
            raise ConfigError("inference.picard_k2_enabled must be a boolean.")
        if (
            type(self.picard_k2_tol) not in (int, float)
            or not math.isfinite(float(self.picard_k2_tol))
            or float(self.picard_k2_tol) <= 0.0
        ):
            raise ConfigError("inference.picard_k2_tol must be finite and positive.")
        if type(self.picard_k2_max_iters) is not int or self.picard_k2_max_iters < 1:
            raise ConfigError("inference.picard_k2_max_iters must be a positive integer.")
        if type(self.multi_seed_layer_reuse) is not bool:
            raise ConfigError("inference.multi_seed_layer_reuse must be a boolean.")
        if type(self.hybrid_relay_enabled) is not bool:
            raise ConfigError("inference.hybrid_relay_enabled must be a boolean.")
        if (
            type(self.hybrid_relay_sigma_switch) not in (int, float)
            or not math.isfinite(float(self.hybrid_relay_sigma_switch))
            or not 0.0 < float(self.hybrid_relay_sigma_switch) < 1.0
        ):
            raise ConfigError("inference.hybrid_relay_sigma_switch must be finite and strictly in (0, 1).")
        if not isinstance(self.hybrid_relay_draft_provider, str):
            raise ConfigError("inference.hybrid_relay_draft_provider must be a string.")
        if self.hybrid_relay_enabled and not self.hybrid_relay_draft_provider.strip():
            raise ConfigError("inference.hybrid_relay_enabled requires a non-empty hybrid_relay_draft_provider.")
        competing_policies = [
            name
            for name, active in (
                ("diffusion_cache", self.diffusion_cache_threshold > 0.0),
                ("picard_k2", self.picard_k2_enabled),
                ("multi_seed_layer_reuse", self.multi_seed_layer_reuse),
                ("hybrid_relay", self.hybrid_relay_enabled),
            )
            if active
        ]
        if len(competing_policies) > 1:
            raise ConfigError(
                f"Inference policies are mutually exclusive; cannot enable {competing_policies} together."
            )
        if type(self.lookahead_residual_mlp) is not bool:
            raise ConfigError("inference.lookahead_residual_mlp must be a boolean.")
        if (
            type(self.lookahead_residual_max_active_ratio) not in (int, float)
            or not math.isfinite(float(self.lookahead_residual_max_active_ratio))
            or not 0.0 < float(self.lookahead_residual_max_active_ratio) <= 1.0
        ):
            raise ConfigError("inference.lookahead_residual_max_active_ratio must be finite and in (0, 1].")
        if type(self.lookahead_residual_refresh_interval) is not int or self.lookahead_residual_refresh_interval < 1:
            raise ConfigError("inference.lookahead_residual_refresh_interval must be a positive integer.")
        if type(self.preserve_input_audio) is not bool:
            raise ConfigError("inference.preserve_input_audio must be a boolean.")
        reference_images = self.reference_images
        if isinstance(reference_images, tuple):
            reference_images = list(reference_images)
        if not isinstance(reference_images, list):
            raise ConfigError("inference.reference_images must be a list of path strings.")
        normalized_reference_images: list[str] = []
        for item in reference_images:
            if not isinstance(item, str) or not item.strip():
                raise ConfigError(
                    "inference.reference_images entries must be non-empty path strings."
                )
            normalized_reference_images.append(item.strip())
        object.__setattr__(self, "reference_images", normalized_reference_images)
        for name in ("moe_inference_topk", "moe_inference_norm_topk"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ConfigError(f"inference.{name} must be a non-negative integer.")
        if not isinstance(self.moe_inference_topk_schedule, str):
            raise ConfigError("inference.moe_inference_topk_schedule must be a string.")
        if (
            self.moe_inference_norm_topk
            and self.moe_inference_topk
            and self.moe_inference_norm_topk < self.moe_inference_topk
        ):
            raise ConfigError("inference.moe_inference_norm_topk must be >= inference.moe_inference_topk.")
        if (
            self.moe_inference_norm_topk
            and not self.moe_inference_topk
            and not self.moe_inference_topk_schedule.strip()
        ):
            raise ConfigError(
                "inference.moe_inference_norm_topk requires inference.moe_inference_topk "
                "or inference.moe_inference_topk_schedule."
            )


@dataclass
class TrainingSection:
    seed: int = 42
    batch_size: int = 2
    gradient_accumulation: int = 1
    grad_accum_schedule: str = "sequential"
    layerwise_microbatch_window: int = 0
    layerwise_boundary_codec: str = "bf16"
    layerwise_boundary_budget_gib: float = 0.0
    layerwise_spill_dir: str = ""
    layerwise_spill_layers: int = 0
    layerwise_spill_window_mib: int = 0
    layerwise_spill_run_mib: int = 0
    layerwise_joint_host_budget_gib: float = 0.0
    layerwise_boundary_prefetch: bool = False
    layerwise_boundary_async_compress: bool = False
    layerwise_traffic_aware_checkpointing: bool = False
    layerwise_route_local_replay: bool = False
    layerwise_auto_window: bool = False
    layerwise_checkpoint_interval: int = 1
    layerwise_replay_costs_ms: list[float] = field(default_factory=list)
    layerwise_checkpoint_transfer_ms: list[float] = field(default_factory=list)
    layerwise_replay_read_ms_per_mib: float = 0.0
    layerwise_replay_read_basis: str = "logical"
    layerwise_moe_reconstruction_mib: int = 0
    layerwise_pinned_boundary_layers: int = -1
    layerwise_skip_frozen_prefix: bool = False
    layerwise_packed_reuse_mib: int = 0
    layerwise_prefer_device_rows: bool = False
    layerwise_device_return_costs: list[float] = field(default_factory=list)
    layerwise_device_reuse_calibrate: bool = False
    layerwise_chunked_layer_union_experts: int = 0
    layerwise_window_prefetch_mib: int = 0
    layerwise_window_prefetch_policy: str = "first_use"
    layerwise_window_page_costs: list[float] = field(default_factory=list)
    layerwise_backward_lookahead: int = 1
    layerwise_vram_tail_layers: int = 0
    layerwise_host_head_layers: int = 0
    layerwise_rng_mode: str = "strict_rng_free"
    layerwise_scoped_weight_borrow: bool = False
    fp4_training_recipe: str = "off"
    fp4_lrmoe_triton_epilogue: bool = False
    backward_compaction_mode: str = "off"
    backward_compaction_fraction: float = 1.0
    backward_compaction_warmup_steps: int = 0
    max_steps: int = 100
    loss_function: str = "mse"
    objective: str = "flow_matching"
    offline_lineage_path: str = ""
    offline_cache_path: str = ""
    dpo_beta: float = 100.0
    videorepa_weight: float = 0.0
    videorepa_layer_index: int = -1
    videorepa_projector_dim: int = 0
    velocity_diff_manifest: str = ""
    velocity_diff_ref_mode: str = "precompute"
    velocity_diff_ref_cache_path: str = ""
    velocity_diff_alpha: float = 1.0
    velocity_diff_alpha_schedule: str = "constant"
    velocity_diff_delta_clip_norm: float = 0.0
    velocity_diff_modality_mask: str = "all"
    contrastive_flow_weight: float = 0.0
    latent_wavelet_loss_weight: float = 0.0
    loss_weighting: str = "uniform"
    min_snr_gamma: float = 5.0
    timestep_eps: float = 1e-5
    timestep_sampling: str = "uniform"
    timestep_sampling_mean: float = 0.0
    timestep_sampling_std: float = 1.0
    timestep_sampling_mode_scale: float = 1.29
    timestep_stratified: bool = False
    timestep_schedule: str = ""
    maskdit_mask_ratio: float = 0.0
    maskdit_unmasked_tail_fraction: float = 0.15
    warmup_steps: int = 0
    non_finite_grad_policy: str = "abort"
    max_consecutive_skipped_steps: int = 5
    loss_spike_detection: str = "off"
    loss_spike_zscore_threshold: float = 6.0
    loss_spike_grad_norm_multiplier: float = 5.0
    loss_spike_warmup_steps: int = 20
    loss_spike_timestep_buckets: int = 8
    moe_expert_touch_guard: str = "off"
    moe_expert_touch_max_fraction: float = 1.0
    max_grad_norm: float = 1.0
    val_every_n_steps: int = 0
    early_stop_patience: int = 0
    ema_enabled: bool = False
    ema_decay: float = 0.999
    posthoc_ema_enabled: bool = False
    posthoc_ema_profile_stds: list[float] = field(
        default_factory=lambda: [0.05, 0.1]
    )
    posthoc_ema_snapshot_every_n_steps: int = 0
    prior_loss_weight: float = 1.0
    prior_ratio: float = 0.0
    log_grad_breakdown_every_n_steps: int = 0
    gradient_checkpointing: str = "standard"
    expert_major_grad_accum: bool = False
    router_drift_control_weight: float = 0.0
    router_drift_control_ema_decay: float = 0.0
    spatiotemporal_token_merge_mode: str = "off"
    spatiotemporal_token_merge_ratio: float = 0.0
    training_stack_profile: str = "off"
    training_stack_profile_cache: str = ""
    fused_dit_block: bool = False
    sparse_video_attention_train_mode: str = "none"
    sparse_video_attention_density: float = 0.25
    sla_linear_weight: float = 0.05
    lazy_sparse_attention_backward: bool = False
    lazy_sparse_attention_energy_fraction: float = 0.9
    lazy_sparse_attention_tail_probability: float = 0.25
    lazy_sparse_attention_block_size: int = 128
    noise_offset: float = 0.0
    loss_bucket_normalization: str = "none"
    blocks_to_swap: int = 0
    block_swap_mode: str = "sync"
    optimizer_cpu_offload: bool = False
    gradient_cpu_offload: bool = False
    gradient_cpu_offload_bitpack: bool = False
    routing_batch_profile: str = ""
    activation_cpu_offload: bool = False
    activation_cpu_offload_min_mib: int = 8
    activation_cpu_offload_max_gib: float = 0.0
    activation_cpu_offload_pin_memory: bool = False
    activation_cpu_offload_defer_layers: int = 0
    activation_cpu_offload_prefetch_layers: int = 0
    activation_cpu_offload_view_replay: bool = False
    masked_loss: bool = False
    compile: bool = False
    compile_scope: str = "regional"
    compile_mode: str = "default"
    compile_dynamic: bool | None = None
    compile_token_buckets: list[int] = field(default_factory=list)
    moe_token_chunk_size: int = 0
    block_swap_backward: bool = True
    pinned_memory_budget_fraction: float = 0.5
    curriculum: dict[str, Any] = field(default_factory=dict)
    policy_modules: list[str] = field(default_factory=list)
    policy_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    activation_compression: bool = False
    activation_compression_codec: str = "low_rank"
    activation_compression_rank: int = 32
    activation_compression_min_mib: int = 8
    activation_compression_block_size: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.loss_spike_detection, str):
            raise ConfigError("training.loss_spike_detection must be a string.")
        mode = self.loss_spike_detection.strip().lower()
        if mode not in {"off", "warn_snapshot", "rerun_once"}:
            raise ConfigError(
                "training.loss_spike_detection must be one of: off, warn_snapshot, rerun_once."
            )
        object.__setattr__(self, "loss_spike_detection", mode)
        for field_name in ("loss_spike_zscore_threshold", "loss_spike_grad_norm_multiplier"):
            raw_value = getattr(self, field_name)
            if type(raw_value) not in {int, float}:
                raise ConfigError(f"training.{field_name} must be a finite positive float.")
            value = float(raw_value)
            if not math.isfinite(value) or value <= 0.0:
                raise ConfigError(f"training.{field_name} must be a finite positive float.")
            object.__setattr__(self, field_name, value)
        for field_name in ("loss_spike_warmup_steps", "loss_spike_timestep_buckets"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 1:
                raise ConfigError(f"training.{field_name} must be an integer >= 1.")


@dataclass
class OptimizerConfig:
    type: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 0.0
    weight_decay_filter: str = "lora_b_bias"
    loraplus_lr_ratio: float = 1.0
    prodigy_beta3: float = 0.0
    prodigy_decouple: bool = True
    prodigy_use_bias_correction: bool = False
    prodigy_safeguard_warmup: bool = False
    prodigy_d0: float = 1e-6
    prodigy_d_coef: float = 1.0
    prodigy_growth_rate: float = math.inf
    prodigy_slice_p: int = 1
    lora_pro_damping: float = 1e-8
    muon_state_quantization: str = field(default="none", kw_only=True)
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_eps: float = 1e-8
    muon_rms_target: float = 0.2
    lora_muon_gauge_rebalance_interval: int = 0
    lora_muon_gauge_rebalance_alpha: float = 1.0
    router_lr_scale: float = 1.0
    moe_weight_decay: float | None = None
    stochastic_rounding: bool = False
    allow_fallback: bool = True
    scheduler: str = "constant"
    scheduler_num_cycles: float = 1.0
    scheduler_power: float = 1.0
    min_lr_ratio: float = 0.0
    selected_expert_ids: list[int] = field(default_factory=list)
    zenflow_async_offload: bool = False
    zenflow_hot_expert_fraction: float = 0.2
    zenflow_cold_update_interval: int = 2
    in_backward_expert_step: bool = False

    def __post_init__(self) -> None:
        canonical_muon_quantization(self.type, self.muon_state_quantization)


def canonical_muon_quantization(kind: str, value: str) -> str:
    expected = {"muon_8bit": "int8", "muon_q4": "int4"}.get(str(kind).strip().lower(), "none")
    if type(value) is not str or value not in ("none", expected):
        allowed = "none" if expected == "none" else f"none or {expected}"
        raise ConfigError(f"optimizer.muon_state_quantization must be a string ({allowed}) for {kind}.")
    return expected


@dataclass
class AdapterConfig:
    type: str = "lora"
    selected_expert_mixed_roles: bool = False
    target_preset: str = "attn_only"
    rank: int = 16
    alpha: float = 16.0
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)
    rank_budget: int = 0
    adaptive_rank_plan_path: str = ""
    use_rslora: bool = False
    use_lora_fa: bool = False
    use_dora: bool = False
    pact_nvfp4_dataflow: bool = False
    pact_nvfp4_compiled_backward: bool = False
    expert_tensor_lora_backend: str = "weight_space"
    init_from: str = ""
    rank_dropout: float = 0.0
    lora_parameter_dropout: float = 0.0
    # Offline post-optimization adapter transform. "off" is inert; "para"
    # arms the dedicated QR-subspace global rank-pruning CLI.
    posthoc_rank_compression: str = "off"
    rank_schedule_start: int = 0
    rank_schedule_end: int = 0
    rank_schedule_min_scale: float = 1.0
    lr_multipliers: dict[str, float] = field(default_factory=dict)
    expert_selection: str = "all"
    sieve_warmup_steps: int = 8
    expert_topk_fraction: float = 0.25
    expert_calibration_steps: int = 8
    # ESFT (arXiv:2407.01906): select the minimum per-layer expert prefix
    # reaching this normalized task-affinity mass from this many samples.
    esft_selection_mass: float = 0.2
    esft_calibration_samples: int = 32
    perft_e_enabled: bool = False
    perft_e_experts: int = 0
    perft_e_top_k: int = 1
    perft_e_rank: int = 16
    ladder_side_enabled: bool = False
    ladder_side_mode: str = "standalone"
    ladder_side_dim: int = 256
    ladder_side_stride: int = 1
    ladder_side_dropout: float = 0.0
    # Condenser LoRA guardrail (ExpertCondenser, arXiv 2604.23036): a shared
    # always-on low-rank term (rank ~2-4) per routed-expert tensor key, NEVER
    # masked by expert_selection / expert-subset. Default 0 disables the feature.
    condenser_rank: int = 0
    # Condenser alpha; <= 0 means "use condenser_rank" (scale 1.0).
    condenser_alpha: float = 0.0
    # Router policy under PEFT (DenseMixer analysis: freeze the router for the
    # PCIe-bound regime). Default None = keep current preset-driven behavior
    # (router trainable only under a router-inclusive target preset). Set False
    # to force-freeze the router weight; True to force it trainable.
    moe_adapter_basis_mode: str = "per_expert"
    train_router: bool | None = None
    # Timestep-axis adapter behaviors are opt-in.
    # T-LoRA (arXiv 2507.05964): timestep-dependent rank masking — at high noise
    # (post-shift sigma -> 1) only a low-rank prefix of each LoRA is active,
    # growing linearly to the full rank at sigma -> 0. "none" disables.
    timestep_rank_schedule: str = "none"
    # Fraction of the rank active at sigma == 1.0 under the tlora schedule.
    timestep_rank_min_fraction: float = 0.25
    # LoRA A-matrix initialization policy.
    lora_init: str = "kaiming"
    # Fixed-rank EVA (rho=1): maximum downstream-data forwards, per-target
    # activation rows retained per update, and principal-vector convergence.
    eva_calibration_steps: int = 32
    eva_samples_per_target: int = 256
    eva_convergence_threshold: float = 0.99
    lora_ga_calibration_steps: int = 4
    lora_ga_stable_gamma: float = 16.0
    # GoRA (arXiv:2502.12171): pre-optimizer full-weight gradient calibration,
    # sensitivity rank allocation, and pseudo-inverse factor initialization.
    gora_calibration_steps: int = 64
    gora_min_rank: int = 0
    gora_max_rank: int = 0
    gora_stable_gamma: float = 0.05
    # TC-LoRA (arXiv 2510.09561) gate hypernetwork hidden width. Only consulted
    # when timestep_rank_schedule == "tc_gate"; the gate is init-to-identity so
    # disabled schedules do not consult this value.
    tc_gate_hidden_dim: int = 8
    # Per-adapter timestep band [min, max) over the POST-shift sigma: the
    # adapter contributes zero output and zero grads for samples outside the
    # band (frozen-base forward and loss unaffected). Defaults = full range.
    timestep_band_min: float = 0.0
    timestep_band_max: float = 1.0
    # Opt-in compact adapter export for routing_topk selection: store only the
    # selected experts' LoRA slices + the mask instead of full-shape per-expert
    # tensors. False exports full-shape per-expert tensors.
    # NOTE: compact checkpoints are NOT kohya/ComfyUI-portable -- reload them in
    # Mirai (reconstruct-on-load) or expand them via scripts/export_adapter.py.
    sparse_expert_export: bool = False
    sparse_delta_density: float = 0.01
    sparse_delta_selection: str = "magnitude"


@dataclass
class MoEDatasetRoutingConfig:
    specialization_mode: str = "emergent"
    domain_metadata_key: str = ""
    expert_affinity: dict[str, list[int]] = field(default_factory=dict)
    routing_prior_weight: float = 0.0
    router_warmup_steps: int = 0


@dataclass
class DatasetConfig:
    path: str = "./data"
    cache_path: str = "./cache/dataset_cache.pt"
    auto_preprocess_cache: bool = False
    preprocess_raw_media_to_pt: bool = False
    max_cache_skip_ratio: float = 0.2
    split_seed: int = 42
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    usage_mode: str = "internal"
    num_workers: int = 0
    prefetch_factor: int = 2
    persistent_workers: bool = True
    cache_mode: str = "disk"
    cache_compression: str = "none"
    fp8_text_encoder: bool = False
    clips_per_video: int = 1
    tag_shuffle_variants: int = 1
    online_tag_shuffle: bool = False
    online_tag_shuffle_dropout: float = 0.0
    online_tag_shuffle_keep_first_n_tags: int = 1
    online_temporal_resampling: bool = False
    partial_recovery: bool = True
    mask_extension: str = ".mask.pt"
    caption_format: str = "raw"
    enable_bucketing: bool = False
    bucket_resolutions: list[str] = field(default_factory=list)
    bucket_base_resolution: int = 512
    frame_buckets: list[int] = field(default_factory=lambda: [33])
    bucket_resize_mode: str = "resize_crop"
    bucket_round_to: int = 16
    moe_routing: MoEDatasetRoutingConfig = field(
        default_factory=MoEDatasetRoutingConfig
    )


@dataclass
class LoggingConfig:
    output_dir: str = "./outputs"
    save_every_n_steps: int = 50
    async_checkpoint: bool = False
    async_checkpoint_pinned: bool = False
    async_checkpoint_max_gib: float = 0.0
    tensorboard: bool = False
    sample_every_n_steps: int = 0
    sample_prompt: str = "a cat walking"
    sample_seed: int = 42
    sample_prompts: list[str] = field(default_factory=list)
    sample_seeds: list[int] = field(default_factory=list)
    sample_blocks_to_swap: int = -1
    sample_cfg_scale: float = 7.5
    sample_negative_prompt: str = ""
    sample_solver: str = "euler"
    sample_resolution: str = "smallest_bucket"
    sample_frame_count: int = 16
    wandb: bool = False
    wandb_project: str = "mirai"
    wandb_run_name: str = ""


@dataclass
class ComplianceConfig:
    enabled: bool = False
    require_provenance: bool = True
    require_rights_attestation: bool = True


@dataclass
class MemoryConfig:
    hardware_policy: str = "disabled"
    activation_checkpointing_policy: str = "none"
    tape_sac_budget_gib: float = 0.0
    tape_sac_recompute_moe_act: bool = False
    tape_sac_reload_cost_ms_per_gb: float = field(default=0.0, kw_only=True)
    tape_sac_layer_profile_path: str = field(default="", kw_only=True)
    expert_prefetch_predictor_mode: str = field(default="off", kw_only=True)
    tape_sac_dependency_search: bool = False
    frozen_weight_quantization: str = "none"
    non_expert_quantization: str = "none"
    nvfp4_scale_rule: str = "standard"
    frozen_weight_quantization_strategy: str = "disabled"
    # Empty inherits frozen_weight_quantization for a separate refiner DiT.
    refiner_frozen_weight_quantization: str = ""
    frozen_weight_packed_state_path: str = ""
    expert_precision_plan_path: str = ""
    # Opt-in rare-expert PTQ calibration audit and minimum-coverage fallback.
    expert_ptq_rare_audit: bool = False
    expert_ptq_min_calibration_tokens: int = 0
    expert_input_scale_path: str = ""
    expert_structured_sparsity: str = "disabled"
    expert_fused_iq1: bool = False
    quantization_block_size: int = 64
    weight_residency_strategy: str = "disabled"
    stream_disk_keep_blocks_resident: bool = field(default=False, kw_only=True)
    packed_pinned_host_layers: int | None = field(default=None, kw_only=True)
    packed_host_ring_slots: int = field(default=2, kw_only=True)
    packed_vram_resident_layers: int = field(default=0, kw_only=True)
    packed_vram_budget_gib: float = field(default=0.0, kw_only=True)
    stream_disk_direct_shards: bool = False
    expert_weight_access: str = "auto"
    expert_dequant_chunk_size: int = 0
    expert_device_cache_gib: float = 0.0
    expert_device_cache_policy: str = "lru"
    expert_device_cache_hysteresis_ratio: float = field(default=1.0, kw_only=True)
    expert_device_cache_hysteresis_margin: float = field(default=0.0, kw_only=True)
    expert_device_cache_hot_fraction: float = 0.5
    expert_device_cache_cost_profile_path: str = ""
    expert_cpu_offload_policy: str = "static_tokens"
    expert_cpu_roofline_profile_path: str = ""
    expert_cpu_fp8_library_path: str = ""
    microbatch_weight_cache: bool = False
    microbatch_weight_cache_gib: float = 0.0
    expert_transfer_profile_path: str = ""
    device_residency_budget_gib: float = 0.0
    unified_paged_vram_pool: bool = False
    unified_paged_vram_pool_training: bool = False
    unified_paged_vram_direct_fp4: bool = False
    unified_paged_vram_pool_gib: float = 0.0
    quantize_experts_on_load: bool = False
    router_quantization: str = "disabled"
    router_quantization_calibration_path: str = ""
    moe_kernel_backend: str = "auto"
    flashinfer_graph_max_tokens: int = 0
    cuda_memory_fraction: float = 1.0
    dual_orientation_packed_backward: bool = False
    dual_orientation_host_budget_gib: float = 0.0
    minimum_system_memory_gib: float = 0.0
    block_swap_memory_check_interval_seconds: float = 0.0
    # Independent page-locked host-memory ceiling for block residency and packed
    # state preload. Over-budget tensors remain in pageable host memory; tensor
    # values and persistence formats are unchanged.
    max_pinned_host_gib: float = 12.0
    trainable_parameter_offload: bool = False
    # Disk-backed packed expert state is served from host RAM by default: "pinned"
    # (page-locked, enables async H2D) with an automatic degrade to "ram" (pageable)
    # only. RAM is the sole primary path -- it never auto-degrades to disk streaming.
    # "off" is an explicit opt-in to disk-backed lazy get_slice (streams every expert
    # off disk each forward/backward, causing sustained storage traffic) and must
    # be chosen by hand.
    packed_state_preload: str = "pinned"
    # Exact active-expert batch cache for explicit disk streaming. Zero keeps
    # the direct-range path allocation-identical; positive values are a strict
    # pageable/pinned host-RAM ceiling and require packed_state_preload="off".
    packed_stream_cache_gib: float = 0.0
    # Optional direct storage-to-CUDA backend. "staged" preserves the normal
    # bounded host path; "gds" is explicit and fails when true GDS is unavailable.
    packed_stream_backend: str = "staged"
    packed_stream_gds_batch_depth: int = 0
    packed_stream_gds_vram_lookahead_slots: int = 0
    packed_stream_gds_allow_compat: bool = False
    packed_stream_overlap_telemetry: bool = False
    packed_stream_persistent_wave_arena: bool = False
    packed_stream_zero_copy_reads: bool = False
    packed_stream_cache_eviction: str = "lru"
    packed_stream_cache_pin_layers: int = 0
    packed_stream_share_host_runs: bool = False
    packed_stream_lossless_pages: bool = False
    packed_stream_cache_pinned_fraction: float = 0.0
    packed_stream_prefetch_depth: int = 0
    packed_stream_io_uring_flags: list[str] = field(default_factory=list)
    packed_stream_write_combined_staging: bool = False
    packed_stream_cuda_batch_copy: bool = False
    packed_stream_backward_oracle_depth: int = 0
    packed_stream_backward_budget_mib: int = 0
    packed_stream_adaptive_backward: bool = False
    packed_stream_timestep_warmup_bins: int = 0
    packed_stream_online_lookahead_rank: int = 0
    packed_bitplane_streaming: bool = False
    bitplane_routed_cuda: bool = False
    bitplane_lut_dtype: str = "fp32"
    require_disk_streaming_budget: bool = False
    packed_stream_per_layer_slot_quotas_path: str = ""
    packed_stream_readv_slot_bank: bool = False
    packed_stream_native_victim_select: bool = False
    packed_stream_caller_worker: bool = False
    moe_device_group_offsets: bool = False
    # MoE kernel and dispatch selection. Config values are the public control
    # surface; execution owners validate backend availability.
    moe_dispatch: str = "vectorized"  # vectorized|legacy|triton|triton_persistent
    moe_dispatch_preprocess: str = "host"  # host|device|sonic
    moe_dispatch_counting_sort: bool = False
    # Zero preserves lazy first-use autotuning. Positive values tune the
    # provider-declared persistent grouped-GEMM shapes during trainer startup.
    moe_autotune_warmup_rows: int = 0
    # Grouped-GEMM backend registry (below moe_dispatch, moe/runtime/gemm.py): "auto"
    # (default) inherits the moe_dispatch selection; per-role
    # keys are "" = inherit the main key. See CONFIG_REFERENCE.md for full semantics.
    moe_gemm_backend: str = "auto"  # auto|bmm|persistent|torch_grouped
    moe_gemm_backend_forward: str = ""  # inherited backend or deepgemm_fp8
    frozen_weight_backward_precision: str = "bf16"
    moe_permutation_elision: bool = False
    moe_tile_skip_null_experts: bool = False
    moe_gemm_backend_dx: str = ""  # ""|auto|bmm|persistent|torch_grouped
    moe_gemm_backend_dw: str = ""  # ""|auto|bmm|persistent|torch_grouped
    sharq_activation_decomp: bool = False
    sharq_selector: str = "element24"
    quant_grid_rotation_mode: str = "off"
    moe_fused_gated_mlp: bool = False
    moe_fused_gated_mlp_backend: str = "reference"
    pytorch_grouped_mm_dw: bool = False
    pytorch_scaled_addmm: bool = False
    cudagraph_partition_memory_budget: int = 0
    moe_routed_gemm: str = "disabled"  # disabled|auto|triton
    moe_routed_gemm_tuning: str = "off"  # off|online|warmup_only
    moe_routed_gemm_cache_path: str = ""
    moe_routed_gemm_architecture: str = "auto"  # auto|indexed|distribution|persistent|tma_regular
    moe_batched_dequant: bool = True
    moe_pair_dequant: bool = True
    moe_batched_gather: bool = False
    moe_expert_autograd: str = "standard"
    moe_activation_backend: str = "torch"
    moe_packed_backward: str = "reference"
    moe_activation_quant: str = "none"
    moe_packed_autotune_warmup: bool = False
    moe_capture_packed_compute_island: bool = False
    moe_packed_graph_ring_depth: int = 1
    packed_shard_size_mb: int = 2048
    int8_workspace_mb: int = 0
    # Block-residency planning over the block-swap ring (all default = current
    # behavior; opt-in only). See mirai/core/training/residency_plan.py.
    block_residency_planner: str = "uniform"  # uniform | phase_aware
    block_swap_prefetch_depth: int = 1  # async prefetch ring depth (1-4)
    block_residency_priority: str = "index"  # index | routing_hot
    block_swap_transfer_strategy: str = "per_tensor"
    block_swap_adaptive_budget: bool = False
    block_swap_adaptive_target_free_gib: float = 0.0
    residency_exclusive_vram_ram: bool = False
    residency_unified_boundary_budget: bool = False

    def validate_prefetch_and_reload(self) -> None:
        cost = self.tape_sac_reload_cost_ms_per_gb
        if type(cost) not in (int, float) or cost < 0 or not math.isfinite(cost):
            raise ConfigError("memory.tape_sac_reload_cost_ms_per_gb must be a finite nonnegative number.")
        if type(self.tape_sac_layer_profile_path) is not str:
            raise ConfigError("memory.tape_sac_layer_profile_path must be a string.")
        if self.activation_checkpointing_policy != "tape_sac":
            for key in ("tape_sac_reload_cost_ms_per_gb", "tape_sac_layer_profile_path"):
                if getattr(self, key):
                    raise ConfigError(f"memory.{key} requires activation_checkpointing_policy='tape_sac'.")
        mode = self.expert_prefetch_predictor_mode
        if type(mode) is not str or mode not in ("off", "residual", "online", "grouter"):
            raise ConfigError("memory.expert_prefetch_predictor_mode must be off, residual, online or grouter.")
        if mode != "off" and self.packed_stream_online_lookahead_rank:
            raise ConfigError("memory.expert_prefetch_predictor_mode conflicts with packed_stream_online_lookahead_rank.")

    def __post_init__(self) -> None:
        if self.non_expert_quantization not in ("none", "fp8", "nf4"):
            raise ConfigError("memory.non_expert_quantization must be none, fp8 or nf4.")
        self.validate_prefetch_and_reload()
        if type(self.tape_sac_recompute_moe_act) is not bool:
            raise ConfigError("memory.tape_sac_recompute_moe_act must be a boolean.")
        if type(self.tape_sac_dependency_search) is not bool:
            raise ConfigError("memory.tape_sac_dependency_search must be a boolean.")
        if self.tape_sac_dependency_search and self.activation_checkpointing_policy != "tape_sac":
            raise ConfigError("memory.tape_sac_dependency_search requires activation_checkpointing_policy='tape_sac'.")
        if type(self.stream_disk_keep_blocks_resident) is not bool:
            raise ConfigError("memory.stream_disk_keep_blocks_resident must be a boolean.")
        if self.stream_disk_keep_blocks_resident and str(self.weight_residency_strategy).strip().lower() != "stream_disk":
            raise ConfigError("memory.stream_disk_keep_blocks_resident requires stream_disk.")
        host = self.packed_pinned_host_layers
        slots = self.packed_host_ring_slots
        if host is not None and (type(host) is not int or host < 0):
            raise ConfigError("memory.packed_pinned_host_layers must be a nonnegative integer.")
        if type(slots) is not int or slots < 1:
            raise ConfigError("memory.packed_host_ring_slots must be a positive integer.")
        if (host is not None or slots != 2) and self.weight_residency_strategy.strip().lower() != "layer_pingpong":
            raise ConfigError("Packed host layer and ring settings require layer_pingpong.")
        layers = self.packed_vram_resident_layers
        budget = self.packed_vram_budget_gib
        if type(layers) is not int or layers < 0:
            raise ConfigError("memory.packed_vram_resident_layers must be a nonnegative integer.")
        if type(budget) not in (int, float) or not 0 <= budget < math.inf:
            raise ConfigError("memory.packed_vram_budget_gib must be finite and nonnegative.")
        if layers and budget:
            raise ConfigError("packed_vram_resident_layers and packed_vram_budget_gib are mutually exclusive.")
        if type(self.stream_disk_direct_shards) is not bool:
            raise ConfigError("memory.stream_disk_direct_shards must be a boolean.")
        if (
            self.stream_disk_direct_shards
            and str(self.weight_residency_strategy).strip().lower() != "stream_disk"
        ):
            raise ConfigError(
                "memory.stream_disk_direct_shards=true requires "
                "memory.weight_residency_strategy='stream_disk'."
            )
        value = self.moe_packed_backward
        if not isinstance(value, str) or value.strip().lower() not in {"reference", "triton_w4a16_fused"}:
            raise ConfigError("memory.moe_packed_backward has an unsupported value.")
        object.__setattr__(self, "moe_packed_backward", value.strip().lower())
        value = self.moe_activation_quant
        if not isinstance(value, str) or value.strip().lower() not in {"none", "fp8_e4m3", "nvfp4"}:
            raise ConfigError("memory.moe_activation_quant has an unsupported value.")
        object.__setattr__(self, "moe_activation_quant", value.strip().lower())
        if type(self.moe_packed_autotune_warmup) is not bool:
            raise ConfigError("memory.moe_packed_autotune_warmup must be a bool.")
        if type(self.moe_capture_packed_compute_island) is not bool:
            raise ConfigError("memory.moe_capture_packed_compute_island must be a bool.")
        if (type(self.moe_packed_graph_ring_depth) is not int or not 1 <= self.moe_packed_graph_ring_depth <= 4
                or (self.moe_packed_graph_ring_depth > 1 and not self.moe_capture_packed_compute_island)):
            raise ConfigError("memory.moe_packed_graph_ring_depth requires 1..4 and compute-island capture above 1.")
        backend = str(self.packed_stream_backend).strip().lower()
        if type(self.expert_ptq_rare_audit) is not bool:
            raise ConfigError("memory.expert_ptq_rare_audit must be a boolean.")
        if type(self.expert_ptq_min_calibration_tokens) is not int or self.expert_ptq_min_calibration_tokens < 0:
            raise ConfigError("memory.expert_ptq_min_calibration_tokens must be a non-negative integer.")
        for field_name in (
            "packed_stream_overlap_telemetry",
            "moe_device_group_offsets",
            "packed_stream_persistent_wave_arena",
            "packed_stream_zero_copy_reads",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise ConfigError(f"memory.{field_name} must be a boolean.")
        for field_name in (
            "packed_stream_gds_batch_depth",
            "packed_stream_gds_vram_lookahead_slots",
        ):
            if type(getattr(self, field_name)) is not int:
                raise ConfigError(f"memory.{field_name} must be an integer.")
        if self.packed_stream_gds_batch_depth != 0 and not 2 <= self.packed_stream_gds_batch_depth <= 128:
            raise ConfigError("memory.packed_stream_gds_batch_depth must be 0 or an integer in [2, 128].")
        if self.packed_stream_gds_vram_lookahead_slots != 0 and not 1 <= self.packed_stream_gds_vram_lookahead_slots <= 64:
            raise ConfigError("memory.packed_stream_gds_vram_lookahead_slots must be 0 or an integer in [1, 64].")
        if type(self.packed_stream_gds_allow_compat) is not bool:
            raise ConfigError("memory.packed_stream_gds_allow_compat must be a boolean.")
        if backend != "gds" and (
            self.packed_stream_gds_batch_depth
            or self.packed_stream_gds_vram_lookahead_slots
            or self.packed_stream_gds_allow_compat
        ):
            raise ConfigError(
                "memory.packed_stream_gds_batch_depth, "
                "memory.packed_stream_gds_vram_lookahead_slots, and "
                "memory.packed_stream_gds_allow_compat require "
                "memory.packed_stream_backend='gds'."
            )
        direct_stream_backends = {"direct_io", "io_uring"}
        if type(self.packed_stream_lossless_pages) is not bool or (
            self.packed_stream_lossless_pages and (
                backend != "staged" or str(self.weight_residency_strategy).strip().lower() != "stream_disk"
            )
        ):
            raise ConfigError("memory.packed_stream_lossless_pages requires a boolean and staged stream_disk when enabled.")
        if self.packed_stream_persistent_wave_arena and backend not in direct_stream_backends:
            raise ConfigError(
                "memory.packed_stream_persistent_wave_arena requires "
                "packed_stream_backend='direct_io' or 'io_uring'."
            )
        if self.packed_stream_zero_copy_reads and backend not in direct_stream_backends:
            raise ConfigError(
                "memory.packed_stream_zero_copy_reads requires "
                "packed_stream_backend='direct_io' or 'io_uring'."
            )
        eviction = str(self.packed_stream_cache_eviction).strip().lower()
        if eviction not in {"lru", "pinned_fraction", "schedule_opt", "scan_resistant", "hot_scales", "s3_fifo", "static_pin"}:
            raise ConfigError(
                "memory.packed_stream_cache_eviction must be lru, pinned_fraction, schedule_opt, hot_scales, scan_resistant, s3_fifo or static_pin."
            )
        self.packed_stream_cache_eviction = eviction
        pin_layers = self.packed_stream_cache_pin_layers
        if type(pin_layers) is not int or pin_layers < 0:
            raise ConfigError("memory.packed_stream_cache_pin_layers must be a nonnegative integer.")
        if pin_layers and eviction != "static_pin":
            raise ConfigError("memory.packed_stream_cache_pin_layers requires static_pin.")
        lut_dtype = str(self.bitplane_lut_dtype).strip().lower()
        if lut_dtype not in {"fp32", "fp16", "bf16"}:
            raise ConfigError("memory.bitplane_lut_dtype must be fp32, fp16, or bf16.")
        self.bitplane_lut_dtype = lut_dtype
        for bool_name in (
            "bitplane_routed_cuda",
            "require_disk_streaming_budget",
            "packed_stream_readv_slot_bank",
            "packed_stream_native_victim_select",
            "packed_stream_caller_worker",
        ):
            if type(getattr(self, bool_name)) is not bool:
                raise ConfigError(f"memory.{bool_name} must be a boolean.")
        for flag in ("packed_stream_readv_slot_bank", "packed_stream_native_victim_select"):
            if getattr(self, flag) and backend != "io_uring":
                raise ConfigError(f"memory.{flag} requires memory.packed_stream_backend='io_uring'.")
        if not isinstance(self.packed_stream_per_layer_slot_quotas_path, str):
            raise ConfigError("memory.packed_stream_per_layer_slot_quotas_path must be a string path.")
        if type(self.packed_stream_share_host_runs) is not bool or (
            self.packed_stream_share_host_runs and (
                backend == "gds" or str(self.weight_residency_strategy).strip().lower() != "stream_disk"
                or type(self.packed_stream_cache_gib) not in (int, float) or not self.packed_stream_cache_gib > 0
            )
        ):
            raise ConfigError("memory.packed_stream_share_host_runs requires a boolean and a positive host disk cache.")
        raw_fraction = self.packed_stream_cache_pinned_fraction
        if type(raw_fraction) not in {int, float}:
            raise ConfigError("memory.packed_stream_cache_pinned_fraction must be finite and in [0, 1].")
        fraction = float(raw_fraction)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ConfigError("memory.packed_stream_cache_pinned_fraction must be finite and in [0, 1].")
        self.packed_stream_cache_pinned_fraction = fraction
        if fraction > 0.0 and eviction not in {"pinned_fraction", "hot_scales"}:
            raise ConfigError(
                "memory.packed_stream_cache_pinned_fraction requires "
                "memory.packed_stream_cache_eviction='pinned_fraction' or 'hot_scales'."
            )
        if eviction == "hot_scales" and fraction <= 0.0:
            raise ConfigError("memory.packed_stream_cache_pinned_fraction must be positive for hot_scales.")
        if eviction == "pinned_fraction" and fraction <= 0.0:
            raise ConfigError(
                "memory.packed_stream_cache_pinned_fraction must be > 0 when "
                "memory.packed_stream_cache_eviction='pinned_fraction'."
            )
        if eviction != "lru":
            cache_gib_raw = self.packed_stream_cache_gib
            if type(cache_gib_raw) is bool or type(cache_gib_raw) not in {int, float}:
                raise ConfigError(
                    "memory.packed_stream_cache_eviction != 'lru' requires "
                    "memory.packed_stream_cache_gib > 0."
                )
            cache_gib = float(cache_gib_raw)
            if not math.isfinite(cache_gib) or cache_gib <= 0.0:
                raise ConfigError(
                    "memory.packed_stream_cache_eviction != 'lru' requires "
                    "memory.packed_stream_cache_gib > 0."
                )
            if backend not in {"staged", "direct_io", "io_uring"}:
                raise ConfigError(
                    "memory.packed_stream_cache_eviction != 'lru' requires a host-backed "
                    "memory.packed_stream_backend (staged, direct_io, or io_uring)."
                )
        if type(self.unified_paged_vram_pool) is not bool:
            raise ConfigError("memory.unified_paged_vram_pool must be a boolean.")
        if type(self.unified_paged_vram_direct_fp4) is not bool:
            raise ConfigError("memory.unified_paged_vram_direct_fp4 must be a boolean.")
        if type(self.unified_paged_vram_pool_training) is not bool:
            raise ConfigError("memory.unified_paged_vram_pool_training must be a boolean.")
        if self.unified_paged_vram_pool_training and not self.unified_paged_vram_pool:
            raise ConfigError("memory.unified_paged_vram_pool_training requires memory.unified_paged_vram_pool=true.")
        if self.unified_paged_vram_pool_training and self.unified_paged_vram_direct_fp4:
            raise ConfigError(
                "memory.unified_paged_vram_direct_fp4 is inference-only and cannot be combined "
                "with memory.unified_paged_vram_pool_training."
            )
        if self.unified_paged_vram_direct_fp4 and not self.unified_paged_vram_pool:
            raise ConfigError("memory.unified_paged_vram_direct_fp4 requires unified_paged_vram_pool.")
        if (type(self.unified_paged_vram_pool_gib) not in {int, float}
                or not math.isfinite(self.unified_paged_vram_pool_gib)
                or self.unified_paged_vram_pool_gib < 0):
            raise ConfigError("memory.unified_paged_vram_pool_gib must be finite and non-negative.")
        if self.unified_paged_vram_pool and self.unified_paged_vram_pool_gib <= 0:
            raise ConfigError("memory.unified_paged_vram_pool requires a positive unified_paged_vram_pool_gib.")
        for field_name in (
            "packed_stream_backward_oracle_depth",
            "packed_stream_backward_budget_mib",
            "packed_stream_timestep_warmup_bins",
            "packed_stream_online_lookahead_rank",
        ):
            raw_value = getattr(self, field_name)
            if type(raw_value) is not int:
                raise ConfigError(f"memory.{field_name} must be an integer.")
        if not 0 <= self.packed_stream_backward_oracle_depth <= 4:
            raise ConfigError("memory.packed_stream_backward_oracle_depth must be between 0 and 4.")
        if type(self.packed_stream_adaptive_backward) is not bool or (
            self.packed_stream_adaptive_backward and not self.packed_stream_backward_budget_mib
        ):
            raise ConfigError("memory.packed_stream_adaptive_backward requires a boolean and positive backward budget.")
        if not 0 <= self.packed_stream_backward_budget_mib < 2**43 or (
            self.packed_stream_backward_budget_mib and not self.packed_stream_backward_oracle_depth
        ):
            raise ConfigError("memory.packed_stream_backward_budget_mib requires non-negative MiB and an active oracle.")
        if not 0 <= self.packed_stream_timestep_warmup_bins <= 64:
            raise ConfigError("memory.packed_stream_timestep_warmup_bins must be between 0 and 64.")
        rank = self.packed_stream_online_lookahead_rank
        if rank != 0 and not 4 <= rank <= 128:
            raise ConfigError("memory.packed_stream_online_lookahead_rank must be 0 or between 4 and 128.")
        training_prefetch = (
            self.packed_stream_backward_oracle_depth > 0
            or self.packed_stream_timestep_warmup_bins > 0
            or rank > 0
        )
        if training_prefetch and str(self.weight_residency_strategy).strip().lower() != "stream_disk":
            raise ConfigError(
                "Positive packed-stream training prefetch values require weight_residency_strategy='stream_disk'."
            )
        if training_prefetch and float(self.packed_stream_cache_gib) <= 0:
            raise ConfigError("Positive packed-stream training prefetch values require packed_stream_cache_gib > 0.")
        if training_prefetch and backend not in {"staged", "direct_io", "io_uring"}:
            raise ConfigError(
                "Packed-stream training prefetch requires a host-backed packed_stream_backend "
                "(staged, direct_io, or io_uring)."
            )


@dataclass
class TrainingConfig:
    preset: str | None = None
    model: ModelConfig = field(default_factory=ModelConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    training: TrainingSection = field(default_factory=TrainingSection)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    compliance: ComplianceConfig = field(default_factory=ComplianceConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, user_raw: dict[str, Any] | None = None) -> TrainingConfig:
        model_table = _validate_root(payload)
        from .training_stack_profile import expand_profile

        payload = expand_profile(payload, user_raw=user_raw)
        inference = _parse_inference(payload)
        model = _parse_model(model_table)
        strategy = _parse_strategy(payload)
        training = _parse_training(payload)
        optimizer = _parse_optimizer(payload)
        adapter = _parse_adapter(payload, model, training, optimizer)
        _validate_stack(training, adapter, optimizer)
        _validate_objective_and_adapter(training, adapter)
        dataset = _parse_dataset(payload)
        logging_cfg, compliance_cfg = _parse_logging_and_compliance(payload)
        memory_table = _expect_table("memory", payload.get("memory", {}))
        memory_cfg = _parse_memory(memory_table, model)
        validate_layout_options(training, memory_cfg)
        validate_video_execution(training, memory_cfg)
        _validate_expert_cache(memory_cfg, inference, model, training, adapter)
        _validate_training_memory(memory_cfg, model, training, adapter, optimizer)
        _validate_weight_residency(memory_table, memory_cfg, inference, model, training, adapter, optimizer)
        return cls(
            preset=payload.get("preset"),
            model=model,
            strategy=strategy,
            inference=inference,
            training=training,
            optimizer=optimizer,
            adapter=adapter,
            dataset=dataset,
            logging=logging_cfg,
            compliance=compliance_cfg,
            memory=memory_cfg,
        )


def dual_orientation_error(memory: MemoryConfig, blocks_to_swap: int, adapter_type: str) -> str | None:
    if memory.non_expert_quantization not in ("none", "nf4"):
        return "dual_orientation_packed_backward requires non_expert_quantization=none or nf4."
    if str(memory.expert_precision_plan_path).strip():
        return "dual_orientation_packed_backward cannot use an expert_precision_plan_path."
    fmt = memory.frozen_weight_quantization
    if fmt not in ("nf4", "int8", "none"):
        return f"dual_orientation_packed_backward cannot exactly reorient {fmt}."
    if (memory.weight_residency_strategy != "disabled" or blocks_to_swap
            or memory.expert_weight_access not in (
                "auto", "full_dequant", "active_dequant", "chunked_dequant", "active_group_dequant"
            )):
        return "dual_orientation_packed_backward requires resident weights."
    if (memory.moe_expert_autograd != "standard" or memory.moe_gemm_backend not in ("auto", "bmm")
            or memory.moe_kernel_backend not in ("auto", "torch", "grouped")
            or memory.moe_routed_gemm != "disabled" or memory.moe_dispatch == "triton_persistent"
            or memory.moe_gemm_backend_forward not in ("", "auto", "bmm")
            or memory.moe_gemm_backend_dx not in ("", "auto", "bmm")
            or memory.moe_packed_backward != "reference"):
        return "dual_orientation_packed_backward requires standard unfused expert projections."
    if adapter_type == "selected_expert":
        return "dual_orientation_packed_backward requires frozen weights."
    return None


def token_merge_error(params: ModelParams, policies: dict[str, dict[str, Any]]) -> str | None:
    if str(params.moe_routing_mode).strip().lower() != "token_choice":
        return "spatiotemporal_token_merge requires moe_routing_mode='token_choice'."
    if policies.get("mixture_of_depths", {}).get("enabled", False):
        return "spatiotemporal_token_merge cannot combine with mixture_of_depths."
    if params.moe_chain_of_experts:
        return "spatiotemporal_token_merge cannot combine with moe_chain_of_experts."
    if (params.moe_lightweight_top_k or params.moe_zero_experts
            or params.moe_copy_experts or params.moe_constant_experts):
        return "spatiotemporal_token_merge cannot combine with lightweight experts."
    return None


def validate_layout_options(training: TrainingSection, memory: MemoryConfig) -> None:
    mode = training.spatiotemporal_token_merge_mode
    ratio = training.spatiotemporal_token_merge_ratio
    if type(mode) is not str or mode not in ("off", "static_patches"):
        raise ConfigError("training.spatiotemporal_token_merge_mode must be off or static_patches.")
    if type(ratio) not in (int, float) or not 0 <= ratio <= 0.5:
        raise ConfigError("training.spatiotemporal_token_merge_ratio must be a finite number in [0, 0.5].")
    if ratio and mode != "static_patches":
        raise ConfigError("training.spatiotemporal_token_merge_ratio > 0 requires static_patches.")
    if mode == "static_patches" and not ratio:
        raise ConfigError("static_patches requires a positive spatiotemporal_token_merge_ratio.")
    budget = memory.dual_orientation_host_budget_gib
    if type(memory.dual_orientation_packed_backward) is not bool:
        raise ConfigError("memory.dual_orientation_packed_backward must be a bool.")
    if type(budget) not in (int, float) or not 0 <= budget < math.inf:
        raise ConfigError("memory.dual_orientation_host_budget_gib must be a finite number >= 0.")
    if budget and not memory.dual_orientation_packed_backward:
        raise ConfigError("dual_orientation_host_budget_gib requires dual_orientation_packed_backward.")


def _validate_root(payload: dict[str, Any]) -> dict[str, Any]:
    root_allowed = {
        "preset",
        "model",
        "strategy",
        "inference",
        "training",
        "optimizer",
        "adapter",
        "dataset",
        "logging",
        "compliance",
        "memory",
    }
    _forbid_unknown("root", payload, root_allowed)

    model_table = _expect_table("model", payload.get("model", {}))
    if "variant" in model_table:
        raise ConfigError(
            "Unknown config key 'model.variant'. "
            "Use 'model.params.variant' instead."
        )
    model_allowed = {
        "type",
        "path",
        "dtype",
        "attention_backend",
        "hash_snapshot_contents",
        "provider_module",
        "params",
    }
    _forbid_unknown("model", model_table, model_allowed)
    return model_table


def _parse_inference(payload: dict[str, Any]) -> InferenceConfig:
    inference_table = _expect_table("inference", payload.get("inference", {}))
    _forbid_unknown(
        "inference",
        inference_table,
        {
            "task",
            "flashinfer_dit_ops",
            "cecar_predictor_path",
            "spec_prefetch_artifact_path",
            "learned_expert_prefetch",
            "learned_expert_prefetch_predictor_path",
            "rhymeflow_keyframe_density",
            "rhymeflow_similarity_threshold",
            "rhymeflow_cache_budget_gib",
            "esea_schedule_path",
            "allot_plan_path",
            "input_audio",
            "preserve_input_audio",
            "reference_images",
            "denoising_strength",
            "prompt_rewriter",
            "cfg_mode",
            "cfg_interval",
            "uncond_reuse_stride",
            "diffusion_cache_threshold",
            "diffusion_cache_max_reuse",
            "diffusion_cache_stable_threshold",
            "diffusion_cache_stability_delta",
            "diffusion_cache_linear_forecast",
            "diffusion_cache_mode",
            "diffusion_cache_teacache_coefficients",
            "diffusion_cache_magcache_ratios",
            "diffusion_cache_retention_steps",
            "diffusion_cache_forecast_order",
            "resident_first_enabled",
            "resident_first_max_dropped_mass",
            "resident_first_min_score_ratio",
            "picard_k2_enabled",
            "picard_k2_tol",
            "picard_k2_max_iters",
            "multi_seed_layer_reuse",
            "hybrid_relay_enabled",
            "hybrid_relay_sigma_switch",
            "hybrid_relay_draft_provider",
            "lookahead_residual_mlp",
            "lookahead_residual_max_active_ratio",
            "lookahead_residual_refresh_interval",
            "sparse_attention_mode",
            "hva_anchor_backend",
            "sparse_attention_density",
            "spade_mass_target",
            "sparse_attention_selector",
            "sparse_attention_west_prior_path",
            "bsa_execution_planner",
            "bsa_execution_profile_path",
            "sparse_attention_layout",
            "sparse_attention_window",
            "sparse_attention_window_1d",
            "sparse_cache_coupling",
            "sparse_cache_mass",
            "sparse_cache_block_size",
            "sparse_cache_max_age",
            "sparse_cache_drift_threshold",
            "sparse_cache_residual_decay",
            "keep_text_encoder_resident",
            "stage_text_encoder_before_denoiser",
            "stage_vae_after_denoiser",
            "text_encoder_weight_quantization",
            "keep_vae_resident",
            "vae_tiling",
            "vae_tile_size",
            "vae_tile_stride",
            "expert_feature_cache",
            "expert_feature_cache_drift_threshold",
            "expert_feature_cache_max_reuse_span",
            "expert_feature_cache_slots",
            "temporal_expert_feature_cache",
            "temporal_expert_feature_cache_cosine_threshold",
            "temporal_expert_feature_cache_max_reuse_span",
            "temporal_expert_feature_cache_capacity_gib",
            "temporal_expert_cpu_max_misses",
            "temporal_expert_lookahead_layers",
            "expert_miss_surrogate_path",
            "expert_folding_mode",
            "expert_folding_bundle_path",
            "moe_inference_topk",
            "moe_inference_norm_topk",
            "moe_inference_topk_schedule",
            "moe_token_chunk_size",
            "blocks_to_swap",
            "block_swap_mode",
            "refiner_blocks_to_swap",
            "refiner_block_swap_mode",
        },
    )
    if not isinstance(inference_table.get("flashinfer_dit_ops", False), bool):
        raise ConfigError("inference.flashinfer_dit_ops must be a boolean.")
    inference_blocks_to_swap = int(inference_table.get("blocks_to_swap", 0))
    inference_refiner_blocks_to_swap = int(
        inference_table.get("refiner_blocks_to_swap", 0)
    )
    inference_text_encoder_quantization = str(
        inference_table.get("text_encoder_weight_quantization", "none")
    ).strip().lower()
    if inference_text_encoder_quantization not in {"none", "int8", "nf4"}:
        raise ConfigError(
            "inference.text_encoder_weight_quantization must be 'none', "
            f"'int8', or 'nf4'; got '{inference_text_encoder_quantization}'."
        )
    if (
        inference_text_encoder_quantization != "none"
        and not bool(
            inference_table.get("stage_text_encoder_before_denoiser", False)
        )
    ):
        raise ConfigError(
            "inference.text_encoder_weight_quantization requires "
            "inference.stage_text_encoder_before_denoiser=true."
        )
    if (
        bool(inference_table.get("stage_text_encoder_before_denoiser", False))
        and bool(inference_table.get("keep_text_encoder_resident", False))
    ):
        raise ConfigError(
            "inference.stage_text_encoder_before_denoiser=true is incompatible "
            "with inference.keep_text_encoder_resident=true."
        )
    if inference_table.get("stage_vae_after_denoiser") and inference_table.get("keep_vae_resident"):
        raise ConfigError(
            "inference.stage_vae_after_denoiser=true is incompatible "
            "with inference.keep_vae_resident=true."
        )
    if inference_blocks_to_swap < 0:
        raise ConfigError("inference.blocks_to_swap must be >= 0.")
    if inference_refiner_blocks_to_swap < 0:
        raise ConfigError("inference.refiner_blocks_to_swap must be >= 0.")
    inference_vae_tile_size = int(inference_table.get("vae_tile_size", 256))
    inference_vae_tile_stride = int(inference_table.get("vae_tile_stride", 192))
    if inference_vae_tile_size <= 0:
        raise ConfigError("inference.vae_tile_size must be > 0.")
    if not 0 < inference_vae_tile_stride <= inference_vae_tile_size:
        raise ConfigError(
            "inference.vae_tile_stride must be > 0 and no greater than "
            "inference.vae_tile_size."
        )
    for inference_topk_key in ("moe_inference_topk", "moe_inference_norm_topk"):
        inference_topk_value = inference_table.get(inference_topk_key, 0)
        if type(inference_topk_value) is not int or inference_topk_value < 0:
            raise ConfigError(f"inference.{inference_topk_key} must be a non-negative integer.")
    inference_moe_topk = inference_table.get("moe_inference_topk", 0)
    inference_moe_norm_topk = inference_table.get("moe_inference_norm_topk", 0)
    inference_moe_topk_schedule = inference_table.get("moe_inference_topk_schedule", "")
    if not isinstance(inference_moe_topk_schedule, str):
        raise ConfigError("inference.moe_inference_topk_schedule must be a string.")
    inference_moe_topk_schedule = inference_moe_topk_schedule.strip()
    if inference_moe_norm_topk and inference_moe_topk and inference_moe_norm_topk < inference_moe_topk:
        raise ConfigError("inference.moe_inference_norm_topk must be >= inference.moe_inference_topk.")
    if inference_moe_norm_topk and not inference_moe_topk and not inference_moe_topk_schedule:
        raise ConfigError(
            "inference.moe_inference_norm_topk requires inference.moe_inference_topk "
            "or inference.moe_inference_topk_schedule."
        )
    inference_moe_token_chunk_size = inference_table.get("moe_token_chunk_size", 0)
    if type(inference_moe_token_chunk_size) is not int or inference_moe_token_chunk_size < 0:
        raise ConfigError("inference.moe_token_chunk_size must be >= 0.")
    expert_folding_mode = str(inference_table.get("expert_folding_mode", "off")).strip().lower()
    if expert_folding_mode not in {"off", "video_warmup_pruning", "scalar_folding"}:
        raise ConfigError("inference.expert_folding_mode must be off, video_warmup_pruning, or scalar_folding.")
    folding_bundle = inference_table.get("expert_folding_bundle_path", "")
    if not isinstance(folding_bundle, str):
        raise ConfigError("inference.expert_folding_bundle_path must be a string.")
    folding_bundle = folding_bundle.strip()
    if bool(folding_bundle) != (expert_folding_mode == "scalar_folding"):
        raise ConfigError("inference.expert_folding_bundle_path is required only for scalar_folding.")
    temporal_feature_cache = inference_table.get("temporal_expert_feature_cache", False)
    if not isinstance(temporal_feature_cache, bool):
        raise ConfigError("inference.temporal_expert_feature_cache must be a boolean.")
    recovery_path = inference_table.get("expert_miss_surrogate_path", "")
    if not isinstance(recovery_path, str):
        raise ConfigError("inference.expert_miss_surrogate_path must be a string.")
    recovery_path = recovery_path.strip()
    learned_expert_prefetch = inference_table.get("learned_expert_prefetch", False)
    if type(learned_expert_prefetch) is not bool:
        raise ConfigError("inference.learned_expert_prefetch must be a boolean.")
    learned_predictor_path = inference_table.get("learned_expert_prefetch_predictor_path", "")
    if not isinstance(learned_predictor_path, str):
        raise ConfigError("inference.learned_expert_prefetch_predictor_path must be a string.")
    learned_predictor_path = learned_predictor_path.strip()
    spec_prefetch_path = inference_table.get("spec_prefetch_artifact_path", "")
    if not isinstance(spec_prefetch_path, str):
        raise ConfigError("inference.spec_prefetch_artifact_path must be a string.")
    spec_prefetch_path = _validate_no_control_path(
        "inference.spec_prefetch_artifact_path", spec_prefetch_path.strip()
    )
    if learned_predictor_path and not learned_expert_prefetch:
        raise ConfigError("Cross-step expert prediction requires learned_expert_prefetch.")
    if learned_expert_prefetch and (
        temporal_feature_cache or expert_folding_mode != "off"
        or inference_moe_token_chunk_size > 0
    ):
        raise ConfigError("Learned expert prefetch excludes feature reuse, pruning and token chunking.")
    temporal_lookahead = inference_table.get("temporal_expert_lookahead_layers", 1)
    if type(temporal_lookahead) is not int or temporal_lookahead not in (1, 2):
        raise ConfigError("inference.temporal_expert_lookahead_layers must be 1 or 2.")
    temporal_cpu_max_misses = inference_table.get("temporal_expert_cpu_max_misses", 0)
    if type(temporal_cpu_max_misses) is not int or not 0 <= temporal_cpu_max_misses <= 10:
        raise ConfigError("inference.temporal_expert_cpu_max_misses must be an integer in [0, 10].")
    if temporal_cpu_max_misses and not temporal_feature_cache:
        raise ConfigError("inference.temporal_expert_cpu_max_misses requires temporal feature reuse.")
    if recovery_path and (temporal_feature_cache or temporal_cpu_max_misses or learned_expert_prefetch
                          or expert_folding_mode != "off" or inference_moe_token_chunk_size):
        raise ConfigError("Expert miss recovery excludes feature reuse, folding, learned prefetch and token chunking.")
    if expert_folding_mode != "off" and (temporal_feature_cache or inference_moe_token_chunk_size > 0):
        raise ConfigError("Video warmup pruning is incompatible with temporal feature reuse or token chunking.")
    temporal_threshold_raw = inference_table.get(
        "temporal_expert_feature_cache_cosine_threshold", 0.99
    )
    temporal_capacity_raw = inference_table.get(
        "temporal_expert_feature_cache_capacity_gib", 0.0
    )
    if type(temporal_threshold_raw) not in {int, float}:
        raise ConfigError(
            "inference.temporal_expert_feature_cache_cosine_threshold "
            "must be finite and in [0, 1]."
        )
    if type(temporal_capacity_raw) not in {int, float}:
        raise ConfigError(
            "inference.temporal_expert_feature_cache_capacity_gib "
            "must be finite and >= 0."
        )
    try:
        temporal_threshold = float(temporal_threshold_raw)
        temporal_capacity = float(temporal_capacity_raw)
    except OverflowError as exc:
        raise ConfigError("Temporal expert feature cache numeric bounds must be finite.") from exc
    if not math.isfinite(temporal_threshold) or not 0 <= temporal_threshold <= 1:
        raise ConfigError(
            "inference.temporal_expert_feature_cache_cosine_threshold "
            "must be finite and in [0, 1]."
        )
    if not math.isfinite(temporal_capacity) or temporal_capacity < 0:
        raise ConfigError(
            "inference.temporal_expert_feature_cache_capacity_gib "
            "must be finite and >= 0."
        )
    temporal_max_reuse_span = inference_table.get(
        "temporal_expert_feature_cache_max_reuse_span", 2
    )
    if (
        type(temporal_max_reuse_span) is not int
        or not 0 <= temporal_max_reuse_span <= (1 << 31) - 1
    ):
        raise ConfigError(
            "inference.temporal_expert_feature_cache_max_reuse_span "
            "must be an integer in [0, 2147483647]."
        )
    if temporal_feature_cache and temporal_capacity <= 0:
        raise ConfigError(
            "inference.temporal_expert_feature_cache requires a positive "
            "inference.temporal_expert_feature_cache_capacity_gib."
        )
    if temporal_feature_cache and inference_moe_token_chunk_size > 0:
        raise ConfigError(
            "inference.temporal_expert_feature_cache is incompatible with "
            "positive inference.moe_token_chunk_size."
        )
    inference_block_swap_mode = str(
        inference_table.get("block_swap_mode", "sync")
    ).strip().lower()
    if inference_block_swap_mode not in {"sync", "async"}:
        raise ConfigError(
            "inference.block_swap_mode must be 'sync' or 'async'; "
            f"got '{inference_block_swap_mode}'."
        )
    inference_refiner_block_swap_mode = str(
        inference_table.get("refiner_block_swap_mode", "sync")
    ).strip().lower()
    if inference_refiner_block_swap_mode not in {"sync", "async"}:
        raise ConfigError(
            "inference.refiner_block_swap_mode must be 'sync' or 'async'; "
            f"got '{inference_refiner_block_swap_mode}'."
        )
    if inference_blocks_to_swap > 0 or inference_refiner_blocks_to_swap > 0:
        configured_residency_strategy = (
            str(
                _expect_table("memory", payload.get("memory", {})).get(
                    "weight_residency_strategy", "disabled"
                )
            )
            .strip()
            .lower()
        )
        if configured_residency_strategy not in {
            "",
            "auto",
            "block_swap",
            "stream_disk",
        }:
            raise ConfigError(
                "inference block swapping requires "
                "memory.weight_residency_strategy='block_swap' or "
                f"'stream_disk'; got '{configured_residency_strategy}'."
            )
    from mirai.core.inference.conditioning import normalize_inference_task

    try:
        inference_task = normalize_inference_task(
            str(inference_table.get("task", "text_to_video"))
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    raw_input_audio = inference_table.get("input_audio", "")
    if raw_input_audio is None:
        raw_input_audio = ""
    if not isinstance(raw_input_audio, str):
        raise ConfigError("inference.input_audio must be a path string.")
    inference_input_audio = str(raw_input_audio).strip()
    preserve_input_audio = inference_table.get("preserve_input_audio", False)
    if type(preserve_input_audio) is not bool:
        raise ConfigError("inference.preserve_input_audio must be a boolean.")
    if inference_input_audio and inference_task not in {
        "audio_to_video",
        "image_to_video",
        "video_to_video",
    }:
        raise ConfigError(
            "inference.input_audio is supported only for audio_to_video, "
            "image_to_video, or video_to_video."
        )
    if inference_table.get("reference_images") and inference_task not in {
        "text_to_video",
        "image_to_video",
        "video_to_video",
    }:
        raise ConfigError(
            "inference.reference_images is supported only for text_to_video, "
            "image_to_video, or video_to_video."
        )
    denoising_strength = float(
        inference_table.get("denoising_strength", 1.0)
    )
    if not 0.0 <= denoising_strength <= 1.0:
        raise ConfigError(
            "inference.denoising_strength must be between 0 and 1."
        )
    if inference_task != "video_to_video" and denoising_strength != 1.0:
        raise ConfigError(
            "inference.denoising_strength may differ from 1 only when "
            "inference.task='video_to_video'."
        )
    prompt_rewriter = str(
        inference_table.get("prompt_rewriter", "none")
    ).strip().lower() or "none"
    cfg_mode = str(inference_table.get("cfg_mode", "sequential")).strip().lower()
    cfg_interval = inference_table.get("cfg_interval", (0.0, 1.0))
    if (
        not isinstance(cfg_interval, (list, tuple))
        or len(cfg_interval) != 2
        or any(type(value) not in {float, int} for value in cfg_interval)
        or not 0 <= cfg_interval[0] <= cfg_interval[1] <= 1
    ):
        raise ValueError("inference.cfg_interval must be [start, end] within [0, 1].")
    reuse_stride = inference_table.get("uncond_reuse_stride", 1)
    diffusion_threshold = inference_table.get("diffusion_cache_threshold", 0.0)
    rhymeflow_density = inference_table.get("rhymeflow_keyframe_density", 1.0)
    if (type(rhymeflow_density) not in {int, float}
            or not math.isfinite(float(rhymeflow_density))
            or not 0 < float(rhymeflow_density) <= 1):
        raise ConfigError("inference.rhymeflow_keyframe_density must be in (0, 1].")
    rhymeflow_threshold = inference_table.get("rhymeflow_similarity_threshold")
    if rhymeflow_threshold is not None:
        if (type(rhymeflow_threshold) not in {int, float}
                or not math.isfinite(float(rhymeflow_threshold))
                or not -1 <= float(rhymeflow_threshold) <= 1):
            raise ConfigError("inference.rhymeflow_similarity_threshold must be finite and in [-1, 1].")
        if float(rhymeflow_density) == 1:
            raise ConfigError("inference.rhymeflow_similarity_threshold requires density below 1.")
    rhymeflow_cache_budget_gib = inference_table.get("rhymeflow_cache_budget_gib", 24.0)
    if (type(rhymeflow_cache_budget_gib) not in {int, float}
            or not math.isfinite(float(rhymeflow_cache_budget_gib))
            or float(rhymeflow_cache_budget_gib) <= 0.0):
        raise ConfigError("inference.rhymeflow_cache_budget_gib must be a positive finite number.")
    diffusion_max_reuse = inference_table.get("diffusion_cache_max_reuse", 1)
    if type(diffusion_threshold) not in {int, float} or not 0 <= diffusion_threshold < float("inf"):
        raise ValueError("inference.diffusion_cache_threshold must be finite and nonnegative.")
    if type(diffusion_max_reuse) is not int or diffusion_max_reuse < 1:
        raise ValueError("inference.diffusion_cache_max_reuse must be a positive integer.")
    if type(reuse_stride) is not int or reuse_stride < 1:
        raise ValueError("inference.uncond_reuse_stride must be a positive integer.")
    if cfg_mode not in {"sequential", "batched", "paired"}:
        raise ConfigError(
            "inference.cfg_mode must be 'sequential', 'batched', or 'paired'; "
            f"got '{cfg_mode}'."
        )
    sparse_mode = str(inference_table.get("sparse_attention_mode", "dense")).strip().lower()
    hva_anchor_backend = inference_table.get("hva_anchor_backend", "torch")
    sparse_density = inference_table.get("sparse_attention_density", 0.5)
    spade_mass = inference_table.get("spade_mass_target", 0.0)
    selector = inference_table.get("sparse_attention_selector", "none")
    west_prior = inference_table.get("sparse_attention_west_prior_path", "")
    bsa_planner = inference_table.get("bsa_execution_planner", "off")
    bsa_profile = inference_table.get("bsa_execution_profile_path", "")
    if not isinstance(bsa_planner, str) or not isinstance(bsa_profile, str):
        raise ConfigError("Block-sparse execution planner and profile path must be strings.")
    bsa_planner = bsa_planner.strip().lower()
    bsa_profile = _validate_no_control_path("inference.bsa_execution_profile_path", bsa_profile).strip()
    if not isinstance(selector, str) or not isinstance(west_prior, str):
        raise ConfigError("Sparse-attention selector and WEST prior path must be strings.")
    selector, west_prior = selector.strip().lower(), west_prior.strip()
    if not isinstance(hva_anchor_backend, str):
        raise ConfigError("inference.hva_anchor_backend must be 'torch' or 'triton'.")
    west_prior = _validate_no_control_path("inference.sparse_attention_west_prior_path", west_prior)
    esea_schedule_path = inference_table.get("esea_schedule_path", "")
    if not isinstance(esea_schedule_path, str):
        raise ConfigError("inference.esea_schedule_path must be a path string.")
    esea_schedule_path = esea_schedule_path.strip()
    cecar_predictor_path = inference_table.get("cecar_predictor_path", "")
    if not isinstance(cecar_predictor_path, str):
        raise ConfigError("inference.cecar_predictor_path must be a path string.")
    cecar_predictor_path = _validate_no_control_path(
        "inference.cecar_predictor_path", cecar_predictor_path
    ).strip()
    allot_plan_path = inference_table.get("allot_plan_path", "")
    if not isinstance(allot_plan_path, str):
        raise ConfigError("inference.allot_plan_path must be a path string.")
    allot_plan_path = allot_plan_path.strip()
    sparse_layout = str(inference_table.get("sparse_attention_layout", "3d")).strip().lower()
    sparse_window = inference_table.get("sparse_attention_window", (0, 8, 8))
    sparse_window_1d = inference_table.get("sparse_attention_window_1d", 256)
    if sparse_mode not in {"dense", "basa", "ab_sparse", "hva", "spade"} or sparse_layout not in {"3d", "1d"}:
        raise ConfigError("Invalid inference sparse-attention mode or layout.")
    if hva_anchor_backend not in {"torch", "triton"}:
        raise ConfigError("inference.hva_anchor_backend must be 'torch' or 'triton'.")
    if hva_anchor_backend == "triton" and (sparse_mode != "hva" or selector != "none"):
        raise ConfigError(
            "inference.hva_anchor_backend='triton' requires "
            "sparse_attention_mode='hva' and sparse_attention_selector='none'."
        )
    if type(sparse_density) not in {int, float} or not 0 < sparse_density <= 1:
        raise ConfigError("inference.sparse_attention_density must be in (0, 1].")
    if type(spade_mass) not in {int, float} or not 0 <= spade_mass <= 1:
        raise ConfigError("inference.spade_mass_target must be in [0, 1].")
    if spade_mass and (sparse_mode != "spade" or selector != "none"):
        raise ConfigError("inference.spade_mass_target requires spade without an additional selector.")
    if selector not in ("none", *SELECTORS):
        raise ConfigError("Unknown inference sparse-attention selector.")
    if bsa_planner not in {"off", "wavealign", "tessera", "flex", "triton_csr"}:
        raise ConfigError("Unknown block-sparse execution planner.")
    if bsa_planner != "off" and sparse_mode not in {"ab_sparse", "hva", "spade"}:
        raise ConfigError("A block-sparse execution planner requires a block-sparse attention mode.")
    if bsa_planner == "triton_csr" and selector != "none":
        raise ConfigError("The Triton CSR planner requires sparse_attention_selector='none'.")
    if bsa_profile and bsa_planner != "tessera":
        raise ConfigError("A block-sparse execution profile requires the Tessera planner.")
    if selector != "none" and sparse_mode not in {"ab_sparse", "hva", "spade"}:
        raise ConfigError("A block-sparse selector requires a block-sparse attention mode.")
    if bool(west_prior) != (selector == "west"):
        raise ConfigError("WEST requires exactly one offline prior path.")
    if sparse_mode in {"ab_sparse", "hva", "spade"} and sparse_layout != "3d":
        raise ConfigError("Block-sparse video attention requires the 3-D layout.")
    if allot_plan_path and not (
        sparse_mode == "basa" and sparse_layout == "1d"
        or sparse_mode in {"ab_sparse", "hva", "spade"} and sparse_layout == "3d"
        and selector == "none" and bsa_planner == "off"
    ):
        raise ConfigError("ALLOT requires 1-D BASA or block-sparse built-in selectors without a planner.")
    if (not isinstance(sparse_window, (list, tuple)) or len(sparse_window) != 3
            or any(type(v) is not int for v in sparse_window)
            or sparse_window[0] < 0 or min(sparse_window[1:]) < 1):
        raise ConfigError("inference.sparse_attention_window must be [T,H,W] with T >= 0 and H,W > 0.")
    if type(sparse_window_1d) is not int or sparse_window_1d < 1:
        raise ConfigError("inference.sparse_attention_window_1d must be a positive integer.")
    coupling_mode = str(inference_table.get("sparse_cache_coupling", "off")).strip().lower()
    coupling_mass = inference_table.get("sparse_cache_mass", 0.99)
    coupling_block = inference_table.get("sparse_cache_block_size", 128)
    coupling_age = inference_table.get("sparse_cache_max_age", 2)
    coupling_drift = inference_table.get("sparse_cache_drift_threshold", 0.1)
    coupling_decay = inference_table.get("sparse_cache_residual_decay", 1.0)
    if coupling_mode not in {"off", "losa", "recap"}:
        raise ConfigError("inference.sparse_cache_coupling must be 'off', 'losa', or 'recap'.")
    if type(coupling_mass) not in {int, float} or not 0 < coupling_mass <= 1:
        raise ConfigError("inference.sparse_cache_mass must be in (0, 1].")
    if type(coupling_block) is not int or coupling_block < 1:
        raise ConfigError("inference.sparse_cache_block_size must be a positive integer.")
    if type(coupling_age) is not int or coupling_age < 1:
        raise ConfigError("inference.sparse_cache_max_age must be a positive integer.")
    if type(coupling_drift) not in {int, float} or not 0 <= coupling_drift < float("inf"):
        raise ConfigError("inference.sparse_cache_drift_threshold must be finite and nonnegative.")
    if type(coupling_decay) not in {int, float} or not 0 <= coupling_decay <= 1:
        raise ConfigError("inference.sparse_cache_residual_decay must be in [0, 1].")
    if coupling_mode != "off" and (sparse_mode != "dense" or cfg_mode != "sequential"):
        raise ConfigError("Sparse-cache coupling requires dense attention mode and sequential CFG.")
    if coupling_mode == "recap" and not diffusion_threshold:
        raise ConfigError("RECAP requires a positive inference.diffusion_cache_threshold.")
    from mirai.core.moe.runtime.expert_feature_cache import (
        ExpertFeatureCacheError,
        ExpertFeatureCachePolicy,
    )

    try:
        expert_feature_cache_policy = ExpertFeatureCachePolicy(
            mode=inference_table.get("expert_feature_cache", "off"),
            drift_threshold=float(
                inference_table.get(
                    "expert_feature_cache_drift_threshold", 0.05
                )
            ),
            max_reuse_span=int(
                inference_table.get("expert_feature_cache_max_reuse_span", 2)
            ),
            slots=int(inference_table.get("expert_feature_cache_slots", 2)),
        )
    except ExpertFeatureCacheError as exc:
        raise ConfigError(str(exc)) from exc
    if temporal_feature_cache and expert_feature_cache_policy.enabled:
        raise ConfigError(
            "inference.temporal_expert_feature_cache requires "
            "inference.expert_feature_cache='off'."
        )
    if expert_folding_mode != "off" and expert_feature_cache_policy.enabled:
        raise ConfigError("Video warmup pruning is incompatible with expert feature caching.")
    if recovery_path and expert_feature_cache_policy.enabled:
        raise ConfigError("Expert miss recovery requires inference.expert_feature_cache='off'.")
    if expert_feature_cache_policy.enabled:
        # Branch-level reuse needs the grouped expert-execution seam: the
        # per-expert reference loop and the fused kernel both produce only a
        # combined layer output, which has no branch to cache.
        configured_kernel_backend = (
            str(
                _expect_table("memory", payload.get("memory", {})).get(
                    "moe_kernel_backend", "auto"
                )
            )
            .strip()
            .lower()
        )
        if configured_kernel_backend != "grouped":
            raise ConfigError(
                "inference.expert_feature_cache requires "
                "memory.moe_kernel_backend='grouped'; got "
                f"'{configured_kernel_backend}'."
            )
        if inference_moe_token_chunk_size > 0:
            raise ConfigError(
                "inference.moe_token_chunk_size is incompatible with "
                "inference.expert_feature_cache because branch caching owns "
                "the complete routed-slot layout."
            )
    return InferenceConfig(
        task=inference_task,
        flashinfer_dit_ops=bool(inference_table.get("flashinfer_dit_ops", False)),
        cecar_predictor_path=cecar_predictor_path,
        spec_prefetch_artifact_path=spec_prefetch_path,
        rhymeflow_keyframe_density=float(rhymeflow_density),
        rhymeflow_similarity_threshold=(None if rhymeflow_threshold is None else float(rhymeflow_threshold)),
        rhymeflow_cache_budget_gib=float(rhymeflow_cache_budget_gib),
        esea_schedule_path=esea_schedule_path,
        allot_plan_path=allot_plan_path,
        input_audio=inference_input_audio,
        preserve_input_audio=preserve_input_audio,
        reference_images=inference_table.get("reference_images", []),
        denoising_strength=denoising_strength,
        prompt_rewriter=prompt_rewriter,
        cfg_mode=cfg_mode,
        cfg_interval=list(map(float, cfg_interval)),
        uncond_reuse_stride=reuse_stride,
        diffusion_cache_threshold=float(diffusion_threshold),
        diffusion_cache_max_reuse=diffusion_max_reuse,
        diffusion_cache_stable_threshold=inference_table.get("diffusion_cache_stable_threshold", 0.0),
        diffusion_cache_stability_delta=inference_table.get("diffusion_cache_stability_delta", 0.0),
        diffusion_cache_linear_forecast=inference_table.get("diffusion_cache_linear_forecast", False),
        diffusion_cache_mode=inference_table.get("diffusion_cache_mode", "auto"),
        diffusion_cache_teacache_coefficients=inference_table.get("diffusion_cache_teacache_coefficients", (1.0, 0.0)),
        diffusion_cache_magcache_ratios=inference_table.get("diffusion_cache_magcache_ratios", ()),
        diffusion_cache_retention_steps=inference_table.get("diffusion_cache_retention_steps", 1),
        diffusion_cache_forecast_order=inference_table.get("diffusion_cache_forecast_order", 1),
        resident_first_enabled=inference_table.get("resident_first_enabled", False),
        resident_first_max_dropped_mass=inference_table.get("resident_first_max_dropped_mass", 0.0),
        resident_first_min_score_ratio=inference_table.get("resident_first_min_score_ratio", 0.0),
        picard_k2_enabled=inference_table.get("picard_k2_enabled", False),
        picard_k2_tol=inference_table.get("picard_k2_tol", 1e-3),
        picard_k2_max_iters=inference_table.get("picard_k2_max_iters", 8),
        multi_seed_layer_reuse=inference_table.get("multi_seed_layer_reuse", False),
        hybrid_relay_enabled=inference_table.get("hybrid_relay_enabled", False),
        hybrid_relay_sigma_switch=inference_table.get("hybrid_relay_sigma_switch", 0.5),
        hybrid_relay_draft_provider=inference_table.get("hybrid_relay_draft_provider", ""),
        lookahead_residual_mlp=inference_table.get("lookahead_residual_mlp", False),
        lookahead_residual_max_active_ratio=inference_table.get(
            "lookahead_residual_max_active_ratio", 0.35
        ),
        lookahead_residual_refresh_interval=inference_table.get(
            "lookahead_residual_refresh_interval", 8
        ),
        sparse_attention_mode=sparse_mode,
        hva_anchor_backend=hva_anchor_backend,
        sparse_attention_density=float(sparse_density),
        spade_mass_target=float(spade_mass),
        sparse_attention_selector=selector,
        sparse_attention_west_prior_path=west_prior,
        bsa_execution_planner=bsa_planner,
        bsa_execution_profile_path=bsa_profile,
        sparse_attention_layout=sparse_layout,
        sparse_attention_window=tuple(sparse_window),
        sparse_attention_window_1d=sparse_window_1d,
        sparse_cache_coupling=coupling_mode,
        sparse_cache_mass=float(coupling_mass),
        sparse_cache_block_size=coupling_block,
        sparse_cache_max_age=coupling_age,
        sparse_cache_drift_threshold=float(coupling_drift),
        sparse_cache_residual_decay=float(coupling_decay),
        keep_text_encoder_resident=bool(
            inference_table.get("keep_text_encoder_resident", False)
        ),
        stage_text_encoder_before_denoiser=bool(
            inference_table.get("stage_text_encoder_before_denoiser", False)
        ),
        stage_vae_after_denoiser=bool(
            inference_table.get("stage_vae_after_denoiser", False)
        ),
        text_encoder_weight_quantization=(
            inference_text_encoder_quantization
        ),
        keep_vae_resident=bool(
            inference_table.get("keep_vae_resident", False)
        ),
        vae_tiling=bool(inference_table.get("vae_tiling", False)),
        vae_tile_size=inference_vae_tile_size,
        vae_tile_stride=inference_vae_tile_stride,
        expert_feature_cache=expert_feature_cache_policy.mode,
        expert_feature_cache_drift_threshold=(
            expert_feature_cache_policy.drift_threshold
        ),
        expert_feature_cache_max_reuse_span=(
            expert_feature_cache_policy.max_reuse_span
        ),
        expert_feature_cache_slots=expert_feature_cache_policy.slots,
        temporal_expert_feature_cache=temporal_feature_cache,
        learned_expert_prefetch=learned_expert_prefetch,
        learned_expert_prefetch_predictor_path=learned_predictor_path,
        temporal_expert_feature_cache_cosine_threshold=temporal_threshold,
        temporal_expert_feature_cache_max_reuse_span=temporal_max_reuse_span,
        temporal_expert_feature_cache_capacity_gib=temporal_capacity,
        temporal_expert_cpu_max_misses=temporal_cpu_max_misses,
        temporal_expert_lookahead_layers=temporal_lookahead,
        expert_miss_surrogate_path=recovery_path,
        expert_folding_mode=expert_folding_mode,
        expert_folding_bundle_path=folding_bundle,
        moe_inference_topk=inference_moe_topk,
        moe_inference_norm_topk=inference_moe_norm_topk,
        moe_inference_topk_schedule=inference_moe_topk_schedule,
        moe_token_chunk_size=inference_moe_token_chunk_size,
        blocks_to_swap=inference_blocks_to_swap,
        block_swap_mode=inference_block_swap_mode,
        refiner_blocks_to_swap=inference_refiner_blocks_to_swap,
        refiner_block_swap_mode=inference_refiner_block_swap_mode,
    )


def _parse_model(model_table: dict[str, Any]) -> ModelConfig:
    model_params_table = _expect_table("model.params", model_table.get("params", {}))
    vsqa_cube = model_params_table.get("vsqa_cube", [1, 4, 4])
    if type(model_params_table.get("moe_routing_canaries", False)) is not bool:
        raise ConfigError("model.params.moe_routing_canaries must be a boolean.")
    if (type(model_params_table.get("vsqa_training", False)) is not bool
            or not isinstance(vsqa_cube, (list, tuple)) or len(vsqa_cube) != 3
            or any(type(value) is not int or value < 1 for value in vsqa_cube)
            or any(type(model_params_table.get(key, default)) is not int for key, default in (
                ("vsqa_quant_start_step", 0), ("vsqa_sparse_start_step", 100),
                ("vsqa_max_score_elements", 1048576)))):
        raise ConfigError("VSQA training flag, cube, stage boundaries, and score limit have invalid types.")
    model_params_allowed = {
        "variant",
        "allow_distilled_training",
        "vidu_s3_training_objective",
        "vsqa_training",
        "vsqa_cube",
        "vsqa_sparsity",
        "vsqa_quant_start_step",
        "vsqa_sparse_start_step",
        "vsqa_max_score_elements",
        "flow_shift",
        "flow_shift_mode",
        "flow_shift_base_seq_len",
        "flow_shift_max_seq_len",
        "flow_shift_max",
        "vae_chunk_size",
        "lora_dropout",
        "strict_native_assets",
        "moe_expert_backend",
        "moe_pad_backend",
        "moe_reorder_backend",
        "moe_restore_backend",
        "moe_restore_chunk_size",
        "moe_fused_qkv_linear",
        "inference_bf16_fastmath",
        "inference_routing_telemetry",
        "inference_routing_telemetry_layer_stride",
        "num_experts",
        "experts_per_token",
        "shared_experts",
        "hidden_size",
        "num_layers",
        "attention_heads",
        "latent_channels",
        "patch_size",
        "moe_routing_mode",
        "cache_aware_routing_mode",
        "cache_aware_working_set",
        "cache_aware_aux_weight",
        "cache_aware_aux_temperature",
        "moe_chain_of_experts",
        "moe_chain_router_rank",
        "moe_layer_router_policy",
        "moe_progressive_sparsification_transition_step",
        "moe_progressive_sparsification_policy",
        "moe_expert_choice_capacity_factor",
        "moe_expert_choice_capacity_schedule",
        "moe_expert_choice_timestep_capacity_schedule",
        "moe_expert_choice_timestep_capacity_span",
        "moe_expert_choice_coverage_alarm_threshold",
        "moe_zero_experts",
        "moe_copy_experts",
        "moe_constant_experts",
        "moe_lightweight_top_k",
        "moe_adjugate_experts",
        "moe_adjugate_expert_groups",
        "moe_adjugate_expert_intermediate_size",
        "moe_adjugate_expert_scale",
        "moe_router_timestep_weight",
        "moe_aux_loss_type",
        "moe_aux_loss_weight",
        "moe_router_z_loss_weight",
        "moe_router_similarity_loss_weight",
        "moe_dynamic_topk_min",
        "moe_dynamic_topk_average",
        "moe_spatiotemporal_routing_weight",
        "moe_spatiotemporal_routing_max_edges",
        "moe_bias_update_rate",
        "moe_bias_centering",
        "moe_balance_mode",
        "moe_balance_loss_disable_step",
        "moe_balance_scope",
        "moe_balance_grad_ratio_telemetry",
        "moe_balance_grad_ratio_threshold",
        "moe_phi_balance_weight",
        "moe_phi_balance_ema_rate",
        "moe_phi_balance_potential",
        "moe_router_variance_loss_weight",
        "moe_expert_orthogonality_loss_weight",
        "moe_swiglu_specialization_loss_weight",
        "moe_cross_layer_coupling_loss_weight",
        "moe_specialization_max_tokens",
        "router_fp32_master",
        "expert_subset_fraction",
        "expert_subset_pool_factor",
        "expert_subset_anneal_steps",
        "expert_subset_router_kl_weight",
        "moe_routing_health",
        "moe_routing_canaries",
        "moe_selection_margin",
        "moe_routing_agreement_evidence",
        "expert_pruning",
        "expert_pruning_criterion",
        "expert_consolidation",
        "expert_upcycling",
        "expert_upcycling_copies",
        "expert_upcycling_reinit_ratio",
        "expert_upcycling_seed",
        "expert_weight_compression",
        "flexmoe_calibration",
        "post_compression_router_repair",
        "router_repair_artifact_path",
        "expert_quantization_calibration",
        "expert_quantization_rotation",
        "router_quantization_calibration",
        "expert_factorization_calibration",
        "expert_precision_calibration",
        "expert_precision_alphaq_gamma",
        "expert_precision_router_norm_fraction",
        "expert_precision_router_norm_min_format",
        "text_encoder_path",
        "denoiser_subfolder",
        "family_params",
    }
    if "moe_boundary" in model_params_table:
        raise ConfigError(
            "Config key 'model.params.moe_boundary' was removed; it was never "
            "consumed by the trainer. Remove it from your config."
        )
    _forbid_unknown("model.params", model_params_table, model_params_allowed)
    family_params = model_params_table.get("family_params", {})
    if not isinstance(family_params, dict):
        raise ConfigError("Expected table at 'model.params.family_params'.")

    product_model_defaults = "type" not in model_table
    model_type = str(model_table.get("type", "lingbot-video")).strip().lower()
    model_path = _validate_no_control_path(
        "model.path",
        str(
            model_table.get(
                "path",
                "./models/lingbot_video" if product_model_defaults else "",
            )
        ),
    )
    provider_module = _validate_no_control_path(
        "model.provider_module", str(model_table.get("provider_module", ""))
    )
    model = ModelConfig(
        type=model_type,
        path=model_path,
        dtype=_validate_model_dtype(model_table.get("dtype", "bf16")),
        attention_backend=str(model_table.get("attention_backend", "auto")),
        hash_snapshot_contents=bool(
            model_table.get("hash_snapshot_contents", False)
        ),
        provider_module=provider_module,
        params=ModelParams(
            variant=str(
                model_params_table.get(
                    "variant",
                    "lingbot-video-moe-30b-a3b" if product_model_defaults else "",
                )
            ),
            vsqa_training=bool(model_params_table.get("vsqa_training", False)),
            vsqa_cube=list(vsqa_cube),
            vsqa_sparsity=float(model_params_table.get("vsqa_sparsity", 0.9)),
            vsqa_quant_start_step=int(model_params_table.get("vsqa_quant_start_step", 0)),
            vsqa_sparse_start_step=int(model_params_table.get("vsqa_sparse_start_step", 100)),
            vsqa_max_score_elements=int(model_params_table.get("vsqa_max_score_elements", 1048576)),
            flow_shift=float(model_params_table.get("flow_shift", 3.0)),
            flow_shift_mode=str(
                model_params_table.get("flow_shift_mode", "constant")
            ),
            flow_shift_base_seq_len=int(
                model_params_table.get("flow_shift_base_seq_len", 256)
            ),
            flow_shift_max_seq_len=int(
                model_params_table.get("flow_shift_max_seq_len", 4096)
            ),
            flow_shift_max=float(
                model_params_table.get("flow_shift_max", 12.0)
            ),
            vae_chunk_size=int(model_params_table.get("vae_chunk_size", 16)),
            lora_dropout=float(model_params_table.get("lora_dropout", 0.0)),
            strict_native_assets=bool(
                model_params_table.get("strict_native_assets", product_model_defaults)
            ),
            moe_expert_backend=str(
                model_params_table.get("moe_expert_backend", "grouped_mm")
            ),
            moe_pad_backend=str(
                model_params_table.get("moe_pad_backend", "auto")
            ),
            moe_reorder_backend=str(
                model_params_table.get("moe_reorder_backend", "sort")
            ),
            moe_restore_backend=str(
                model_params_table.get("moe_restore_backend", "chunked_scatter")
            ),
            moe_restore_chunk_size=int(
                model_params_table.get("moe_restore_chunk_size", 128)
            ),
            moe_fused_qkv_linear=bool(
                model_params_table.get("moe_fused_qkv_linear", False)
            ),
            inference_bf16_fastmath=bool(
                model_params_table.get("inference_bf16_fastmath", False)
            ),
            inference_routing_telemetry=bool(
                model_params_table.get("inference_routing_telemetry", False)
            ),
            inference_routing_telemetry_layer_stride=int(
                model_params_table.get(
                    "inference_routing_telemetry_layer_stride",
                    1,
                )
            ),
            num_experts=int(model_params_table.get("num_experts", 4)),
            experts_per_token=int(model_params_table.get("experts_per_token", 2)),
            shared_experts=int(model_params_table.get("shared_experts", 1)),
            hidden_size=int(model_params_table.get("hidden_size", 32)),
            num_layers=int(model_params_table.get("num_layers", 2)),
            attention_heads=int(model_params_table.get("attention_heads", 4)),
            latent_channels=int(model_params_table.get("latent_channels", 1)),
            patch_size=int(model_params_table.get("patch_size", 1)),
            moe_routing_mode=str(
                model_params_table.get("moe_routing_mode", "token_choice")
            ),
            cache_aware_routing_mode=str(
                model_params_table.get("cache_aware_routing_mode", "off")
            ),
            cache_aware_working_set=int(
                model_params_table.get("cache_aware_working_set", 0)
            ),
            cache_aware_aux_weight=float(
                model_params_table.get("cache_aware_aux_weight", 0.0)
            ),
            cache_aware_aux_temperature=float(
                model_params_table.get("cache_aware_aux_temperature", 0.1)
            ),
            moe_chain_of_experts=bool(
                model_params_table.get("moe_chain_of_experts", False)
            ),
            moe_chain_router_rank=int(
                model_params_table.get("moe_chain_router_rank", 0)
            ),
            moe_layer_router_policy=_parse_layer_router_policy(
                model_params_table.get("moe_layer_router_policy", [])
            ),
            moe_progressive_sparsification_transition_step=int(
                model_params_table.get(
                    "moe_progressive_sparsification_transition_step",
                    0,
                )
            ),
            moe_progressive_sparsification_policy=(
                _parse_progressive_sparsification_policy(
                    model_params_table.get(
                        "moe_progressive_sparsification_policy",
                        [],
                    )
                )
            ),
            moe_expert_choice_capacity_factor=float(
                model_params_table.get(
                    "moe_expert_choice_capacity_factor", 1.0
                )
            ),
            moe_expert_choice_capacity_schedule=(
                _parse_expert_choice_capacity_schedule(
                    model_params_table.get(
                        "moe_expert_choice_capacity_schedule", []
                    )
                )
            ),
            moe_expert_choice_timestep_capacity_schedule=str(
                model_params_table.get(
                    "moe_expert_choice_timestep_capacity_schedule",
                    "disabled",
                )
            ),
            moe_expert_choice_timestep_capacity_span=float(
                model_params_table.get(
                    "moe_expert_choice_timestep_capacity_span",
                    0.0,
                )
            ),
            moe_expert_choice_coverage_alarm_threshold=float(
                model_params_table.get(
                    "moe_expert_choice_coverage_alarm_threshold",
                    0.0,
                )
            ),
            moe_zero_experts=int(
                model_params_table.get("moe_zero_experts", 0)
            ),
            moe_copy_experts=int(
                model_params_table.get("moe_copy_experts", 0)
            ),
            moe_constant_experts=int(
                model_params_table.get("moe_constant_experts", 0)
            ),
            moe_lightweight_top_k=int(
                model_params_table.get("moe_lightweight_top_k", 0)
            ),
            moe_adjugate_experts=bool(
                model_params_table.get("moe_adjugate_experts", False)
            ),
            moe_adjugate_expert_groups=int(
                model_params_table.get("moe_adjugate_expert_groups", 0)
            ),
            moe_adjugate_expert_intermediate_size=int(
                model_params_table.get(
                    "moe_adjugate_expert_intermediate_size",
                    128,
                )
            ),
            moe_adjugate_expert_scale=float(
                model_params_table.get("moe_adjugate_expert_scale", 0.05)
            ),
            moe_router_timestep_weight=float(
                model_params_table.get("moe_router_timestep_weight", 0.0)
            ),
            moe_aux_loss_type=str(
                model_params_table.get("moe_aux_loss_type", "model_native")
            ),
            moe_aux_loss_weight=float(
                model_params_table.get("moe_aux_loss_weight", 0.01)
            ),
            moe_router_z_loss_weight=float(
                model_params_table.get("moe_router_z_loss_weight", 0.0)
            ),
            moe_router_similarity_loss_weight=float(
                model_params_table.get("moe_router_similarity_loss_weight", 0.0)
            ),
            moe_dynamic_topk_min=int(
                model_params_table.get("moe_dynamic_topk_min", 0)
            ),
            moe_dynamic_topk_average=float(
                model_params_table.get("moe_dynamic_topk_average", 0.0)
            ),
            moe_spatiotemporal_routing_weight=float(
                model_params_table.get(
                    "moe_spatiotemporal_routing_weight", 0.0
                )
            ),
            moe_spatiotemporal_routing_max_edges=int(
                model_params_table.get(
                    "moe_spatiotemporal_routing_max_edges", 4096
                )
            ),
            moe_bias_update_rate=float(
                model_params_table.get("moe_bias_update_rate", 0.0)
            ),
            moe_bias_centering=bool(
                model_params_table.get("moe_bias_centering", True)
            ),
            moe_balance_mode=str(
                model_params_table.get("moe_balance_mode", "aux_loss")
            ),
            moe_balance_loss_disable_step=int(
                model_params_table.get("moe_balance_loss_disable_step", 0)
            ),
            moe_balance_scope=str(
                model_params_table.get("moe_balance_scope", "microbatch")
            ),
            moe_balance_grad_ratio_telemetry=bool(
                model_params_table.get(
                    "moe_balance_grad_ratio_telemetry", False
                )
            ),
            moe_balance_grad_ratio_threshold=float(
                model_params_table.get(
                    "moe_balance_grad_ratio_threshold", 0.1
                )
            ),
            moe_phi_balance_weight=float(
                model_params_table.get("moe_phi_balance_weight", 0.0)
            ),
            moe_phi_balance_ema_rate=float(
                model_params_table.get("moe_phi_balance_ema_rate", 0.01)
            ),
            moe_phi_balance_potential=str(
                model_params_table.get(
                    "moe_phi_balance_potential", "negative_entropy"
                )
            ),
            moe_router_variance_loss_weight=float(
                model_params_table.get("moe_router_variance_loss_weight", 0.0)
            ),
            moe_expert_orthogonality_loss_weight=float(
                model_params_table.get(
                    "moe_expert_orthogonality_loss_weight", 0.0
                )
            ),
            moe_swiglu_specialization_loss_weight=float(
                model_params_table.get(
                    "moe_swiglu_specialization_loss_weight", 0.0
                )
            ),
            moe_cross_layer_coupling_loss_weight=float(
                model_params_table.get(
                    "moe_cross_layer_coupling_loss_weight", 0.0
                )
            ),
            moe_specialization_max_tokens=int(
                model_params_table.get("moe_specialization_max_tokens", 256)
            ),
            router_fp32_master=bool(
                model_params_table.get("router_fp32_master", False)
            ),
            expert_subset_fraction=float(
                model_params_table.get("expert_subset_fraction", 1.0)
            ),
            expert_subset_pool_factor=float(
                model_params_table.get("expert_subset_pool_factor", 2.0)
            ),
            expert_subset_anneal_steps=int(
                model_params_table.get("expert_subset_anneal_steps", 0)
            ),
            expert_subset_router_kl_weight=float(
                model_params_table.get("expert_subset_router_kl_weight", 0.0)
            ),
            moe_routing_health=bool(
                model_params_table.get("moe_routing_health", False)
            ),
            moe_routing_canaries=model_params_table.get("moe_routing_canaries", False),
            moe_selection_margin=bool(
                model_params_table.get("moe_selection_margin", False)
            ),
            moe_routing_agreement_evidence=str(
                model_params_table.get(
                    "moe_routing_agreement_evidence",
                    "off",
                )
            ),
            expert_pruning=str(
                model_params_table.get("expert_pruning", "off")
            ),
            expert_pruning_criterion=str(
                model_params_table.get(
                    "expert_pruning_criterion",
                    "frequency",
                )
            ),
            expert_consolidation=str(
                model_params_table.get("expert_consolidation", "off")
            ),
            expert_upcycling=str(
                model_params_table.get("expert_upcycling", "off")
            ),
            expert_upcycling_copies=int(
                model_params_table.get("expert_upcycling_copies", 0)
            ),
            expert_upcycling_reinit_ratio=float(
                model_params_table.get(
                    "expert_upcycling_reinit_ratio", 0.5
                )
            ),
            expert_upcycling_seed=int(
                model_params_table.get("expert_upcycling_seed", 42)
            ),
            expert_weight_compression=str(
                model_params_table.get("expert_weight_compression", "off")
            ),
            flexmoe_calibration=str(
                model_params_table.get("flexmoe_calibration", "off")
            ),
            post_compression_router_repair=str(
                model_params_table.get(
                    "post_compression_router_repair",
                    "off",
                )
            ),
            router_repair_artifact_path=_validate_no_control_path(
                "model.params.router_repair_artifact_path",
                str(model_params_table.get("router_repair_artifact_path", "")),
            ),
            expert_quantization_calibration=str(
                model_params_table.get("expert_quantization_calibration", "off")
            ),
            expert_quantization_rotation=str(
                model_params_table.get("expert_quantization_rotation", "off")
            ),
            router_quantization_calibration=str(
                model_params_table.get(
                    "router_quantization_calibration",
                    "off",
                )
            ),
            expert_factorization_calibration=str(
                model_params_table.get(
                    "expert_factorization_calibration",
                    "off",
                )
            ),
            expert_precision_calibration=str(
                model_params_table.get(
                    "expert_precision_calibration",
                    "off",
                )
            ),
            expert_precision_alphaq_gamma=float(
                model_params_table.get("expert_precision_alphaq_gamma", 0.0)
            ),
            expert_precision_router_norm_fraction=float(
                model_params_table.get(
                    "expert_precision_router_norm_fraction", 0.0
                )
            ),
            expert_precision_router_norm_min_format=str(
                model_params_table.get(
                    "expert_precision_router_norm_min_format", ""
                )
            ),
            text_encoder_path=str(model_params_table.get("text_encoder_path", "")),
            denoiser_subfolder=str(model_params_table.get("denoiser_subfolder", "transformer")),
            allow_distilled_training=model_params_table.get("allow_distilled_training", False),
            vidu_s3_training_objective=model_params_table.get(
                "vidu_s3_training_objective", "euler_2step"
            ),
            family_params=dict(family_params),
        ),
    )
    _validate_model_routing(model)
    _validate_layer_routing(model.params)
    _validate_expert_capacity(model.params)
    _validate_expert_weights(model.params)
    return model


def _validate_model_routing(model: ModelConfig) -> None:
    _mp = model.params
    if (len(_mp.vsqa_cube) != 3 or any(type(x) is not int or x < 1 for x in _mp.vsqa_cube)
            or not math.isfinite(_mp.vsqa_sparsity) or not 0 < _mp.vsqa_sparsity < 1
            or not 0 <= _mp.vsqa_quant_start_step <= _mp.vsqa_sparse_start_step
            or _mp.vsqa_max_score_elements < 1):
        raise ConfigError("Invalid VSQA cube, sparsity, stage boundaries, or score element limit.")
    _runtime_choices = {
        "moe_expert_backend": {
            "grouped_mm",
            "loop",
            "sglang_triton",
            "sglang_triton_fp8",
        },
        "moe_pad_backend": {"auto", "loop", "vectorized"},
        "moe_reorder_backend": {"sort", "triton_pack"},
        "moe_restore_backend": {
            "scatter",
            "chunked_scatter",
            "weighted_scatter",
            "index_add",
            "triton",
        },
    }
    for _name, _choices in _runtime_choices.items():
        _value = str(getattr(_mp, _name)).strip().lower()
        if _value not in _choices:
            raise ConfigError(
                f"model.params.{_name} must be one of: "
                + ", ".join(sorted(_choices))
                + "."
            )
        setattr(_mp, _name, _value)
    if int(_mp.moe_restore_chunk_size) <= 0:
        raise ConfigError("model.params.moe_restore_chunk_size must be > 0.")
    if int(_mp.inference_routing_telemetry_layer_stride) <= 0:
        raise ConfigError(
            "model.params.inference_routing_telemetry_layer_stride must be > 0."
        )
    if not math.isfinite(float(_mp.flow_shift)) or float(_mp.flow_shift) <= 0.0:
        raise ConfigError("model.params.flow_shift must be finite and > 0.")
    _flow_shift_mode = str(_mp.flow_shift_mode).strip().lower()
    if _flow_shift_mode not in {"constant", "dynamic"}:
        raise ConfigError(
            "model.params.flow_shift_mode must be 'constant' or 'dynamic'."
        )
    if int(_mp.flow_shift_base_seq_len) <= 0:
        raise ConfigError(
            "model.params.flow_shift_base_seq_len must be > 0."
        )
    if int(_mp.flow_shift_max_seq_len) < int(_mp.flow_shift_base_seq_len):
        raise ConfigError(
            "model.params.flow_shift_max_seq_len must be >= "
            "flow_shift_base_seq_len."
        )
    if (
        not math.isfinite(float(_mp.flow_shift_max))
        or float(_mp.flow_shift_max) <= 0.0
    ):
        raise ConfigError(
            "model.params.flow_shift_max must be finite and > 0."
        )
    if _flow_shift_mode == "dynamic":
        _expected_flow_shift_max = float(_mp.flow_shift) * math.sqrt(
            float(_mp.flow_shift_max_seq_len)
            / float(_mp.flow_shift_base_seq_len)
        )
        if not math.isclose(
            float(_mp.flow_shift_max),
            _expected_flow_shift_max,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ConfigError(
                "model.params.flow_shift_max must equal flow_shift * "
                "sqrt(flow_shift_max_seq_len / flow_shift_base_seq_len) "
                "when flow_shift_mode='dynamic'."
            )
    if str(_mp.moe_routing_mode).strip().lower() not in {
        "token_choice",
        "expert_choice",
    }:
        raise ConfigError(
            "model.params.moe_routing_mode must be 'token_choice' or "
            "'expert_choice'."
        )
    _cache_aware_mode = str(_mp.cache_aware_routing_mode).strip().lower()
    if _cache_aware_mode not in {"off", "maskcoft", "joint_aux", "joint_spatiotemporal"}:
        raise ConfigError("model.params.cache_aware_routing_mode must be 'off', 'maskcoft', "
                          "'joint_aux' or 'joint_spatiotemporal'.")
    if (not math.isfinite(float(_mp.cache_aware_aux_temperature))
            or float(_mp.cache_aware_aux_temperature) <= 0
            or not math.isfinite(float(_mp.cache_aware_aux_weight))
            or float(_mp.cache_aware_aux_weight) < 0):
        raise ConfigError("Cache-aware auxiliary weight and temperature are invalid.")
    if ((_cache_aware_mode in {"joint_aux", "joint_spatiotemporal"})
            != (float(_mp.cache_aware_aux_weight) > 0)):
        raise ConfigError("cache_aware_aux_weight must be positive only for joint auxiliary training.")
    if _cache_aware_mode == "off" and int(_mp.cache_aware_working_set) != 0:
        raise ConfigError("cache_aware_working_set must be zero when cache-aware routing is off.")
    if _cache_aware_mode in {"maskcoft", "joint_aux", "joint_spatiotemporal"}:
        if model.type not in {"lingbot-video", "lingbot_video"}:
            raise ConfigError("Cache-aware training currently requires the LingBot-Video provider.")
        if int(_mp.cache_aware_working_set) < 1:
            raise ConfigError("Cache-aware training requires a positive cache_aware_working_set.")
        if (str(_mp.moe_routing_mode).strip().lower() != "token_choice"
                or bool(_mp.moe_chain_of_experts)
                or int(_mp.moe_lightweight_top_k) != 0
                or int(_mp.moe_dynamic_topk_min) != 0
                or float(_mp.expert_subset_fraction) != 1.0
                or str(_mp.moe_balance_mode).strip().lower() != "off"):
            raise ConfigError("Cache-aware training requires token-choice routing, balance off, and no competing route policy.")
        if (_cache_aware_mode in {"joint_aux", "joint_spatiotemporal"}
                and (int(_mp.moe_progressive_sparsification_transition_step) != 0
                     or bool(_mp.moe_progressive_sparsification_policy))):
            raise ConfigError("Joint auxiliary training cannot change native top-k.")
    if bool(_mp.moe_chain_of_experts):
        if str(_mp.moe_routing_mode).strip().lower() != "token_choice":
            raise ConfigError(
                "model.params.moe_chain_of_experts requires "
                "moe_routing_mode='token_choice'."
            )
        if int(_mp.moe_chain_router_rank) < 1:
            raise ConfigError(
                "model.params.moe_chain_router_rank must be > 0 when CoE "
                "is enabled."
            )
        if (
            int(_mp.moe_zero_experts)
            + int(_mp.moe_copy_experts)
            + int(_mp.moe_constant_experts)
            > 0
        ):
            raise ConfigError(
                "Chain-of-Experts cannot compose with lightweight "
                "experts."
            )
        if float(_mp.moe_spatiotemporal_routing_weight) != 0.0:
            raise ConfigError(
                "Chain-of-Experts cannot compose with the "
                "single-pass spatiotemporal routing objective."
            )
    elif int(_mp.moe_chain_router_rank) != 0:
        raise ConfigError(
            "model.params.moe_chain_router_rank must be 0 while "
            "moe_chain_of_experts=false."
        )


def _validate_layer_routing(_mp: ModelParams) -> None:
    _layer_router_bands: list[dict[str, Any]] = []
    for _index, _band in enumerate(_mp.moe_layer_router_policy):
        _path = f"model.params.moe_layer_router_policy[{_index}]"
        if "first_layer" not in _band or "end_layer" not in _band:
            raise ConfigError(f"{_path} requires first_layer and end_layer.")
        if not any(
            key in _band
            for key in ("top_k", "subset_fraction", "z_loss_weight")
        ):
            raise ConfigError(f"{_path} requires at least one router override.")
        try:
            _first_layer = int(_band["first_layer"])
            _end_layer = int(_band["end_layer"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{_path} layer boundaries must be integers."
            ) from exc
        if not 0 <= _first_layer < _end_layer <= int(_mp.num_layers):
            raise ConfigError(
                f"{_path} requires 0 <= first_layer < end_layer <= num_layers."
            )
        _normalized_band = dict(_band)
        _normalized_band["first_layer"] = _first_layer
        _normalized_band["end_layer"] = _end_layer
        if "top_k" in _band:
            try:
                _top_k = int(_band["top_k"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{_path}.top_k must be an integer.") from exc
            if not 1 <= _top_k <= int(_mp.num_experts):
                raise ConfigError(
                    f"{_path}.top_k must be in [1, num_experts]."
                )
            if str(_mp.moe_routing_mode).strip().lower() != "token_choice":
                raise ConfigError(
                    f"{_path}.top_k requires moe_routing_mode='token_choice'."
                )
            if (
                int(_mp.moe_zero_experts)
                + int(_mp.moe_copy_experts)
                + int(_mp.moe_constant_experts)
                > 0
            ):
                raise ConfigError(
                    f"{_path}.top_k cannot compose with lightweight experts; "
                    "use moe_lightweight_top_k for that topology."
                )
            if float(_mp.moe_cross_layer_coupling_loss_weight) > 0.0:
                raise ConfigError(
                    f"{_path}.top_k cannot compose with fixed-width "
                    "cross-layer coupling."
                )
            _normalized_band["top_k"] = _top_k
        if "subset_fraction" in _band:
            try:
                _subset_fraction = float(_band["subset_fraction"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"{_path}.subset_fraction must be numeric."
                ) from exc
            if not math.isfinite(_subset_fraction) or not (
                0.0 < _subset_fraction <= 1.0
            ):
                raise ConfigError(
                    f"{_path}.subset_fraction must be finite and in (0, 1]."
                )
            if str(_mp.moe_routing_mode).strip().lower() != "token_choice":
                raise ConfigError(
                    f"{_path}.subset_fraction requires "
                    "moe_routing_mode='token_choice'."
                )
            _normalized_band["subset_fraction"] = _subset_fraction
        if "z_loss_weight" in _band:
            try:
                _z_weight = float(_band["z_loss_weight"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"{_path}.z_loss_weight must be numeric."
                ) from exc
            if not math.isfinite(_z_weight) or _z_weight < 0.0:
                raise ConfigError(
                    f"{_path}.z_loss_weight must be finite and >= 0."
                )
            _normalized_band["z_loss_weight"] = _z_weight
        _resolved_top_k = int(
            _normalized_band.get("top_k", _mp.experts_per_token)
        )
        _resolved_subset = float(
            _normalized_band.get(
                "subset_fraction",
                _mp.expert_subset_fraction,
            )
        )
        if math.ceil(_resolved_subset * int(_mp.num_experts)) < _resolved_top_k:
            raise ConfigError(
                f"{_path} resolves to fewer subset experts than top_k."
            )
        if _resolved_top_k < 2 and (
            float(_mp.moe_expert_orthogonality_loss_weight) > 0.0
            or float(_mp.moe_swiglu_specialization_loss_weight) > 0.0
        ):
            raise ConfigError(
                f"{_path}.top_k must be >= 2 when co-activated expert "
                "specialization objectives are enabled."
            )
        _layer_router_bands.append(_normalized_band)
    _layer_router_bands.sort(
        key=lambda band: (int(band["first_layer"]), int(band["end_layer"]))
    )
    for _left, _right in zip(
        _layer_router_bands,
        _layer_router_bands[1:],
        strict=False,
    ):
        if int(_right["first_layer"]) < int(_left["end_layer"]):
            raise ConfigError(
                "model.params.moe_layer_router_policy bands must not overlap."
            )
    _mp.moe_layer_router_policy = _layer_router_bands
    _progressive_transition = int(
        _mp.moe_progressive_sparsification_transition_step
    )
    _progressive_raw = list(_mp.moe_progressive_sparsification_policy)
    if (_progressive_transition == 0) != (not _progressive_raw):
        raise ConfigError(
            "model.params progressive sparsification requires both a "
            "positive transition step and a non-empty policy."
        )
    if _progressive_transition < 0:
        raise ConfigError(
            "model.params.moe_progressive_sparsification_transition_step "
            "must be >= 0."
        )
    _progressive_bands: list[dict[str, int]] = []
    if _progressive_raw:
        _progressive_static_topology = (
            str(_mp.variant).strip().lower() in {"scratch", "tiny-video"}
        )
        if str(_mp.moe_routing_mode).strip().lower() != "token_choice":
            raise ConfigError(
                "Progressive sparsification requires "
                "model.params.moe_routing_mode='token_choice'."
            )
        if int(_mp.moe_dynamic_topk_min) > 0:
            raise ConfigError(
                "Progressive sparsification cannot compose with "
                "moe_dynamic_topk_min."
            )
        if (
            int(_mp.moe_zero_experts)
            + int(_mp.moe_copy_experts)
            + int(_mp.moe_constant_experts)
            > 0
        ):
            raise ConfigError(
                "Progressive sparsification cannot compose with lightweight "
                "experts."
            )
        if float(_mp.moe_cross_layer_coupling_loss_weight) > 0.0:
            raise ConfigError(
                "Progressive sparsification cannot compose with fixed-width "
                "cross-layer coupling."
            )

        def _target_router_settings(
            layer_index: int,
        ) -> tuple[int, float]:
            target_top_k = int(_mp.experts_per_token)
            subset_fraction = float(_mp.expert_subset_fraction)
            for layer_band in _layer_router_bands:
                if (
                    int(layer_band["first_layer"])
                    <= int(layer_index)
                    < int(layer_band["end_layer"])
                ):
                    target_top_k = int(
                        layer_band.get("top_k", target_top_k)
                    )
                    subset_fraction = float(
                        layer_band.get(
                            "subset_fraction",
                            subset_fraction,
                        )
                    )
                    break
            return target_top_k, subset_fraction

        for _index, _band in enumerate(_progressive_raw):
            _path = (
                "model.params.moe_progressive_sparsification_policy"
                f"[{_index}]"
            )
            if not all(
                key in _band
                for key in ("first_layer", "end_layer", "top_k")
            ):
                raise ConfigError(
                    f"{_path} requires first_layer, end_layer, and top_k."
                )
            try:
                _first_layer = int(_band["first_layer"])
                _end_layer = int(_band["end_layer"])
                _top_k = int(_band["top_k"])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"{_path} layer bounds and top_k must be integers."
                ) from exc
            if not 0 <= _first_layer < _end_layer:
                raise ConfigError(
                    f"{_path} requires 0 <= first_layer < end_layer."
                )
            if _top_k < 1:
                raise ConfigError(
                    f"{_path}.top_k must be positive."
                )
            if _progressive_static_topology:
                if _end_layer > int(_mp.num_layers):
                    raise ConfigError(
                        f"{_path}.end_layer must be <= num_layers."
                    )
                if _top_k > int(_mp.num_experts):
                    raise ConfigError(
                        f"{_path}.top_k must be <= num_experts."
                    )
                for _layer_index in range(_first_layer, _end_layer):
                    _target_top_k, _subset_fraction = (
                        _target_router_settings(_layer_index)
                    )
                    if _top_k <= _target_top_k:
                        raise ConfigError(
                            f"{_path}.top_k must exceed the target top_k "
                            "for every covered layer."
                        )
                    if (
                        math.ceil(
                            _subset_fraction * int(_mp.num_experts)
                        )
                        < _top_k
                    ):
                        raise ConfigError(
                            f"{_path}.top_k exceeds the resolved expert "
                            "subset."
                        )
            _progressive_bands.append(
                {
                    "first_layer": _first_layer,
                    "end_layer": _end_layer,
                    "top_k": _top_k,
                }
            )
        _progressive_bands.sort(
            key=lambda band: (
                int(band["first_layer"]),
                int(band["end_layer"]),
            )
        )
        for _left, _right in zip(
            _progressive_bands,
            _progressive_bands[1:],
            strict=False,
        ):
            if int(_right["first_layer"]) < int(_left["end_layer"]):
                raise ConfigError(
                    "model.params.moe_progressive_sparsification_policy "
                    "bands must not overlap."
                )
    _mp.moe_progressive_sparsification_policy = _progressive_bands


def _validate_expert_capacity(_mp: ModelParams) -> None:
    if float(_mp.moe_expert_choice_capacity_factor) <= 0.0:
        raise ConfigError(
            "model.params.moe_expert_choice_capacity_factor must be > 0."
        )
    _timestep_capacity_schedule = str(
        _mp.moe_expert_choice_timestep_capacity_schedule
    ).strip().lower()
    if _timestep_capacity_schedule not in {"disabled", "linear_reverse"}:
        raise ConfigError(
            "model.params.moe_expert_choice_timestep_capacity_schedule "
            "must be 'disabled' or 'linear_reverse'."
        )
    _timestep_capacity_span = float(
        _mp.moe_expert_choice_timestep_capacity_span
    )
    if (
        not math.isfinite(_timestep_capacity_span)
        or _timestep_capacity_span < 0.0
    ):
        raise ConfigError(
            "model.params.moe_expert_choice_timestep_capacity_span "
            "must be finite and >= 0."
        )
    if (
        _timestep_capacity_schedule == "disabled"
        and _timestep_capacity_span != 0.0
    ):
        raise ConfigError(
            "model.params.moe_expert_choice_timestep_capacity_span must be "
            "0 when timestep capacity scheduling is disabled."
        )
    if (
        _timestep_capacity_schedule != "disabled"
        and _timestep_capacity_span <= 0.0
    ):
        raise ConfigError(
            "Enabled Expert-Choice timestep capacity scheduling requires "
            "model.params.moe_expert_choice_timestep_capacity_span > 0."
        )
    if (
        _timestep_capacity_schedule != "disabled"
        and str(_mp.moe_routing_mode).strip().lower() != "expert_choice"
    ):
        raise ConfigError(
            "model.params.moe_expert_choice_timestep_capacity_schedule "
            "requires moe_routing_mode='expert_choice'."
        )
    if not (
        0.0
        <= float(_mp.moe_expert_choice_coverage_alarm_threshold)
        <= 1.0
    ):
        raise ConfigError(
            "model.params.moe_expert_choice_coverage_alarm_threshold "
            "must be in [0, 1]."
        )
    if (
        float(_mp.moe_expert_choice_coverage_alarm_threshold) > 0.0
        and str(_mp.moe_routing_mode).strip().lower() != "expert_choice"
    ):
        raise ConfigError(
            "model.params.moe_expert_choice_coverage_alarm_threshold "
            "requires moe_routing_mode='expert_choice'."
        )
    _lightweight_counts = {
        "moe_zero_experts": int(_mp.moe_zero_experts),
        "moe_copy_experts": int(_mp.moe_copy_experts),
        "moe_constant_experts": int(_mp.moe_constant_experts),
    }
    for _name, _count in _lightweight_counts.items():
        if _count < 0:
            raise ConfigError(f"model.params.{_name} must be >= 0.")
    _lightweight_total = sum(_lightweight_counts.values())
    if _lightweight_total == 0 and int(_mp.moe_lightweight_top_k) != 0:
        raise ConfigError(
            "model.params.moe_lightweight_top_k must be 0 when "
            "all lightweight expert counts are disabled."
        )
    if _lightweight_total > 0:
        if not (
            1
            <= int(_mp.moe_lightweight_top_k)
            <= int(_mp.num_experts) + _lightweight_total
        ):
            raise ConfigError(
                "model.params.moe_lightweight_top_k must be in "
                "[1, num_experts + all lightweight experts]."
            )
        if str(_mp.moe_routing_mode).strip().lower() != "token_choice":
            raise ConfigError(
                "Lightweight experts require "
                "model.params.moe_routing_mode='token_choice'."
            )
    _adjugate_groups = int(_mp.moe_adjugate_expert_groups)
    _adjugate_intermediate = int(
        _mp.moe_adjugate_expert_intermediate_size
    )
    _adjugate_scale = float(_mp.moe_adjugate_expert_scale)
    if _adjugate_groups < 0:
        raise ConfigError(
            "model.params.moe_adjugate_expert_groups must be >= 0."
        )
    if _adjugate_intermediate <= 0:
        raise ConfigError(
            "model.params.moe_adjugate_expert_intermediate_size must be > 0."
        )
    if not math.isfinite(_adjugate_scale) or _adjugate_scale <= 0.0:
        raise ConfigError(
            "model.params.moe_adjugate_expert_scale must be finite and > 0."
        )
    if bool(_mp.moe_adjugate_experts):
        if _adjugate_groups <= 0:
            raise ConfigError(
                "model.params.moe_adjugate_expert_groups must be > 0 "
                "when grouped adjugate experts are enabled."
            )
        if str(_mp.variant).strip().lower() in {"scratch", "tiny-video"}:
            _adjugate_num_experts = int(_mp.num_experts)
            if (
                _adjugate_groups > _adjugate_num_experts
                or _adjugate_num_experts % _adjugate_groups != 0
            ):
                raise ConfigError(
                    "model.params.moe_adjugate_expert_groups must divide "
                    "model.params.num_experts."
                )
            _adjugate_max_scale = (
                float(_adjugate_groups) / float(_adjugate_num_experts)
            )
            if _adjugate_scale > _adjugate_max_scale:
                raise ConfigError(
                    "model.params.moe_adjugate_expert_scale must be <= "
                    "moe_adjugate_expert_groups / num_experts "
                    f"({_adjugate_max_scale:g})."
                )
    if float(_mp.moe_router_timestep_weight) < 0.0:
        raise ConfigError(
            "model.params.moe_router_timestep_weight must be >= 0."
        )
    if (
        float(_mp.moe_router_timestep_weight) > 0.0
        and str(_mp.moe_routing_mode).strip().lower() != "expert_choice"
    ):
        raise ConfigError(
            "model.params.moe_router_timestep_weight requires "
            "moe_routing_mode='expert_choice'."
        )
    _balance_grad_ratio_threshold = float(
        _mp.moe_balance_grad_ratio_threshold
    )
    if int(_mp.moe_balance_loss_disable_step) < 0:
        raise ConfigError(
            "model.params.moe_balance_loss_disable_step must be >= 0."
        )
    if (
        not math.isfinite(_balance_grad_ratio_threshold)
        or _balance_grad_ratio_threshold <= 0.0
    ):
        raise ConfigError(
            "model.params.moe_balance_grad_ratio_threshold must be "
            "finite and > 0."
        )
    for index, band in enumerate(_mp.moe_expert_choice_capacity_schedule):
        missing = {
            "start_step",
            "first_layer",
            "end_layer",
            "capacity_factor",
        } - set(band)
        if missing:
            raise ConfigError(
                "model.params.moe_expert_choice_capacity_schedule"
                f"[{index}] is missing {sorted(missing)}."
            )
        start_step = int(band["start_step"])
        end_step = int(band.get("end_step", -1))
        first_layer = int(band["first_layer"])
        end_layer = int(band["end_layer"])
        if start_step < 0 or (end_step != -1 and end_step <= start_step):
            raise ConfigError(
                "Expert-Choice capacity schedule requires start_step >= 0 "
                "and end_step=-1 or end_step > start_step."
            )
        if first_layer < 0 or end_layer <= first_layer:
            raise ConfigError(
                "Expert-Choice capacity schedule requires "
                "0 <= first_layer < end_layer."
            )
        if float(band["capacity_factor"]) <= 0.0:
            raise ConfigError(
                "Expert-Choice capacity schedule capacity_factor must be > 0."
            )
    schedule = _mp.moe_expert_choice_capacity_schedule
    for left_index, left in enumerate(schedule):
        for right in schedule[left_index + 1 :]:
            left_step_end = math.inf if int(left.get("end_step", -1)) < 0 else int(
                left["end_step"]
            )
            right_step_end = (
                math.inf
                if int(right.get("end_step", -1)) < 0
                else int(right["end_step"])
            )
            steps_overlap = (
                int(left["start_step"]) < right_step_end
                and int(right["start_step"]) < left_step_end
            )
            layers_overlap = (
                int(left["first_layer"]) < int(right["end_layer"])
                and int(right["first_layer"]) < int(left["end_layer"])
            )
            if steps_overlap and layers_overlap:
                raise ConfigError(
                    "Expert-Choice capacity schedule bands must not overlap "
                    "in both step and layer ranges."
                )
    layer_boundaries = sorted(
        {
            int(boundary)
            for band in schedule
            for boundary in (band["first_layer"], band["end_layer"])
        }
    )
    for layer_index in layer_boundaries[:-1]:
        step_boundaries = {0}
        for band in schedule:
            if not (
                int(band["first_layer"])
                <= layer_index
                < int(band["end_layer"])
            ):
                continue
            step_boundaries.add(int(band["start_step"]))
            if int(band.get("end_step", -1)) >= 0:
                step_boundaries.add(int(band["end_step"]))
        previous_factor: float | None = None
        for step in sorted(step_boundaries):
            factor = float(_mp.moe_expert_choice_capacity_factor)
            for band in schedule:
                end_step = int(band.get("end_step", -1))
                if (
                    int(band["start_step"]) <= step
                    and (end_step < 0 or step < end_step)
                    and int(band["first_layer"])
                    <= layer_index
                    < int(band["end_layer"])
                ):
                    factor = float(band["capacity_factor"])
                    break
            if previous_factor is not None and factor > previous_factor:
                raise ConfigError(
                    "Expert-Choice capacity schedule must resolve to a "
                    "monotone non-increasing capacity for every covered "
                    "layer, including fallback transitions."
                )
            previous_factor = factor


def _validate_expert_weights(_mp: ModelParams) -> None:
    if not (0.0 < float(_mp.expert_subset_fraction) <= 1.0):
        raise ConfigError(
            "model.params.expert_subset_fraction must be in (0, 1]."
        )
    if float(_mp.expert_subset_pool_factor) < 1.0:
        raise ConfigError(
            "model.params.expert_subset_pool_factor must be >= 1."
        )
    if int(_mp.expert_subset_anneal_steps) < 0:
        raise ConfigError(
            "model.params.expert_subset_anneal_steps must be >= 0."
        )
    if float(_mp.expert_subset_router_kl_weight) < 0.0:
        raise ConfigError(
            "model.params.expert_subset_router_kl_weight must be >= 0."
        )
    if str(_mp.moe_routing_agreement_evidence).strip().lower() not in {
        "off",
        "report",
    }:
        raise ConfigError(
            "model.params.moe_routing_agreement_evidence must be 'off' "
            "(default) or 'report'."
        )
    if str(_mp.expert_pruning).strip().lower() not in {"off", "prune"}:
        raise ConfigError(
            "model.params.expert_pruning must be 'off' (default) or 'prune'."
        )
    if str(_mp.expert_pruning_criterion).strip().lower() not in {
        "frequency",
        "reap",
        "man",
        "msan",
        "aimer",
        "diet",
    }:
        raise ConfigError(
            "model.params.expert_pruning_criterion must be frequency, "
            "reap, man, msan, aimer, or diet."
        )
    if str(_mp.expert_consolidation).strip().lower() not in {
        "off",
        "prototype",
        "hierarchical_output",
    }:
        raise ConfigError(
            "model.params.expert_consolidation must be 'off' (default), "
            "'prototype', or 'hierarchical_output'."
        )
    if str(_mp.expert_upcycling).strip().lower() not in {"off", "drop"}:
        raise ConfigError(
            "model.params.expert_upcycling must be 'off' (default) or 'drop'."
        )
    if int(_mp.expert_upcycling_copies) < 0:
        raise ConfigError(
            "model.params.expert_upcycling_copies must be >= 0."
        )
    if not (
        math.isfinite(float(_mp.expert_upcycling_reinit_ratio))
        and 0.0 < float(_mp.expert_upcycling_reinit_ratio) <= 1.0
    ):
        raise ConfigError(
            "model.params.expert_upcycling_reinit_ratio must be finite and "
            "in (0, 1]."
        )
    if int(_mp.expert_upcycling_seed) < 0:
        raise ConfigError("model.params.expert_upcycling_seed must be >= 0.")
    if (
        str(_mp.expert_upcycling).strip().lower() == "drop"
        and int(_mp.expert_upcycling_copies) < 1
    ):
        raise ConfigError(
            "expert_upcycling='drop' requires expert_upcycling_copies >= 1."
        )
    if (
        str(_mp.expert_upcycling).strip().lower() == "off"
        and int(_mp.expert_upcycling_copies) != 0
    ):
        raise ConfigError(
            "expert_upcycling_copies must be 0 while expert_upcycling='off'."
        )
    if str(_mp.expert_weight_compression).strip().lower() not in {
        "off",
        "flexmoe_nested",
        "mixture_basis",
        "shared_basis",
        "expert_svd",
        "shq_prism",
        "stun_sparse24",
        "paged_bitplane",
    }:
        raise ConfigError(
            "model.params.expert_weight_compression must be 'off' (default) "
            "'flexmoe_nested', 'mixture_basis', 'shared_basis', or "
            "'expert_svd', 'shq_prism', 'stun_sparse24', or 'paged_bitplane'."
        )
    if str(_mp.flexmoe_calibration).strip().lower() not in {
        "off",
        "nested",
    }:
        raise ConfigError(
            "model.params.flexmoe_calibration must be 'off' (default) or "
            "'nested'."
        )
    if (
        str(_mp.flexmoe_calibration).strip().lower() == "nested"
        and str(_mp.expert_weight_compression).strip().lower() != "off"
    ):
        raise ConfigError(
            "flexmoe_calibration='nested' requires the complete source with "
            "expert_weight_compression='off'."
        )
    if (
        str(_mp.flexmoe_calibration).strip().lower() == "nested"
        and str(_mp.moe_routing_mode).strip().lower() != "token_choice"
    ):
        raise ConfigError(
            "flexmoe_calibration='nested' requires "
            "moe_routing_mode='token_choice'."
        )
    if str(_mp.post_compression_router_repair).strip().lower() not in {
        "off",
        "router_kd",
        "router_task",
    }:
        raise ConfigError(
            "model.params.post_compression_router_repair must be 'off' "
            "(default), 'router_kd', or 'router_task'."
        )
    if (
        str(_mp.router_repair_artifact_path).strip()
        and str(_mp.post_compression_router_repair).strip().lower()
        not in {"router_kd", "router_task"}
    ):
        raise ConfigError(
            "model.params.router_repair_artifact_path requires "
            "post_compression_router_repair='router_kd' or 'router_task'."
        )
    if str(_mp.expert_quantization_calibration).strip().lower() not in {
        "off",
        "affinity",
    }:
        raise ConfigError(
            "model.params.expert_quantization_calibration must be 'off' "
            "(default) or 'affinity'."
        )
    if str(_mp.expert_quantization_rotation).strip().lower() not in {
        "off",
        "hadamard",
        "learned",
    }:
        raise ConfigError(
            "model.params.expert_quantization_rotation must be 'off' "
            "(default), 'hadamard', or 'learned'."
        )
    if str(_mp.router_quantization_calibration).strip().lower() not in {
        "off",
        "eaquant",
    }:
        raise ConfigError(
            "model.params.router_quantization_calibration must be 'off' "
            "(default) or 'eaquant'."
        )
    if str(_mp.expert_factorization_calibration).strip().lower() not in {
        "off",
        "whitened",
    }:
        raise ConfigError(
            "model.params.expert_factorization_calibration must be 'off' "
            "(default) or 'whitened'."
        )
    if str(_mp.expert_precision_calibration).strip().lower() not in {
        "off",
        "imatrix",
        "alphaq",
        "contrast",
    }:
        raise ConfigError(
            "model.params.expert_precision_calibration must be 'off' "
            "(default), 'imatrix', 'alphaq', or 'contrast'."
        )
    if not math.isfinite(float(_mp.expert_precision_alphaq_gamma)) or float(
        _mp.expert_precision_alphaq_gamma
    ) < 0.0:
        raise ConfigError(
            "model.params.expert_precision_alphaq_gamma must be finite and "
            "non-negative."
        )
    _router_norm_fraction = float(
        _mp.expert_precision_router_norm_fraction
    )
    _router_norm_format = str(
        _mp.expert_precision_router_norm_min_format
    ).strip().lower()
    if not 0.0 <= _router_norm_fraction <= 1.0:
        raise ConfigError(
            "model.params.expert_precision_router_norm_fraction must be "
            "between 0 and 1."
        )
    if (_router_norm_fraction > 0.0) != bool(_router_norm_format):
        raise ConfigError(
            "Router-norm expert precision requires both a positive protected "
            "fraction and expert_precision_router_norm_min_format."
        )
    if _router_norm_format and _router_norm_format not in {
        "bf16",
        "fp8",
        "int8",
        "nf4",
        "gguf_iq4",
        "gguf_iq3",
        "gguf_iq2",
        "gguf_iq1",
        "mxfp8_e4m3",
        "mxfp4",
        "nvfp4",
    }:
        raise ConfigError(
            "model.params.expert_precision_router_norm_min_format is unsupported."
        )
    if (
        _router_norm_fraction > 0.0
        and str(_mp.expert_precision_calibration).strip().lower()
        not in {"imatrix", "alphaq"}
    ):
        raise ConfigError(
            "Router-norm expert precision requires "
            "model.params.expert_precision_calibration='imatrix' or 'alphaq'."
        )
    if (
        str(_mp.expert_factorization_calibration).strip().lower()
        == "whitened"
        and str(_mp.expert_weight_compression).strip().lower()
        not in {"off", "shared_basis"}
    ):
        raise ConfigError(
            "expert_factorization_calibration='whitened' requires "
            "expert_weight_compression='off' for evidence collection or "
            "'shared_basis' for artifact transformation."
        )
    if (
        str(_mp.expert_factorization_calibration).strip().lower()
        == "whitened"
        and str(_mp.moe_routing_mode).strip().lower() != "token_choice"
    ):
        raise ConfigError(
            "expert_factorization_calibration='whitened' requires "
            "moe_routing_mode='token_choice'."
        )


def _parse_strategy(payload: dict[str, Any]) -> StrategyConfig:
    strategy_table = _expect_table("strategy", payload.get("strategy", {}))
    strategy_allowed = {"type", "params"}
    _forbid_unknown("strategy", strategy_table, strategy_allowed)
    strategy_params = strategy_table.get("params", {})
    if not isinstance(strategy_params, dict):
        raise ConfigError(
            f"Expected table at 'strategy.params', got {type(strategy_params).__name__}."
        )

    return StrategyConfig(
        type=str(strategy_table.get("type", "text_to_video")),
        params=dict(strategy_params),
    )


def _parse_training(payload: dict[str, Any]) -> TrainingSection:
    training_table = _expect_table("training", payload.get("training", {}))
    training_allowed = {
        "seed",
        "batch_size",
        "gradient_accumulation",
        "grad_accum_schedule",
        "layerwise_microbatch_window",
        "layerwise_boundary_codec",
        "layerwise_boundary_budget_gib",
        "layerwise_spill_dir",
        "layerwise_spill_layers",
        "layerwise_spill_window_mib",
        "layerwise_spill_run_mib",
        "layerwise_joint_host_budget_gib",
        "layerwise_boundary_prefetch",
        "layerwise_boundary_async_compress",
        "layerwise_traffic_aware_checkpointing",
        "layerwise_route_local_replay",
        "layerwise_auto_window",
        "layerwise_checkpoint_interval",
        "layerwise_replay_costs_ms",
        "layerwise_checkpoint_transfer_ms",
        "layerwise_replay_read_ms_per_mib",
        "layerwise_replay_read_basis",
        "layerwise_moe_reconstruction_mib",
        "layerwise_pinned_boundary_layers",
        "layerwise_skip_frozen_prefix",
        "layerwise_packed_reuse_mib",
        "layerwise_prefer_device_rows",
        "layerwise_device_return_costs",
        "layerwise_device_reuse_calibrate",
        "layerwise_chunked_layer_union_experts",
        "layerwise_window_prefetch_mib",
        "layerwise_window_prefetch_policy",
        "layerwise_window_page_costs",
        "layerwise_backward_lookahead",
        "layerwise_vram_tail_layers",
        "layerwise_host_head_layers",
        "layerwise_rng_mode",
        "layerwise_scoped_weight_borrow",
        "fp4_training_recipe",
        "fp4_lrmoe_triton_epilogue",
        "backward_compaction_mode",
        "backward_compaction_fraction",
        "backward_compaction_warmup_steps",
        "max_steps",
        "loss_function",
        "objective",
        "offline_lineage_path",
        "offline_cache_path",
        "dpo_beta",
        "videorepa_weight",
        "videorepa_layer_index",
        "videorepa_projector_dim",
        "velocity_diff_manifest",
        "velocity_diff_ref_mode",
        "velocity_diff_ref_cache_path",
        "velocity_diff_alpha",
        "velocity_diff_alpha_schedule",
        "velocity_diff_delta_clip_norm",
        "velocity_diff_modality_mask",
        "contrastive_flow_weight",
        "latent_wavelet_loss_weight",
        "loss_weighting",
        "min_snr_gamma",
        "timestep_eps",
        "timestep_sampling",
        "timestep_sampling_mean",
        "timestep_sampling_std",
        "timestep_sampling_mode_scale",
        "timestep_stratified",
        "timestep_schedule",
        "maskdit_mask_ratio",
        "maskdit_unmasked_tail_fraction",
        "warmup_steps",
        "non_finite_grad_policy",
        "max_consecutive_skipped_steps",
        "loss_spike_detection",
        "loss_spike_zscore_threshold",
        "loss_spike_grad_norm_multiplier",
        "loss_spike_warmup_steps",
        "loss_spike_timestep_buckets",
        "moe_expert_touch_guard",
        "moe_expert_touch_max_fraction",
        "max_grad_norm",
        "val_every_n_steps",
        "early_stop_patience",
        "ema_enabled",
        "ema_decay",
        "posthoc_ema_enabled",
        "posthoc_ema_profile_stds",
        "posthoc_ema_snapshot_every_n_steps",
        "prior_loss_weight",
        "prior_ratio",
        "log_grad_breakdown_every_n_steps",
        "gradient_checkpointing",
        "expert_major_grad_accum",
        "router_drift_control_weight",
        "router_drift_control_ema_decay",
        "spatiotemporal_token_merge_mode",
        "spatiotemporal_token_merge_ratio",
        "training_stack_profile",
        "training_stack_profile_cache",
        "fused_dit_block",
        "sparse_video_attention_train_mode",
        "sparse_video_attention_density",
        "sla_linear_weight",
        "lazy_sparse_attention_backward",
        "lazy_sparse_attention_energy_fraction",
        "lazy_sparse_attention_tail_probability",
        "lazy_sparse_attention_block_size",
        "noise_offset",
        "loss_bucket_normalization",
        "blocks_to_swap",
        "block_swap_mode",
        "optimizer_cpu_offload",
        "gradient_cpu_offload",
        "gradient_cpu_offload_bitpack",
        "routing_batch_profile",
        "activation_cpu_offload",
        "activation_cpu_offload_min_mib",
        "activation_cpu_offload_max_gib",
        "activation_cpu_offload_pin_memory",
        "activation_cpu_offload_defer_layers",
        "activation_cpu_offload_prefetch_layers",
        "activation_cpu_offload_view_replay",
        "activation_compression",
        "activation_compression_codec",
        "activation_compression_rank",
        "activation_compression_min_mib",
        "activation_compression_block_size",
        "masked_loss",
        "compile",
        "compile_scope",
        "compile_mode",
        "compile_dynamic",
        "compile_token_buckets",
        "moe_token_chunk_size",
        "block_swap_backward",
        "pinned_memory_budget_fraction",
        "curriculum",
        "policy_modules",
        "policy_options",
    }
    _forbid_unknown("training", training_table, training_allowed)
    if not isinstance(
        training_table.get("fp4_lrmoe_triton_epilogue", False), bool
    ):
        raise ConfigError(
            "training.fp4_lrmoe_triton_epilogue must be a boolean."
        )
    compaction_warmup_raw = training_table.get("backward_compaction_warmup_steps", 0)
    if isinstance(compaction_warmup_raw, bool) or not isinstance(compaction_warmup_raw, int):
        raise ConfigError("training.backward_compaction_warmup_steps must be an integer.")
    curriculum_raw = training_table.get("curriculum", {})
    if not isinstance(curriculum_raw, dict):
        raise ConfigError("Expected table at 'training.curriculum'.")
    timestep_stratified_raw = training_table.get("timestep_stratified", False)
    if not isinstance(timestep_stratified_raw, bool):
        raise ConfigError("training.timestep_stratified must be a boolean.")
    timestep_schedule_raw = training_table.get("timestep_schedule", "")
    if not isinstance(timestep_schedule_raw, str):
        raise ConfigError("training.timestep_schedule must be a string.")
    timestep_schedule_norm = timestep_schedule_raw.strip().lower()
    if timestep_schedule_norm not in {"", "off", "high_to_low", "low_to_high", "adaptive"}:
        raise ConfigError(
            "training.timestep_schedule must be one of: '', 'off', 'high_to_low', 'low_to_high', 'adaptive'."
        )
    maskdit_mask_ratio_raw = training_table.get("maskdit_mask_ratio", 0.0)
    if isinstance(maskdit_mask_ratio_raw, bool) or not isinstance(
        maskdit_mask_ratio_raw, (int, float)
    ):
        raise ConfigError("training.maskdit_mask_ratio must be a float in [0.0, 0.75].")
    maskdit_mask_ratio = float(maskdit_mask_ratio_raw)
    if (
        not math.isfinite(maskdit_mask_ratio)
        or maskdit_mask_ratio < 0.0
        or maskdit_mask_ratio > 0.75
    ):
        raise ConfigError(
            "training.maskdit_mask_ratio must be finite and in [0.0, 0.75]."
        )
    maskdit_tail_raw = training_table.get("maskdit_unmasked_tail_fraction", 0.15)
    if isinstance(maskdit_tail_raw, bool) or not isinstance(
        maskdit_tail_raw, (int, float)
    ):
        raise ConfigError(
            "training.maskdit_unmasked_tail_fraction must be a float in [0.0, 1.0]."
        )
    maskdit_unmasked_tail_fraction = float(maskdit_tail_raw)
    if (
        not math.isfinite(maskdit_unmasked_tail_fraction)
        or maskdit_unmasked_tail_fraction < 0.0
        or maskdit_unmasked_tail_fraction > 1.0
    ):
        raise ConfigError(
            "training.maskdit_unmasked_tail_fraction must be finite and in [0.0, 1.0]."
        )
    policy_modules_raw = training_table.get("policy_modules", [])
    if not isinstance(policy_modules_raw, list) or not all(
        isinstance(value, str) and value.strip() for value in policy_modules_raw
    ):
        raise ConfigError(
            "training.policy_modules must be a list of non-empty module names."
        )
    policy_options_raw = training_table.get("policy_options", {})
    if not isinstance(policy_options_raw, dict) or not all(
        isinstance(name, str)
        and name.strip()
        and isinstance(options, dict)
        for name, options in policy_options_raw.items()
    ):
        raise ConfigError(
            "training.policy_options must be a table of policy-name tables."
        )
    compile_dynamic_raw = training_table.get("compile_dynamic")
    if compile_dynamic_raw is not None and not isinstance(
        compile_dynamic_raw, bool
    ):
        raise ConfigError("training.compile_dynamic must be a boolean.")
    compile_token_buckets_raw = training_table.get(
        "compile_token_buckets", []
    )
    if not isinstance(compile_token_buckets_raw, list) or not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in compile_token_buckets_raw
    ):
        raise ConfigError(
            "training.compile_token_buckets must be a list of integers."
        )

    grad_accum_schedule_raw = training_table.get("grad_accum_schedule", "sequential")
    if not isinstance(grad_accum_schedule_raw, str):
        raise ConfigError("training.grad_accum_schedule must be a string.")
    grad_accum_schedule = grad_accum_schedule_raw.strip().lower()
    if grad_accum_schedule not in {"sequential", "layerwise"}:
        raise ConfigError(
            "training.grad_accum_schedule must be 'sequential' or 'layerwise'."
        )
    layerwise_window_raw = training_table.get("layerwise_microbatch_window", 0)
    if type(layerwise_window_raw) is not int or layerwise_window_raw < 0:
        raise ConfigError(
            "training.layerwise_microbatch_window must be a non-negative integer."
        )
    layerwise_boundary_codec_raw = training_table.get("layerwise_boundary_codec", "bf16")
    if not isinstance(layerwise_boundary_codec_raw, str):
        raise ConfigError("training.layerwise_boundary_codec must be a string.")
    layerwise_boundary_codec = layerwise_boundary_codec_raw.strip().lower()
    if layerwise_boundary_codec not in {
        "bf16",
        "int8_block256",
        "fp8_block256",
        "int8_block256_outlier",
        "fp8_block256_outlier",
        "int4_block128",
        "int4_block128_outlier",
    }:
        raise ConfigError(
            "training.layerwise_boundary_codec must be bf16, int8_block256, fp8_block256, "
            "int8_block256_outlier, fp8_block256_outlier, int4_block128 or int4_block128_outlier."
        )
    layerwise_budget_raw = training_table.get("layerwise_boundary_budget_gib", 0.0)
    if type(layerwise_budget_raw) not in {int, float}:
        raise ConfigError(
            "training.layerwise_boundary_budget_gib must be finite and non-negative."
        )
    try:
        layerwise_boundary_budget_gib = float(layerwise_budget_raw)
    except OverflowError as exc:
        raise ConfigError(
            "training.layerwise_boundary_budget_gib must be finite and non-negative."
        ) from exc
    if not math.isfinite(layerwise_boundary_budget_gib) or layerwise_boundary_budget_gib < 0.0:
        raise ConfigError(
            "training.layerwise_boundary_budget_gib must be finite and non-negative."
        )
    joint = training_table.get("layerwise_joint_host_budget_gib", 0.0)
    if type(joint) not in {int, float} or not 0 <= joint < 2**33 or 0 < joint < 2**-30:
        raise ConfigError("training.layerwise_joint_host_budget_gib must be zero or a positive byte budget below 8 EiB.")
    boundary_prefetch = training_table.get("layerwise_boundary_prefetch", False)
    boundary_async_compress = training_table.get("layerwise_boundary_async_compress", False)
    traffic_aware_checkpointing = training_table.get("layerwise_traffic_aware_checkpointing", False)
    route_local = training_table.get("layerwise_route_local_replay", False)
    if type(route_local) is not bool or (route_local and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_route_local_replay requires a boolean and layerwise accumulation.")
    auto_window = training_table.get("layerwise_auto_window", False)
    interval = training_table.get("layerwise_checkpoint_interval", 1)
    if type(interval) is not int or interval < 1 or (
        interval > 1 and (grad_accum_schedule != "layerwise" or layerwise_boundary_codec != "bf16")
    ):
        raise ConfigError("training.layerwise_checkpoint_interval requires a positive integer. "
                          "Values above one require layerwise mode and bf16 boundaries.")
    pinned_layers = training_table.get("layerwise_pinned_boundary_layers", -1)
    replay_costs = training_table.get("layerwise_replay_costs_ms", [])
    spill_dir = training_table.get("layerwise_spill_dir", "")
    spill_layers = training_table.get("layerwise_spill_layers", 0)
    spill_window_mib = training_table.get("layerwise_spill_window_mib", 0)
    spill_run_mib = training_table.get("layerwise_spill_run_mib", 0)
    limits = spill_layers, spill_window_mib, spill_run_mib
    if (not isinstance(spill_dir, str) or any(type(n) is not int or not 0 <= n < 2**43 for n in limits)
            or ((spill_dir or any(limits)) and (
                not spill_dir.strip() or not all(limits) or grad_accum_schedule != "layerwise"
                or layerwise_boundary_codec != "bf16" or replay_costs or auto_window
                or traffic_aware_checkpointing))):
        raise ConfigError("training.layerwise_spill_dir requires positive spill limits, layerwise "
                          "accumulation and fixed bf16 checkpoint placement.")
    _validate_no_control_path("training.layerwise_spill_dir", spill_dir)
    if not isinstance(replay_costs, list) or (replay_costs and interval == 1) or any(
        type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in replay_costs
    ):
        raise ConfigError("training.layerwise_replay_costs_ms requires a list of finite non-negative "
                          "numbers and a checkpoint interval above one when populated.")
    transfers = training_table.get("layerwise_checkpoint_transfer_ms", [])
    if not isinstance(transfers, list) or (transfers and (
        not replay_costs or len(transfers) != 2 or any(
            type(c) not in (int, float) or not math.isfinite(c) or c < 0 for c in transfers
        )
    )):
        raise ConfigError("training.layerwise_checkpoint_transfer_ms requires [offload, reload] finite "
                          "non-negative costs and populated layerwise_replay_costs_ms when enabled.")
    replay_read = training_table.get("layerwise_replay_read_ms_per_mib", 0.0)
    if (
        type(replay_read) not in (int, float) or not math.isfinite(replay_read) or replay_read < 0
        or (replay_read and not replay_costs)
    ):
        raise ConfigError("training.layerwise_replay_read_ms_per_mib requires a finite non-negative cost "
                          "and populated layerwise_replay_costs_ms when enabled.")
    replay_basis = training_table.get("layerwise_replay_read_basis", "logical")
    if replay_basis not in ("logical", "storage") or (replay_basis == "storage" and not replay_read):
        raise ConfigError("training.layerwise_replay_read_basis must be logical or storage with a positive read cost.")
    if type(pinned_layers) is not int or pinned_layers < -1 or (
        pinned_layers != -1 and grad_accum_schedule != "layerwise"
    ):
        raise ConfigError("training.layerwise_pinned_boundary_layers requires an integer >= -1 and layerwise mode.")
    skip_prefix = training_table.get("layerwise_skip_frozen_prefix", False)
    if type(skip_prefix) is not bool or (skip_prefix and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_skip_frozen_prefix requires a boolean and layerwise accumulation.")
    reuse_mib = training_table.get("layerwise_packed_reuse_mib", 0)
    prefer_device = training_table.get("layerwise_prefer_device_rows", False)
    device_reuse_calibrate = training_table.get("layerwise_device_reuse_calibrate", False)
    chunked_layer_union_experts = training_table.get("layerwise_chunked_layer_union_experts", 0)
    if type(device_reuse_calibrate) is not bool or (device_reuse_calibrate and not reuse_mib):
        raise ConfigError("training.layerwise_device_reuse_calibrate requires a boolean and positive packed reuse.")
    if (
        type(chunked_layer_union_experts) is not int
        or chunked_layer_union_experts < 0
        or (chunked_layer_union_experts and grad_accum_schedule != "layerwise")
    ):
        raise ConfigError(
            "training.layerwise_chunked_layer_union_experts requires a non-negative integer and layerwise accumulation."
        )
    window_prefetch = training_table.get("layerwise_window_prefetch_mib", 0)
    if type(window_prefetch) is not int or not 0 <= window_prefetch < 2**43 or (
        window_prefetch and grad_accum_schedule != "layerwise"
    ):
        raise ConfigError("training.layerwise_window_prefetch_mib requires non-negative integer MiB and layerwise mode.")
    window_policy = training_table.get("layerwise_window_prefetch_policy", "first_use")
    window_policies = ("first_use", "mass", "physical", "page_value", "coactivation", "page_prefix")
    if not isinstance(window_policy, str) or window_policy not in window_policies or (
        window_policy != "first_use" and not window_prefetch
    ):
        raise ConfigError("training.layerwise_window_prefetch_policy requires first_use or a positive budget "
                          f"with one of {window_policies}.")
    page_costs = training_table.get("layerwise_window_page_costs", [])
    if not isinstance(page_costs, list) or len(page_costs) != (4 if window_policy == "page_value" else 0) or any(
        type(c) not in (int, float) or not math.isfinite(c) or c < 0 or (i < 2 and c == 0)
        for i, c in enumerate(page_costs)
    ):
        raise ConfigError("training.layerwise_window_page_costs requires positive disk/decode bytes per ms "
                          "and non-negative read and forecast ms for page_value only.")
    if type(prefer_device) is not bool or (prefer_device and not reuse_mib):
        raise ConfigError("training.layerwise_prefer_device_rows requires a boolean and positive packed reuse.")
    return_costs = training_table.get("layerwise_device_return_costs", [])
    if not isinstance(return_costs, list) or (return_costs and (
        not prefer_device or len(return_costs) != 4 or any(
            type(c) not in (int, float) or not math.isfinite(c) or c < 0 or (i < 2 and c == 0)
            for i, c in enumerate(return_costs)
        )
    )):
        raise ConfigError("training.layerwise_device_return_costs requires device preference, positive disk/D2H "
                          "bytes per ms and nonnegative disk/D2H setup ms.")
    lookahead = training_table.get("layerwise_backward_lookahead", 1)
    if type(auto_window) is not bool or (auto_window and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_auto_window requires a boolean and layerwise accumulation when enabled.")
    if type(reuse_mib) is not int or not 0 <= reuse_mib < 2**43 or (reuse_mib and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_packed_reuse_mib requires non-negative integer MiB and layerwise accumulation.")
    if type(lookahead) is not int or lookahead < 1 or (lookahead != 1 and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_backward_lookahead requires a positive integer and layerwise accumulation.")
    if type(boundary_prefetch) is not bool:
        raise ConfigError("training.layerwise_boundary_prefetch must be a boolean.")
    if type(boundary_async_compress) is not bool:
        raise ConfigError("training.layerwise_boundary_async_compress must be a boolean.")
    if type(traffic_aware_checkpointing) is not bool:
        raise ConfigError("training.layerwise_traffic_aware_checkpointing must be a boolean.")
    if grad_accum_schedule != "layerwise":
        if joint:
            raise ConfigError("training.layerwise_joint_host_budget_gib requires layerwise accumulation.")
        if boundary_prefetch:
            raise ConfigError("training.layerwise_boundary_prefetch requires layerwise accumulation.")
        if boundary_async_compress:
            raise ConfigError("training.layerwise_boundary_async_compress requires layerwise accumulation.")
        if traffic_aware_checkpointing:
            raise ConfigError("training.layerwise_traffic_aware_checkpointing requires layerwise accumulation.")
    layerwise_vram_tail_raw = training_table.get("layerwise_vram_tail_layers", 0)
    host_head = training_table.get("layerwise_host_head_layers", 0)
    if type(host_head) is not int or host_head < 0 or (host_head and grad_accum_schedule != "layerwise"):
        raise ConfigError("training.layerwise_host_head_layers requires a non-negative integer and layerwise accumulation.")
    if type(layerwise_vram_tail_raw) is not int or layerwise_vram_tail_raw < 0:
        raise ConfigError(
            "training.layerwise_vram_tail_layers must be a non-negative integer."
        )
    layerwise_scoped_weight_borrow = training_table.get("layerwise_scoped_weight_borrow", False)
    if layerwise_scoped_weight_borrow and lookahead != 1:
        raise ConfigError("training.layerwise_backward_lookahead must remain 1 with scoped weight borrowing.")
    if type(layerwise_scoped_weight_borrow) is not bool:
        raise ConfigError("training.layerwise_scoped_weight_borrow must be a boolean.")
    if layerwise_scoped_weight_borrow and grad_accum_schedule != "layerwise":
        raise ConfigError("training.layerwise_scoped_weight_borrow requires training.grad_accum_schedule='layerwise'.")
    loss_spike_mode_raw = training_table.get("loss_spike_detection", "off")
    if not isinstance(loss_spike_mode_raw, str):
        raise ConfigError("training.loss_spike_detection must be a string.")
    loss_spike_detection = loss_spike_mode_raw.strip().lower()
    if loss_spike_detection not in {"off", "warn_snapshot", "rerun_once"}:
        raise ConfigError(
            "training.loss_spike_detection must be one of: off, warn_snapshot, rerun_once."
        )
    loss_spike_numeric: dict[str, float] = {}
    for key, default in (
        ("loss_spike_zscore_threshold", 6.0),
        ("loss_spike_grad_norm_multiplier", 5.0),
    ):
        raw_value = training_table.get(key, default)
        if type(raw_value) not in {int, float}:
            raise ConfigError(f"training.{key} must be a finite positive float.")
        value = float(raw_value)
        if not math.isfinite(value) or value <= 0.0:
            raise ConfigError(f"training.{key} must be a finite positive float.")
        loss_spike_numeric[key] = value
    loss_spike_ints: dict[str, int] = {}
    for key, default in (
        ("loss_spike_warmup_steps", 20),
        ("loss_spike_timestep_buckets", 8),
    ):
        raw_value = training_table.get(key, default)
        if type(raw_value) is not int or raw_value < 1:
            raise ConfigError(f"training.{key} must be an integer >= 1.")
        loss_spike_ints[key] = raw_value
    layerwise_rng_mode_raw = training_table.get("layerwise_rng_mode", "strict_rng_free")
    if not isinstance(layerwise_rng_mode_raw, str):
        raise ConfigError("training.layerwise_rng_mode must be a string.")
    layerwise_rng_mode = layerwise_rng_mode_raw.strip().lower()
    if layerwise_rng_mode not in {"strict_rng_free", "per_microbatch_fork"}:
        raise ConfigError(
            "training.layerwise_rng_mode must be 'strict_rng_free' or 'per_microbatch_fork'."
        )
    moe_reconstruction = training_table.get("layerwise_moe_reconstruction_mib", 0)
    if type(moe_reconstruction) is not int or moe_reconstruction < 0 or (
        moe_reconstruction and (replay_basis != "storage" or layerwise_rng_mode != "strict_rng_free")
    ):
        raise ConfigError("training.layerwise_moe_reconstruction_mib requires non-negative integer MiB, "
                          "storage replay planning and strict_rng_free when enabled.")

    training = TrainingSection(
        seed=int(training_table.get("seed", 42)),
        batch_size=int(training_table.get("batch_size", 2)),
        gradient_accumulation=int(training_table.get("gradient_accumulation", 1)),
        grad_accum_schedule=grad_accum_schedule,
        layerwise_microbatch_window=int(layerwise_window_raw),
        layerwise_boundary_codec=layerwise_boundary_codec,
        layerwise_boundary_budget_gib=layerwise_boundary_budget_gib,
        layerwise_spill_dir=spill_dir,
        layerwise_spill_layers=spill_layers,
        layerwise_spill_window_mib=spill_window_mib,
        layerwise_spill_run_mib=spill_run_mib,
        layerwise_joint_host_budget_gib=float(joint),
        layerwise_boundary_prefetch=boundary_prefetch,
        layerwise_boundary_async_compress=boundary_async_compress,
        layerwise_traffic_aware_checkpointing=traffic_aware_checkpointing,
        layerwise_route_local_replay=route_local,
        layerwise_auto_window=auto_window,
        layerwise_checkpoint_interval=interval,
        layerwise_replay_costs_ms=[float(c) for c in replay_costs],
        layerwise_checkpoint_transfer_ms=[float(c) for c in transfers],
        layerwise_replay_read_ms_per_mib=float(replay_read),
        layerwise_replay_read_basis=replay_basis,
        layerwise_moe_reconstruction_mib=moe_reconstruction,
        layerwise_pinned_boundary_layers=pinned_layers,
        layerwise_skip_frozen_prefix=skip_prefix,
        layerwise_packed_reuse_mib=reuse_mib,
        layerwise_prefer_device_rows=prefer_device,
        layerwise_device_return_costs=[float(c) for c in return_costs],
        layerwise_device_reuse_calibrate=device_reuse_calibrate,
        layerwise_chunked_layer_union_experts=chunked_layer_union_experts,
        layerwise_window_prefetch_mib=window_prefetch,
        layerwise_window_prefetch_policy=window_policy,
        layerwise_window_page_costs=[float(c) for c in page_costs],
        layerwise_backward_lookahead=lookahead,
        layerwise_vram_tail_layers=int(layerwise_vram_tail_raw),
        layerwise_host_head_layers=host_head,
        layerwise_rng_mode=layerwise_rng_mode,
        layerwise_scoped_weight_borrow=layerwise_scoped_weight_borrow,
        fp4_training_recipe=str(training_table.get("fp4_training_recipe", "off")).strip().lower(),
        fp4_lrmoe_triton_epilogue=bool(
            training_table.get("fp4_lrmoe_triton_epilogue", False)
        ),
        backward_compaction_mode=str(training_table.get("backward_compaction_mode", "off")).strip().lower(),
        backward_compaction_fraction=float(training_table.get("backward_compaction_fraction", 1.0)),
        backward_compaction_warmup_steps=int(training_table.get("backward_compaction_warmup_steps", 0)),
        max_steps=int(training_table.get("max_steps", 100)),
        loss_function=str(training_table.get("loss_function", "mse")),
        objective=str(training_table.get("objective", "flow_matching")),
        offline_lineage_path=str(training_table.get("offline_lineage_path", "")),
        offline_cache_path=str(training_table.get("offline_cache_path", "")),
        dpo_beta=float(training_table.get("dpo_beta", 100.0)),
        videorepa_weight=float(training_table.get("videorepa_weight", 0.0)),
        videorepa_layer_index=int(training_table.get("videorepa_layer_index", -1)),
        videorepa_projector_dim=int(training_table.get("videorepa_projector_dim", 0)),
        velocity_diff_manifest=str(training_table.get("velocity_diff_manifest", "")),
        velocity_diff_ref_mode=str(
            training_table.get("velocity_diff_ref_mode", "precompute")
        ).strip().lower(),
        velocity_diff_ref_cache_path=str(
            training_table.get("velocity_diff_ref_cache_path", "")
        ),
        velocity_diff_alpha=float(training_table.get("velocity_diff_alpha", 1.0)),
        velocity_diff_alpha_schedule=str(
            training_table.get("velocity_diff_alpha_schedule", "constant")
        ).strip().lower(),
        velocity_diff_delta_clip_norm=float(
            training_table.get("velocity_diff_delta_clip_norm", 0.0)
        ),
        velocity_diff_modality_mask=str(
            training_table.get("velocity_diff_modality_mask", "all")
        ).strip().lower(),
        contrastive_flow_weight=float(
            training_table.get("contrastive_flow_weight", 0.0)
        ),
        latent_wavelet_loss_weight=float(
            training_table.get("latent_wavelet_loss_weight", 0.0)
        ),
        loss_weighting=str(training_table.get("loss_weighting", "uniform")),
        min_snr_gamma=float(training_table.get("min_snr_gamma", 5.0)),
        timestep_eps=float(training_table.get("timestep_eps", 1e-5)),
        timestep_sampling=str(
            training_table.get("timestep_sampling", "uniform")
        ),
        timestep_sampling_mean=float(
            training_table.get("timestep_sampling_mean", 0.0)
        ),
        timestep_sampling_std=float(
            training_table.get("timestep_sampling_std", 1.0)
        ),
        timestep_sampling_mode_scale=float(
            training_table.get("timestep_sampling_mode_scale", 1.29)
        ),
        timestep_stratified=timestep_stratified_raw,
        timestep_schedule=timestep_schedule_norm,
        maskdit_mask_ratio=maskdit_mask_ratio,
        maskdit_unmasked_tail_fraction=maskdit_unmasked_tail_fraction,
        warmup_steps=int(training_table.get("warmup_steps", 0)),
        non_finite_grad_policy=str(
            training_table.get("non_finite_grad_policy", "abort")
        ),
        max_consecutive_skipped_steps=int(
            training_table.get("max_consecutive_skipped_steps", 5)
        ),
        loss_spike_detection=loss_spike_detection,
        loss_spike_zscore_threshold=loss_spike_numeric["loss_spike_zscore_threshold"],
        loss_spike_grad_norm_multiplier=loss_spike_numeric["loss_spike_grad_norm_multiplier"],
        loss_spike_warmup_steps=loss_spike_ints["loss_spike_warmup_steps"],
        loss_spike_timestep_buckets=loss_spike_ints["loss_spike_timestep_buckets"],
        moe_expert_touch_guard=str(
            training_table.get("moe_expert_touch_guard", "off")
        ),
        moe_expert_touch_max_fraction=float(
            training_table.get("moe_expert_touch_max_fraction", 1.0)
        ),
        max_grad_norm=float(training_table.get("max_grad_norm", 1.0)),
        val_every_n_steps=int(training_table.get("val_every_n_steps", 0)),
        early_stop_patience=int(training_table.get("early_stop_patience", 0)),
        ema_enabled=bool(training_table.get("ema_enabled", False)),
        ema_decay=float(training_table.get("ema_decay", 0.999)),
        posthoc_ema_enabled=bool(
            training_table.get("posthoc_ema_enabled", False)
        ),
        posthoc_ema_profile_stds=[
            float(value)
            for value in training_table.get(
                "posthoc_ema_profile_stds",
                [0.05, 0.1],
            )
        ],
        posthoc_ema_snapshot_every_n_steps=int(
            training_table.get(
                "posthoc_ema_snapshot_every_n_steps",
                0,
            )
        ),
        prior_loss_weight=float(training_table.get("prior_loss_weight", 1.0)),
        prior_ratio=float(training_table.get("prior_ratio", 0.0)),
        log_grad_breakdown_every_n_steps=int(
            training_table.get("log_grad_breakdown_every_n_steps", 0)
        ),
        gradient_checkpointing=(
            "standard"
            if training_table.get("gradient_checkpointing", "standard") is True
            else (
                "off"
                if training_table.get("gradient_checkpointing", "standard") is False
                else str(training_table.get("gradient_checkpointing", "standard"))
            )
        ),
        expert_major_grad_accum=training_table.get("expert_major_grad_accum", False),
        router_drift_control_weight=training_table.get("router_drift_control_weight", 0.0),
        router_drift_control_ema_decay=training_table.get("router_drift_control_ema_decay", 0.0),
        spatiotemporal_token_merge_mode=training_table.get("spatiotemporal_token_merge_mode", "off"),
        spatiotemporal_token_merge_ratio=training_table.get("spatiotemporal_token_merge_ratio", 0.0),
        training_stack_profile=training_table.get("training_stack_profile", "off"),
        training_stack_profile_cache=training_table.get("training_stack_profile_cache", ""),
        fused_dit_block=training_table.get("fused_dit_block", False),
        sparse_video_attention_train_mode=training_table.get("sparse_video_attention_train_mode", "none"),
        sparse_video_attention_density=training_table.get("sparse_video_attention_density", 0.25),
        sla_linear_weight=training_table.get("sla_linear_weight", 0.05),
        lazy_sparse_attention_backward=training_table.get("lazy_sparse_attention_backward", False),
        lazy_sparse_attention_energy_fraction=float(training_table.get("lazy_sparse_attention_energy_fraction", 0.9)),
        lazy_sparse_attention_tail_probability=float(training_table.get("lazy_sparse_attention_tail_probability", 0.25)),
        lazy_sparse_attention_block_size=training_table.get("lazy_sparse_attention_block_size", 128),
        noise_offset=float(training_table.get("noise_offset", 0.0)),
        loss_bucket_normalization=str(
            training_table.get("loss_bucket_normalization", "none")
        ),
        blocks_to_swap=int(training_table.get("blocks_to_swap", 0)),
        block_swap_mode=str(training_table.get("block_swap_mode", "sync")),
        optimizer_cpu_offload=bool(
            training_table.get("optimizer_cpu_offload", False)
        ),
        gradient_cpu_offload=bool(
            training_table.get("gradient_cpu_offload", False)
        ),
        gradient_cpu_offload_bitpack=bool(training_table.get("gradient_cpu_offload_bitpack", False)),
        routing_batch_profile=_validate_no_control_path(
            "training.routing_batch_profile", str(training_table.get("routing_batch_profile", "")),
        ),
        activation_cpu_offload=bool(
            training_table.get("activation_cpu_offload", False)
        ),
        activation_cpu_offload_min_mib=int(
            training_table.get("activation_cpu_offload_min_mib", 8)
        ),
        activation_cpu_offload_max_gib=float(
            training_table.get("activation_cpu_offload_max_gib", 0.0)
        ),
        activation_cpu_offload_pin_memory=bool(
            training_table.get("activation_cpu_offload_pin_memory", False)
        ),
        activation_cpu_offload_defer_layers=int(
            training_table.get("activation_cpu_offload_defer_layers", 0)
        ),
        activation_cpu_offload_prefetch_layers=int(
            training_table.get("activation_cpu_offload_prefetch_layers", 0)
        ),
        activation_cpu_offload_view_replay=bool(
            training_table.get("activation_cpu_offload_view_replay", False)
        ),
        activation_compression=bool(
            training_table.get("activation_compression", False)
        ),
        activation_compression_codec=str(training_table.get("activation_compression_codec", "low_rank")).strip().lower(),
        activation_compression_rank=int(
            training_table.get("activation_compression_rank", 32)
        ),
        activation_compression_min_mib=int(
            training_table.get("activation_compression_min_mib", 8)
        ),
        activation_compression_block_size=int(
            training_table.get("activation_compression_block_size", 256)
        ),
        masked_loss=bool(training_table.get("masked_loss", False)),
        compile=bool(training_table.get("compile", False)),
        compile_scope=str(
            training_table.get("compile_scope", "regional")
        ),
        compile_mode=str(training_table.get("compile_mode", "default")),
        compile_dynamic=compile_dynamic_raw,
        compile_token_buckets=[
            int(value) for value in compile_token_buckets_raw
        ],
        moe_token_chunk_size=int(
            training_table.get("moe_token_chunk_size", 0)
        ),
        block_swap_backward=bool(training_table.get("block_swap_backward", True)),
        pinned_memory_budget_fraction=float(
            training_table.get("pinned_memory_budget_fraction", 0.5)
        ),
        curriculum=dict(curriculum_raw),
        policy_modules=[
            str(value).strip()
            for value in policy_modules_raw
            if str(value).strip()
        ],
        policy_options={
            str(name).strip().lower(): dict(options)
            for name, options in policy_options_raw.items()
        },
    )
    if training.activation_compression_block_size not in {64, 128, 256}:
        raise ConfigError(
            "training.activation_compression_block_size must be 64, 128, or 256."
        )
    return training


def _parse_optimizer(payload: dict[str, Any]) -> OptimizerConfig:
    optimizer_table = _expect_table("optimizer", payload.get("optimizer", {}))
    optimizer_allowed = {
        "type",
        "lr",
        "weight_decay",
        "weight_decay_filter",
        "loraplus_lr_ratio",
        "prodigy_beta3",
        "prodigy_decouple",
        "prodigy_use_bias_correction",
        "prodigy_safeguard_warmup",
        "prodigy_d0",
        "prodigy_d_coef",
        "prodigy_growth_rate",
        "prodigy_slice_p",
        "lora_pro_damping",
        "muon_state_quantization",
        "muon_momentum",
        "muon_nesterov",
        "muon_ns_steps",
        "muon_eps",
        "muon_rms_target",
        "lora_muon_gauge_rebalance_interval",
        "lora_muon_gauge_rebalance_alpha",
        "router_lr_scale",
        "moe_weight_decay",
        "stochastic_rounding",
        "allow_fallback",
        "scheduler",
        "scheduler_num_cycles",
        "scheduler_power",
        "min_lr_ratio",
        "selected_expert_ids",
        "zenflow_async_offload",
        "zenflow_hot_expert_fraction",
        "zenflow_cold_update_interval",
        "in_backward_expert_step",
    }
    _forbid_unknown("optimizer", optimizer_table, optimizer_allowed)
    if not isinstance(optimizer_table.get("in_backward_expert_step", False), bool):
        raise ConfigError("optimizer.in_backward_expert_step must be a boolean.")
    selected_ids = optimizer_table.get("selected_expert_ids", [])
    if not isinstance(selected_ids, list) or any(type(v) is not int for v in selected_ids):
        raise ConfigError("optimizer.selected_expert_ids must be a list of integers.")
    optimizer = OptimizerConfig(
        type=str(optimizer_table.get("type", "adamw")),
        lr=float(optimizer_table.get("lr", 1e-3)),
        weight_decay=float(optimizer_table.get("weight_decay", 0.0)),
        weight_decay_filter=str(optimizer_table.get("weight_decay_filter", "lora_b_bias")),
        loraplus_lr_ratio=float(optimizer_table.get("loraplus_lr_ratio", 1.0)),
        prodigy_beta3=float(optimizer_table.get("prodigy_beta3", 0.0)),
        prodigy_decouple=bool(optimizer_table.get("prodigy_decouple", True)),
        prodigy_use_bias_correction=bool(
            optimizer_table.get("prodigy_use_bias_correction", False)
        ),
        prodigy_safeguard_warmup=bool(
            optimizer_table.get("prodigy_safeguard_warmup", False)
        ),
        prodigy_d0=float(optimizer_table.get("prodigy_d0", 1e-6)),
        prodigy_d_coef=float(optimizer_table.get("prodigy_d_coef", 1.0)),
        prodigy_growth_rate=float(
            optimizer_table.get("prodigy_growth_rate", math.inf)
        ),
        prodigy_slice_p=int(optimizer_table.get("prodigy_slice_p", 1)),
        lora_pro_damping=float(
            optimizer_table.get("lora_pro_damping", 1e-8)
        ),
        muon_state_quantization=optimizer_table.get("muon_state_quantization", "none"),
        muon_momentum=float(optimizer_table.get("muon_momentum", 0.95)),
        muon_nesterov=bool(optimizer_table.get("muon_nesterov", True)),
        muon_ns_steps=int(optimizer_table.get("muon_ns_steps", 5)),
        muon_eps=float(optimizer_table.get("muon_eps", 1e-8)),
        muon_rms_target=float(
            optimizer_table.get("muon_rms_target", 0.2)
        ),
        lora_muon_gauge_rebalance_interval=int(
            optimizer_table.get("lora_muon_gauge_rebalance_interval", 0)
        ),
        lora_muon_gauge_rebalance_alpha=float(
            optimizer_table.get("lora_muon_gauge_rebalance_alpha", 1.0)
        ),
        router_lr_scale=float(optimizer_table.get("router_lr_scale", 1.0)),
        moe_weight_decay=(
            None
            if optimizer_table.get("moe_weight_decay", None) is None
            else float(optimizer_table["moe_weight_decay"])
        ),
        stochastic_rounding=bool(
            optimizer_table.get("stochastic_rounding", False)
        ),
        allow_fallback=bool(optimizer_table.get("allow_fallback", True)),
        scheduler=str(optimizer_table.get("scheduler", "constant")),
        scheduler_num_cycles=float(optimizer_table.get("scheduler_num_cycles", 1.0)),
        scheduler_power=float(optimizer_table.get("scheduler_power", 1.0)),
        min_lr_ratio=float(optimizer_table.get("min_lr_ratio", 0.0)),
        selected_expert_ids=selected_ids.copy(),
        zenflow_async_offload=optimizer_table.get("zenflow_async_offload", False),
        zenflow_hot_expert_fraction=optimizer_table.get("zenflow_hot_expert_fraction", 0.2),
        zenflow_cold_update_interval=optimizer_table.get("zenflow_cold_update_interval", 2),
        in_backward_expert_step=optimizer_table.get("in_backward_expert_step", False),
    )
    if not (
        optimizer.prodigy_beta3 == 0.0
        or 0.0 < optimizer.prodigy_beta3 < 1.0
    ):
        raise ConfigError("optimizer.prodigy_beta3 must be 0 or in (0, 1).")
    if not math.isfinite(optimizer.prodigy_d0) or optimizer.prodigy_d0 <= 0.0:
        raise ConfigError("optimizer.prodigy_d0 must be finite and > 0.")
    if not (
        math.isfinite(optimizer.prodigy_d_coef)
        and optimizer.prodigy_d_coef > 0.0
    ):
        raise ConfigError("optimizer.prodigy_d_coef must be finite and > 0.")
    if (
        math.isnan(optimizer.prodigy_growth_rate)
        or optimizer.prodigy_growth_rate < 1.0
    ):
        raise ConfigError("optimizer.prodigy_growth_rate must be >= 1.")
    if optimizer.prodigy_slice_p < 1:
        raise ConfigError("optimizer.prodigy_slice_p must be >= 1.")
    if not (
        math.isfinite(optimizer.lora_pro_damping)
        and optimizer.lora_pro_damping > 0.0
    ):
        raise ConfigError(
            "optimizer.lora_pro_damping must be finite and > 0."
        )
    if not (
        math.isfinite(optimizer.muon_momentum)
        and 0.0 <= optimizer.muon_momentum < 1.0
    ):
        raise ConfigError(
            "optimizer.muon_momentum must be finite and in [0, 1)."
        )
    if optimizer.muon_ns_steps < 1:
        raise ConfigError("optimizer.muon_ns_steps must be >= 1.")
    if not (
        math.isfinite(optimizer.muon_eps)
        and optimizer.muon_eps > 0.0
    ):
        raise ConfigError("optimizer.muon_eps must be finite and > 0.")
    if not (
        math.isfinite(optimizer.muon_rms_target)
        and optimizer.muon_rms_target > 0.0
    ):
        raise ConfigError(
            "optimizer.muon_rms_target must be finite and > 0."
        )
    if optimizer.lora_muon_gauge_rebalance_interval < 0:
        raise ConfigError(
            "optimizer.lora_muon_gauge_rebalance_interval must be >= 0."
        )
    if not (
        math.isfinite(optimizer.lora_muon_gauge_rebalance_alpha)
        and 0.0 < optimizer.lora_muon_gauge_rebalance_alpha <= 1.0
    ):
        raise ConfigError(
            "optimizer.lora_muon_gauge_rebalance_alpha must be finite "
            "and in (0, 1]."
        )
    if not (
        math.isfinite(optimizer.router_lr_scale)
        and optimizer.router_lr_scale > 0.0
    ):
        raise ConfigError("optimizer.router_lr_scale must be finite and > 0.")
    if optimizer.moe_weight_decay is not None and (
        not math.isfinite(optimizer.moe_weight_decay)
        or optimizer.moe_weight_decay < 0.0
    ):
        raise ConfigError("optimizer.moe_weight_decay must be finite and >= 0.")
    return optimizer


def _parse_adapter(
    payload: dict[str, Any],
    model: ModelConfig,
    training: TrainingSection,
    optimizer: OptimizerConfig,
) -> AdapterConfig:
    adapter_table = _expect_table("adapter", payload.get("adapter", {}))
    adapter_allowed = {
        "target_preset",
        "type",
        "selected_expert_mixed_roles",
        "rank",
        "alpha",
        "rank_pattern",
        "alpha_pattern",
        "rank_budget",
        "adaptive_rank_plan_path",
        "use_rslora",
        "use_lora_fa",
        "use_dora",
        "pact_nvfp4_dataflow",
        "pact_nvfp4_compiled_backward",
        "expert_tensor_lora_backend",
        "init_from",
        "rank_dropout",
        "lora_parameter_dropout",
        "posthoc_rank_compression",
        "rank_schedule_start",
        "rank_schedule_end",
        "rank_schedule_min_scale",
        "lr_multipliers",
        "expert_selection",
        "sieve_warmup_steps",
        "expert_topk_fraction",
        "expert_calibration_steps",
        "esft_selection_mass",
        "esft_calibration_samples",
        "perft_e_enabled",
        "perft_e_experts",
        "perft_e_top_k",
        "perft_e_rank",
        "ladder_side_enabled",
        "ladder_side_mode",
        "ladder_side_dim",
        "ladder_side_stride",
        "ladder_side_dropout",
        "sparse_expert_export",
        "sparse_delta_density",
        "sparse_delta_selection",
        "timestep_rank_schedule",
        "timestep_rank_min_fraction",
        "lora_init",
        "eva_calibration_steps",
        "eva_samples_per_target",
        "eva_convergence_threshold",
        "lora_ga_calibration_steps",
        "lora_ga_stable_gamma",
        "gora_calibration_steps",
        "gora_min_rank",
        "gora_max_rank",
        "gora_stable_gamma",
        "tc_gate_hidden_dim",
        "timestep_band_min",
        "timestep_band_max",
        "condenser_rank",
        "condenser_alpha",
        "moe_adapter_basis_mode",
        "train_router",
    }
    _forbid_unknown("adapter", adapter_table, adapter_allowed)
    if type(adapter_table.get("perft_e_enabled", False)) is not bool:
        raise ConfigError("adapter.perft_e_enabled must be a boolean.")
    if type(adapter_table.get("ladder_side_enabled", False)) is not bool:
        raise ConfigError("adapter.ladder_side_enabled must be a boolean.")
    if not isinstance(adapter_table.get("selected_expert_mixed_roles", False), bool):
        raise ConfigError("adapter.selected_expert_mixed_roles must be a boolean.")
    if not isinstance(adapter_table.get("pact_nvfp4_dataflow", False), bool):
        raise ConfigError("adapter.pact_nvfp4_dataflow must be a boolean.")
    if not isinstance(adapter_table.get("pact_nvfp4_compiled_backward", False), bool):
        raise ConfigError("adapter.pact_nvfp4_compiled_backward must be a boolean.")
    if adapter_table.get("pact_nvfp4_compiled_backward", False) and not adapter_table.get("pact_nvfp4_dataflow", False):
        raise ConfigError("adapter.pact_nvfp4_compiled_backward requires adapter.pact_nvfp4_dataflow.")
    lr_multipliers_raw = adapter_table.get("lr_multipliers", {})
    if not isinstance(lr_multipliers_raw, dict):
        raise ConfigError("Expected table at 'adapter.lr_multipliers'.")
    rank_pattern_raw = adapter_table.get("rank_pattern", {})
    if not isinstance(rank_pattern_raw, dict):
        raise ConfigError("Expected table at 'adapter.rank_pattern'.")
    alpha_pattern_raw = adapter_table.get("alpha_pattern", {})
    if not isinstance(alpha_pattern_raw, dict):
        raise ConfigError("Expected table at 'adapter.alpha_pattern'.")

    adapter = AdapterConfig(
        type=str(adapter_table.get("type", "lora")),
        selected_expert_mixed_roles=adapter_table.get("selected_expert_mixed_roles", False),
        target_preset=str(adapter_table.get("target_preset", "attn_only")),
        rank=int(adapter_table.get("rank", 16)),
        alpha=float(adapter_table.get("alpha", 16.0)),
        rank_pattern={str(k): int(v) for k, v in rank_pattern_raw.items()},
        alpha_pattern={str(k): float(v) for k, v in alpha_pattern_raw.items()},
        rank_budget=int(adapter_table.get("rank_budget", 0)),
        adaptive_rank_plan_path=_validate_no_control_path(
            "adapter.adaptive_rank_plan_path",
            str(adapter_table.get("adaptive_rank_plan_path", "")),
        ),
        use_rslora=bool(adapter_table.get("use_rslora", False)),
        use_lora_fa=bool(adapter_table.get("use_lora_fa", False)),
        use_dora=bool(adapter_table.get("use_dora", False)),
        pact_nvfp4_dataflow=bool(adapter_table.get("pact_nvfp4_dataflow", False)),
        pact_nvfp4_compiled_backward=bool(adapter_table.get("pact_nvfp4_compiled_backward", False)),
        expert_tensor_lora_backend=str(
            adapter_table.get("expert_tensor_lora_backend", "weight_space")
        ).strip().lower(),
        init_from=str(adapter_table.get("init_from", "")),
        rank_dropout=float(adapter_table.get("rank_dropout", 0.0)),
        lora_parameter_dropout=float(
            adapter_table.get("lora_parameter_dropout", 0.0)
        ),
        posthoc_rank_compression=str(
            adapter_table.get("posthoc_rank_compression", "off")
        ).strip().lower(),
        rank_schedule_start=int(adapter_table.get("rank_schedule_start", 0)),
        rank_schedule_end=int(adapter_table.get("rank_schedule_end", 0)),
        rank_schedule_min_scale=float(adapter_table.get("rank_schedule_min_scale", 1.0)),
        lr_multipliers={
            str(k): float(v) for k, v in dict(lr_multipliers_raw).items()
        },
        expert_selection=str(
            adapter_table.get("expert_selection", "all")
        ).strip().lower(),
        sieve_warmup_steps=adapter_table.get("sieve_warmup_steps", 8),
        expert_topk_fraction=float(
            adapter_table.get("expert_topk_fraction", 0.25)
        ),
        expert_calibration_steps=int(
            adapter_table.get("expert_calibration_steps", 8)
        ),
        esft_selection_mass=float(
            adapter_table.get("esft_selection_mass", 0.2)
        ),
        esft_calibration_samples=int(
            adapter_table.get("esft_calibration_samples", 32)
        ),
        perft_e_enabled=adapter_table.get("perft_e_enabled", False),
        perft_e_experts=int(adapter_table.get("perft_e_experts", 0)),
        perft_e_top_k=int(adapter_table.get("perft_e_top_k", 1)),
        perft_e_rank=int(adapter_table.get("perft_e_rank", 16)),
        ladder_side_enabled=adapter_table.get("ladder_side_enabled", False),
        ladder_side_mode=str(
            adapter_table.get("ladder_side_mode", "standalone")
        ).strip().lower(),
        ladder_side_dim=int(adapter_table.get("ladder_side_dim", 256)),
        ladder_side_stride=int(adapter_table.get("ladder_side_stride", 1)),
        ladder_side_dropout=float(adapter_table.get("ladder_side_dropout", 0.0)),
        sparse_expert_export=bool(
            adapter_table.get("sparse_expert_export", False)
        ),
        sparse_delta_density=float(
            adapter_table.get("sparse_delta_density", 0.01)
        ),
        sparse_delta_selection=str(
            adapter_table.get("sparse_delta_selection", "magnitude")
        ),
        timestep_rank_schedule=str(
            adapter_table.get("timestep_rank_schedule", "none")
        ).strip().lower(),
        timestep_rank_min_fraction=float(
            adapter_table.get("timestep_rank_min_fraction", 0.25)
        ),
        lora_init=str(adapter_table.get("lora_init", "kaiming")).strip().lower(),
        eva_calibration_steps=int(
            adapter_table.get("eva_calibration_steps", 32)
        ),
        eva_samples_per_target=int(
            adapter_table.get("eva_samples_per_target", 256)
        ),
        eva_convergence_threshold=float(
            adapter_table.get("eva_convergence_threshold", 0.99)
        ),
        lora_ga_calibration_steps=int(
            adapter_table.get("lora_ga_calibration_steps", 4)
        ),
        lora_ga_stable_gamma=float(
            adapter_table.get("lora_ga_stable_gamma", 16.0)
        ),
        gora_calibration_steps=int(
            adapter_table.get("gora_calibration_steps", 64)
        ),
        gora_min_rank=int(adapter_table.get("gora_min_rank", 0)),
        gora_max_rank=int(adapter_table.get("gora_max_rank", 0)),
        gora_stable_gamma=float(
            adapter_table.get("gora_stable_gamma", 0.05)
        ),
        tc_gate_hidden_dim=int(adapter_table.get("tc_gate_hidden_dim", 8)),
        timestep_band_min=float(adapter_table.get("timestep_band_min", 0.0)),
        timestep_band_max=float(adapter_table.get("timestep_band_max", 1.0)),
        condenser_rank=int(adapter_table.get("condenser_rank", 0)),
        condenser_alpha=float(adapter_table.get("condenser_alpha", 0.0)),
        moe_adapter_basis_mode=adapter_table.get("moe_adapter_basis_mode", "per_expert"),
        train_router=(
            None
            if adapter_table.get("train_router", None) is None
            else bool(adapter_table.get("train_router"))
        ),
    )
    if bool(model.params.moe_chain_of_experts) and (
        str(adapter.type).strip().lower() != "lora"
    ):
        raise ConfigError(
            "model.params.moe_chain_of_experts requires adapter.type='lora'."
        )
    if adapter.condenser_rank < 0:
        raise ConfigError("adapter.condenser_rank must be >= 0.")
    if adapter.posthoc_rank_compression not in {"off", "para"}:
        raise ConfigError(
            "adapter.posthoc_rank_compression must be 'off' (default) "
            "or 'para'."
        )
    if (
        adapter.posthoc_rank_compression == "para"
        and adapter.type.strip().lower() != "lora"
    ):
        raise ConfigError(
            "adapter.posthoc_rank_compression='para' requires "
            "adapter.type='lora'."
        )
    if adapter.expert_tensor_lora_backend not in {"weight_space", "activation"}:
        raise ConfigError(
            "adapter.expert_tensor_lora_backend must be 'weight_space' or "
            "'activation'."
        )
    if adapter.rank_budget < 0:
        raise ConfigError("adapter.rank_budget must be >= 0.")
    for pattern, value in rank_pattern_raw.items():
        if isinstance(value, bool) or not str(pattern).strip() or int(value) <= 0:
            raise ConfigError(
                "adapter.rank_pattern keys must be non-empty and values must be > 0."
            )
    for pattern, value in alpha_pattern_raw.items():
        resolved = float(value)
        if (
            isinstance(value, bool)
            or not str(pattern).strip()
            or not math.isfinite(resolved)
            or resolved <= 0.0
        ):
            raise ConfigError(
                "adapter.alpha_pattern keys must be non-empty and values must be "
                "finite and > 0."
            )
    if adapter.condenser_alpha < 0.0:
        raise ConfigError("adapter.condenser_alpha must be >= 0.")
    if not (
        math.isfinite(adapter.lora_parameter_dropout)
        and 0.0 <= adapter.lora_parameter_dropout < 1.0
    ):
        raise ConfigError(
            "adapter.lora_parameter_dropout must be finite and in [0, 1)."
        )
    if adapter.expert_selection not in {
        "all",
        "routing_topk",
        "moe_sieve",
        "esft_gate",
        "esft_token",
    }:
        raise ConfigError(
            "adapter.expert_selection must be 'all', 'routing_topk', 'moe_sieve', "
            "'esft_gate', or 'esft_token'."
        )
    if type(adapter.sieve_warmup_steps) is not int or adapter.sieve_warmup_steps < 1:
        raise ConfigError("adapter.sieve_warmup_steps must be a positive integer.")
    if adapter.expert_selection == "moe_sieve":
        if adapter.type != "lora" or adapter.perft_e_enabled or adapter.ladder_side_enabled:
            raise ConfigError("moe_sieve requires standalone routed expert LoRA.")
        if "sparse_expert_export" in adapter_table and not adapter.sparse_expert_export:
            raise ConfigError("moe_sieve requires sparse_expert_export.")
        adapter.sparse_expert_export = True
    if adapter.expert_selection in {"routing_topk", "moe_sieve"}:
        if not (0.0 < adapter.expert_topk_fraction <= 1.0):
            raise ConfigError(
                "adapter.expert_topk_fraction must be in (0, 1]."
            )
        if adapter.expert_calibration_steps < 1:
            raise ConfigError(
                "adapter.expert_calibration_steps must be >= 1."
            )
    if not (
        math.isfinite(adapter.esft_selection_mass)
        and 0.0 < adapter.esft_selection_mass <= 1.0
    ):
        raise ConfigError(
            "adapter.esft_selection_mass must be finite and in (0, 1]."
        )
    if adapter.esft_calibration_samples < 1:
        raise ConfigError("adapter.esft_calibration_samples must be >= 1.")
    if adapter.perft_e_experts < 0:
        raise ConfigError("adapter.perft_e_experts must be >= 0.")
    if adapter.perft_e_top_k < 1:
        raise ConfigError("adapter.perft_e_top_k must be >= 1.")
    if adapter.perft_e_rank < 1:
        raise ConfigError("adapter.perft_e_rank must be >= 1.")
    if adapter.perft_e_enabled:
        if adapter.perft_e_experts < 1:
            raise ConfigError("adapter.perft_e_experts must be >= 1 when perft_e_enabled=true.")
        if adapter.perft_e_top_k > adapter.perft_e_experts:
            raise ConfigError("adapter.perft_e_top_k must be <= adapter.perft_e_experts.")
        if str(adapter.type).strip().lower() != "lora":
            raise ConfigError("adapter.perft_e_enabled=true requires adapter.type='lora'.")
    if not adapter.ladder_side_enabled:
        if (
            adapter.ladder_side_mode != "standalone"
            or adapter.ladder_side_dim != 256
            or adapter.ladder_side_stride != 1
            or adapter.ladder_side_dropout != 0.0
        ):
            raise ConfigError(
                "Non-default adapter.ladder_side_* fields require adapter.ladder_side_enabled=true."
            )
    else:
        if adapter.ladder_side_mode not in {"standalone", "combined"}:
            raise ConfigError(
                "adapter.ladder_side_mode must be 'standalone' or 'combined'."
            )
        if adapter.ladder_side_dim < 1:
            raise ConfigError("adapter.ladder_side_dim must be >= 1.")
        if adapter.ladder_side_stride < 1:
            raise ConfigError("adapter.ladder_side_stride must be >= 1.")
        if not math.isfinite(adapter.ladder_side_dropout) or not (
            0.0 <= adapter.ladder_side_dropout < 1.0
        ):
            raise ConfigError("adapter.ladder_side_dropout must be finite and in [0, 1).")
        if str(adapter.type).strip().lower() != "lora":
            raise ConfigError("adapter.ladder_side_enabled=true requires adapter.type='lora'.")
        if bool(adapter.perft_e_enabled):
            raise ConfigError("adapter.ladder_side_enabled=true is incompatible with adapter.perft_e_enabled=true.")
        if str(adapter.expert_selection).strip().lower() != "all":
            raise ConfigError("adapter.ladder_side_enabled=true is incompatible with selected_expert LoRA.")
        if bool(getattr(adapter, "use_dora", False)):
            raise ConfigError("adapter.ladder_side_enabled=true is incompatible with DoRA.")
        if str(training.objective).strip().lower() == "videorepa" and adapter.ladder_side_mode == "standalone":
            raise ConfigError(
                "Standalone Ladder Side-Tuning is incompatible with training.objective='videorepa'."
            )
        if (
            bool(training.activation_compression)
            or bool(optimizer.in_backward_expert_step)
            or training.fp4_training_recipe != "off"
        ):
            raise ConfigError(
                "adapter.ladder_side_enabled=true is incompatible with activation_compression, "
                "in_backward_expert_step, or fp4_training_recipe."
            )
    return adapter


def _validate_objective_and_adapter(training: TrainingSection, adapter: AdapterConfig) -> None:
    obj_name = str(training.objective).strip().lower()
    offline_objs = {"dpo_offline", "offline_teacher_distill", "videorepa"}
    if obj_name != "dpo_offline" and training.dpo_beta != 100.0:
        raise ConfigError("training.dpo_beta requires training.objective='dpo_offline'.")
    if not math.isfinite(training.dpo_beta) or training.dpo_beta <= 0.0:
        raise ConfigError("training.dpo_beta must be finite and > 0.")
    if obj_name != "videorepa" and (
        training.videorepa_weight != 0.0
        or training.videorepa_layer_index != -1
        or training.videorepa_projector_dim != 0
    ):
        raise ConfigError(
            "training.videorepa_* fields require training.objective='videorepa'."
        )
    if obj_name == "videorepa":
        if not math.isfinite(training.videorepa_weight) or training.videorepa_weight <= 0.0:
            raise ConfigError(
                "training.objective='videorepa' requires training.videorepa_weight > 0."
            )
        if training.videorepa_projector_dim < 0:
            raise ConfigError("training.videorepa_projector_dim must be >= 0.")
        if training.videorepa_layer_index < -1:
            raise ConfigError("training.videorepa_layer_index must be >= -1.")
    if obj_name != "velocity_diff" and (
        training.velocity_diff_manifest != ""
        or training.velocity_diff_ref_mode != "precompute"
        or training.velocity_diff_ref_cache_path != ""
        or training.velocity_diff_alpha != 1.0
        or training.velocity_diff_alpha_schedule != "constant"
        or training.velocity_diff_delta_clip_norm != 0.0
        or training.velocity_diff_modality_mask != "all"
    ):
        raise ConfigError(
            "training.velocity_diff_* fields require training.objective='velocity_diff'."
        )
    if obj_name == "velocity_diff":
        if not training.velocity_diff_manifest.strip():
            raise ConfigError(
                "training.objective='velocity_diff' requires training.velocity_diff_manifest."
            )
        if training.velocity_diff_ref_mode not in {"precompute", "adapter_toggle"}:
            raise ConfigError(
                "training.velocity_diff_ref_mode must be 'precompute' or 'adapter_toggle'."
            )
        if (
            training.velocity_diff_ref_mode == "precompute"
            and not training.velocity_diff_ref_cache_path.strip()
        ):
            raise ConfigError(
                "training.velocity_diff_ref_mode='precompute' requires training.velocity_diff_ref_cache_path."
            )
        if (
            training.velocity_diff_ref_mode == "adapter_toggle"
            and training.velocity_diff_ref_cache_path.strip()
        ):
            raise ConfigError(
                "training.velocity_diff_ref_mode='adapter_toggle' forbids training.velocity_diff_ref_cache_path."
            )
        if training.velocity_diff_alpha_schedule not in {
            "constant",
            "linear_t",
            "cosine_high_t",
            "bandpass",
        }:
            raise ConfigError(
                "training.velocity_diff_alpha_schedule must be constant, linear_t, cosine_high_t, or bandpass."
            )
        if training.velocity_diff_modality_mask not in {"all", "video_only"}:
            raise ConfigError(
                "training.velocity_diff_modality_mask must be 'all' or 'video_only'."
            )
        if (
            not math.isfinite(training.velocity_diff_alpha)
        ):
            raise ConfigError(
                "training.velocity_diff_alpha must be finite."
            )
        if (
            not math.isfinite(training.velocity_diff_delta_clip_norm)
            or training.velocity_diff_delta_clip_norm < 0.0
        ):
            raise ConfigError(
                "training.velocity_diff_delta_clip_norm must be finite and >= 0."
            )
    if obj_name in offline_objs and not training.offline_cache_path.strip():
        raise ConfigError(
            f"training.objective='{obj_name}' requires training.offline_cache_path."
        )
    if obj_name not in offline_objs and training.offline_cache_path.strip():
        raise ConfigError(
            "training.offline_cache_path requires training.objective in "
            "('dpo_offline', 'offline_teacher_distill', 'videorepa')."
        )
    if adapter.timestep_rank_schedule not in {"none", "tlora", "tc_gate"}:
        raise ConfigError(
            "adapter.timestep_rank_schedule must be 'none', 'tlora' or "
            "'tc_gate'."
        )
    if adapter.tc_gate_hidden_dim < 1:
        raise ConfigError("adapter.tc_gate_hidden_dim must be >= 1.")
    if not (0.0 < adapter.timestep_rank_min_fraction <= 1.0):
        raise ConfigError(
            "adapter.timestep_rank_min_fraction must be in (0, 1]."
        )
    if not adapter.lora_init:
        raise ConfigError(
            "adapter.lora_init must name a registered LoRA initializer."
        )
    if adapter.eva_calibration_steps < 2:
        raise ConfigError("adapter.eva_calibration_steps must be >= 2.")
    if adapter.eva_samples_per_target < 1:
        raise ConfigError("adapter.eva_samples_per_target must be >= 1.")
    if not (0.0 < adapter.eva_convergence_threshold <= 1.0):
        raise ConfigError(
            "adapter.eva_convergence_threshold must be in (0, 1]."
        )
    if adapter.gora_calibration_steps < 1:
        raise ConfigError("adapter.gora_calibration_steps must be >= 1.")
    if adapter.gora_min_rank < 0:
        raise ConfigError("adapter.gora_min_rank must be >= 0.")
    if adapter.gora_max_rank < 0:
        raise ConfigError("adapter.gora_max_rank must be >= 0.")
    if (
        adapter.gora_min_rank > 0
        and adapter.gora_max_rank > 0
        and adapter.gora_max_rank < adapter.gora_min_rank
    ):
        raise ConfigError(
            "adapter.gora_max_rank must be zero or >= gora_min_rank."
        )
    if not (
        math.isfinite(adapter.gora_stable_gamma)
        and adapter.gora_stable_gamma > 0.0
    ):
        raise ConfigError(
            "adapter.gora_stable_gamma must be finite and > 0."
        )
    if adapter.use_lora_fa and (
        adapter.rank_dropout > 0.0
        or adapter.lora_parameter_dropout > 0.0
        or adapter.timestep_rank_schedule != "none"
        or adapter.timestep_band_min != 0.0
        or adapter.timestep_band_max != 1.0
    ):
        raise ConfigError(
            "adapter.use_lora_fa cannot be combined with LoRA dropout or "
            "timestep rank masks because LoRA-FA requires a fixed A "
            "projection and fixed B factor."
        )
    if not (
        0.0 <= adapter.timestep_band_min
        and adapter.timestep_band_min < adapter.timestep_band_max
        and adapter.timestep_band_max <= 1.0
    ):
        raise ConfigError(
            "adapter timestep band requires 0 <= timestep_band_min < "
            "timestep_band_max <= 1."
        )


def _parse_dataset(payload: dict[str, Any]) -> DatasetConfig:
    dataset_table = _expect_table("dataset", payload.get("dataset", {}))
    dataset_allowed = {
        "path",
        "cache_path",
        "auto_preprocess_cache",
        "preprocess_raw_media_to_pt",
        "max_cache_skip_ratio",
        "split_seed",
        "train_ratio",
        "val_ratio",
        "test_ratio",
        "usage_mode",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
        "cache_mode",
        "cache_compression",
        "fp8_text_encoder",
        "clips_per_video",
        "tag_shuffle_variants",
        "online_tag_shuffle",
        "online_tag_shuffle_dropout",
        "online_tag_shuffle_keep_first_n_tags",
        "online_temporal_resampling",
        "partial_recovery",
        "mask_extension",
        "caption_format",
        "enable_bucketing",
        "bucket_resolutions",
        "bucket_base_resolution",
        "frame_buckets",
        "bucket_resize_mode",
        "bucket_round_to",
        "moe_routing",
    }
    _forbid_unknown("dataset", dataset_table, dataset_allowed)
    caption_format = str(dataset_table.get("caption_format", "raw")).strip().lower()
    if not caption_format:
        raise ConfigError(
            "dataset.caption_format must be a non-empty provider-owned format name."
        )
    moe_routing_table = _expect_table(
        "dataset.moe_routing", dataset_table.get("moe_routing", {})
    )
    moe_routing_allowed = {
        "specialization_mode",
        "domain_metadata_key",
        "expert_affinity",
        "routing_prior_weight",
        "router_warmup_steps",
    }
    if "allow_unassigned_domains" in moe_routing_table:
        raise ConfigError(
            "Config key 'dataset.moe_routing.allow_unassigned_domains' was "
            "removed; it was never consumed. Remove it from your config."
        )
    _forbid_unknown(
        "dataset.moe_routing", moe_routing_table, moe_routing_allowed
    )
    expert_affinity_raw = moe_routing_table.get("expert_affinity", {})
    if not isinstance(expert_affinity_raw, dict):
        raise ConfigError(
            "Expected table at 'dataset.moe_routing.expert_affinity'."
        )
    expert_affinity: dict[str, list[int]] = {}
    for domain, expert_ids in expert_affinity_raw.items():
        if not isinstance(expert_ids, list):
            raise ConfigError(
                "dataset.moe_routing.expert_affinity values must be arrays "
                f"of expert ids; domain '{domain}' is not an array."
            )
        expert_affinity[str(domain)] = [int(value) for value in expert_ids]

    dataset_path = _validate_no_control_path(
        "dataset.path", str(dataset_table.get("path", "./data"))
    )
    cache_path = _validate_no_control_path(
        "dataset.cache_path", str(dataset_table.get("cache_path", "./cache/dataset_cache.pt"))
    )
    dataset = DatasetConfig(
        path=dataset_path,
        cache_path=cache_path,
        auto_preprocess_cache=bool(
            dataset_table.get("auto_preprocess_cache", False)
        ),
        preprocess_raw_media_to_pt=bool(
            dataset_table.get("preprocess_raw_media_to_pt", False)
        ),
        max_cache_skip_ratio=float(dataset_table.get("max_cache_skip_ratio", 0.2)),
        split_seed=int(dataset_table.get("split_seed", 42)),
        train_ratio=float(dataset_table.get("train_ratio", 0.8)),
        val_ratio=float(dataset_table.get("val_ratio", 0.1)),
        test_ratio=float(dataset_table.get("test_ratio", 0.1)),
        usage_mode=str(dataset_table.get("usage_mode", "internal")),
        num_workers=int(dataset_table.get("num_workers", 0)),
        prefetch_factor=int(dataset_table.get("prefetch_factor", 2)),
        persistent_workers=bool(dataset_table.get("persistent_workers", True)),
        cache_mode=str(dataset_table.get("cache_mode", "disk")),
        cache_compression=str(dataset_table.get("cache_compression", "none")),
        fp8_text_encoder=bool(dataset_table.get("fp8_text_encoder", False)),
        clips_per_video=int(dataset_table.get("clips_per_video", 1)),
        tag_shuffle_variants=int(dataset_table.get("tag_shuffle_variants", 1)),
        online_tag_shuffle=bool(dataset_table.get("online_tag_shuffle", False)),
        online_tag_shuffle_dropout=float(
            dataset_table.get("online_tag_shuffle_dropout", 0.0)
        ),
        online_tag_shuffle_keep_first_n_tags=int(
            dataset_table.get("online_tag_shuffle_keep_first_n_tags", 1)
        ),
        online_temporal_resampling=bool(
            dataset_table.get("online_temporal_resampling", False)
        ),
        partial_recovery=bool(dataset_table.get("partial_recovery", True)),
        mask_extension=str(dataset_table.get("mask_extension", ".mask.pt")),
        caption_format=caption_format,
        enable_bucketing=bool(dataset_table.get("enable_bucketing", False)),
        bucket_resolutions=[str(v) for v in dataset_table.get("bucket_resolutions", [])],
        bucket_base_resolution=int(dataset_table.get("bucket_base_resolution", 512)),
        frame_buckets=[
            _require_strict_int(v, "dataset.frame_buckets")
            for v in dataset_table.get("frame_buckets", [33])
        ],
        bucket_resize_mode=str(dataset_table.get("bucket_resize_mode", "resize_crop")),
        bucket_round_to=int(dataset_table.get("bucket_round_to", 16)),
        moe_routing=MoEDatasetRoutingConfig(
            specialization_mode=str(
                moe_routing_table.get("specialization_mode", "emergent")
            ),
            domain_metadata_key=str(
                moe_routing_table.get("domain_metadata_key", "")
            ),
            expert_affinity=expert_affinity,
            routing_prior_weight=float(
                moe_routing_table.get("routing_prior_weight", 0.0)
            ),
            router_warmup_steps=int(
                moe_routing_table.get("router_warmup_steps", 0)
            ),
        ),
    )
    return dataset


def _parse_logging_and_compliance(
    payload: dict[str, Any],
) -> tuple[LoggingConfig, ComplianceConfig]:
    logging_table = _expect_table("logging", payload.get("logging", {}))
    logging_allowed = {
        "output_dir",
        "save_every_n_steps",
        "async_checkpoint",
        "async_checkpoint_pinned",
        "async_checkpoint_max_gib",
        "tensorboard",
        "sample_every_n_steps",
        "sample_prompt",
        "sample_seed",
        "sample_prompts",
        "sample_seeds",
        "sample_blocks_to_swap",
        "sample_cfg_scale",
        "sample_negative_prompt",
        "sample_solver",
        "sample_resolution",
        "sample_frame_count",
        "wandb",
        "wandb_project",
        "wandb_run_name",
    }
    _forbid_unknown("logging", logging_table, logging_allowed)
    compliance_table = _expect_table("compliance", payload.get("compliance", {}))
    compliance_allowed = {
        "enabled",
        "require_provenance",
        "require_rights_attestation",
    }
    _forbid_unknown("compliance", compliance_table, compliance_allowed)
    output_dir = _validate_no_control_path(
        "logging.output_dir", str(logging_table.get("output_dir", "./outputs"))
    )
    sample_prompts_raw = logging_table.get("sample_prompts", [])
    if not isinstance(sample_prompts_raw, list):
        raise ConfigError("Expected array at 'logging.sample_prompts'.")
    sample_seeds_raw = logging_table.get("sample_seeds", [])
    if not isinstance(sample_seeds_raw, list):
        raise ConfigError("Expected array at 'logging.sample_seeds'.")
    pinned_snapshot = logging_table.get("async_checkpoint_pinned", False)
    if type(pinned_snapshot) is not bool or (pinned_snapshot and logging_table.get("async_checkpoint") is not True):
        raise ConfigError("logging.async_checkpoint_pinned requires a boolean and async_checkpoint when enabled.")
    logging_cfg = LoggingConfig(
        output_dir=output_dir,
        save_every_n_steps=int(logging_table.get("save_every_n_steps", 50)),
        async_checkpoint=bool(logging_table.get("async_checkpoint", False)),
        async_checkpoint_pinned=pinned_snapshot,
        async_checkpoint_max_gib=float(
            logging_table.get("async_checkpoint_max_gib", 0.0)
        ),
        tensorboard=bool(logging_table.get("tensorboard", False)),
        sample_every_n_steps=int(logging_table.get("sample_every_n_steps", 0)),
        sample_prompt=str(logging_table.get("sample_prompt", "a cat walking")),
        sample_seed=int(logging_table.get("sample_seed", 42)),
        sample_prompts=[str(v) for v in sample_prompts_raw],
        sample_seeds=[int(v) for v in sample_seeds_raw],
        sample_blocks_to_swap=int(logging_table.get("sample_blocks_to_swap", -1)),
        sample_cfg_scale=float(logging_table.get("sample_cfg_scale", 7.5)),
        sample_negative_prompt=str(logging_table.get("sample_negative_prompt", "")),
        sample_solver=str(logging_table.get("sample_solver", "euler")),
        sample_resolution=str(logging_table.get("sample_resolution", "smallest_bucket")),
        sample_frame_count=int(logging_table.get("sample_frame_count", 16)),
        wandb=bool(logging_table.get("wandb", False)),
        wandb_project=str(logging_table.get("wandb_project", "mirai")),
        wandb_run_name=str(logging_table.get("wandb_run_name", "")),
    )
    compliance_cfg = ComplianceConfig(
        enabled=bool(compliance_table.get("enabled", False)),
        require_provenance=bool(compliance_table.get("require_provenance", True)),
        require_rights_attestation=bool(
            compliance_table.get("require_rights_attestation", True)
        ),
    )
    return logging_cfg, compliance_cfg


def _validate_stack(training, adapter, optimizer):
    if adapter.moe_adapter_basis_mode not in ("per_expert", "shared_a"):
        raise ConfigError("adapter.moe_adapter_basis_mode must be per_expert or shared_a.")
    if type(training.expert_major_grad_accum) is not bool:
        raise ConfigError("training.expert_major_grad_accum must be bool.")
    if type(optimizer.zenflow_async_offload) is not bool:
        raise ConfigError("optimizer.zenflow_async_offload must be bool.")
    interval = optimizer.zenflow_cold_update_interval
    if type(interval) is not int or interval < 1:
        raise ConfigError("optimizer.zenflow_cold_update_interval must be an integer >= 1.")
    for key, value, low, high in (
        ("training.router_drift_control_weight", training.router_drift_control_weight, 0, float("inf")),
        ("training.router_drift_control_ema_decay", training.router_drift_control_ema_decay, 0, 1),
    ):
        if type(value) not in (int, float) or not low <= value < high:
            raise ConfigError(f"{key} must be >= {low} and < {high}.")
    fraction = optimizer.zenflow_hot_expert_fraction
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ConfigError("optimizer.zenflow_hot_expert_fraction must be > 0 and <= 1.")


SCALED_MM_REQUIREMENTS = (
    ("moe_expert_autograd", "standard"), ("moe_routed_gemm", "disabled"),
    ("moe_fused_gated_mlp", False), ("sharq_activation_decomp", False),
    ("quant_grid_rotation_mode", "off"), ("moe_packed_backward", "reference"),
    ("moe_activation_quant", "none"),
)
SHARED_A_INCOMPATIBLE_INITS = frozenset({"loftq", "pissa", "eva", "gora", "lora_ga"})


def validate_video_execution(training, memory) -> None:
    for section, key, value in (
        ("training", "fused_dit_block", training.fused_dit_block),
        ("memory", "moe_permutation_elision", memory.moe_permutation_elision),
        ("memory", "moe_tile_skip_null_experts", memory.moe_tile_skip_null_experts),
    ):
        if type(value) is not bool:
            raise ConfigError(f"{section}.{key} must be a boolean.")
    mode = training.sparse_video_attention_train_mode
    if mode not in ("none", "radial", "sla", "vsa_flex"):
        raise ConfigError("training.sparse_video_attention_train_mode must be none, radial, sla or vsa_flex.")
    for key, lower in (("sparse_video_attention_density", 0), ("sla_linear_weight", 0)):
        value = getattr(training, key)
        if type(value) not in (int, float) or not lower <= value <= 1 or (
            value == 0 and key == "sparse_video_attention_density"
        ):
            raise ConfigError(f"training.{key} must be in [0, 1] with strictly positive density.")
    if mode != "none":
        for key in ("lazy_sparse_attention_backward", "maskdit_mask_ratio"):
            if getattr(training, key):
                raise ConfigError(f"training.sparse_video_attention_train_mode conflicts with training.{key}.")
    precision = memory.frozen_weight_backward_precision
    label = "memory.frozen_weight_backward_precision"
    if precision == "bf16":
        return
    if precision not in ("fp8_scaled_mm", "nvfp4_scaled_mm"):
        raise ConfigError(f"{label} must be bf16, fp8_scaled_mm or nvfp4_scaled_mm.")
    fp8 = precision == "fp8_scaled_mm"
    allowed = ("", "auto", "sm120_fp8_dx") if fp8 else ("", "auto")
    if memory.moe_gemm_backend_dx.strip().lower() not in allowed:
        raise ConfigError(f"{label} conflicts with memory.moe_gemm_backend_dx.")
    formats = ("fp8", "nvfp4") if fp8 else ("nvfp4",)
    if memory.frozen_weight_quantization not in formats:
        raise ConfigError(f"{label} requires memory.frozen_weight_quantization in {formats}.")
    for key, required in SCALED_MM_REQUIREMENTS:
        if getattr(memory, key) != required:
            raise ConfigError(f"{label} requires memory.{key}={required!r}.")


def _parse_memory(memory_table: dict[str, Any], model: ModelConfig) -> MemoryConfig:
    if not isinstance(memory_table.get("sharq_activation_decomp", False), bool):
        raise ConfigError("memory.sharq_activation_decomp must be a boolean.")
    if not isinstance(memory_table.get("expert_fused_iq1", False), bool):
        raise ConfigError("memory.expert_fused_iq1 must be a boolean.")
    if not isinstance(memory_table.get("packed_bitplane_streaming", False), bool):
        raise ConfigError("memory.packed_bitplane_streaming must be a boolean.")
    if type(memory_table.get("pytorch_grouped_mm_dw", False)) is not bool:
        raise ConfigError("memory.pytorch_grouped_mm_dw must be a boolean.")
    if type(memory_table.get("pytorch_scaled_addmm", False)) is not bool:
        raise ConfigError("memory.pytorch_scaled_addmm must be a boolean.")
    for field_name in (
        "packed_stream_gds_batch_depth",
        "packed_stream_gds_vram_lookahead_slots",
    ):
        if type(memory_table.get(field_name, 0)) is not int:
            raise ConfigError(f"memory.{field_name} must be an integer.")
    if type(memory_table.get("packed_stream_gds_allow_compat", False)) is not bool:
        raise ConfigError("memory.packed_stream_gds_allow_compat must be a boolean.")
    if type(memory_table.get("expert_ptq_rare_audit", False)) is not bool:
        raise ConfigError("memory.expert_ptq_rare_audit must be a boolean.")
    if (
        type(memory_table.get("expert_ptq_min_calibration_tokens", 0)) is not int
        or memory_table.get("expert_ptq_min_calibration_tokens", 0) < 0
    ):
        raise ConfigError("memory.expert_ptq_min_calibration_tokens must be a non-negative integer.")
    tape_sac_recompute_moe_act = memory_table.get("tape_sac_recompute_moe_act", False)
    if type(tape_sac_recompute_moe_act) is not bool:
        raise ConfigError("memory.tape_sac_recompute_moe_act must be a boolean.")
    cudagraph_partition_memory_budget = memory_table.get(
        "cudagraph_partition_memory_budget", 0
    )
    if (
        type(cudagraph_partition_memory_budget) is not int
        or cudagraph_partition_memory_budget < 0
    ):
        raise ConfigError(
            "memory.cudagraph_partition_memory_budget must be a "
            "nonnegative integer."
        )
    memory_allowed = {
        "hardware_policy",
        "activation_checkpointing_policy",
        "tape_sac_budget_gib",
        "tape_sac_recompute_moe_act",
        "tape_sac_reload_cost_ms_per_gb",
        "tape_sac_layer_profile_path",
        "expert_prefetch_predictor_mode",
        "tape_sac_dependency_search",
        "frozen_weight_quantization",
        "non_expert_quantization",
        "nvfp4_scale_rule",
        "frozen_weight_quantization_strategy",
        "refiner_frozen_weight_quantization",
        "frozen_weight_packed_state_path",
        "expert_precision_plan_path",
        "expert_ptq_rare_audit",
        "expert_ptq_min_calibration_tokens",
        "expert_input_scale_path",
        "expert_structured_sparsity",
        "expert_fused_iq1",
        "quantization_block_size",
        "weight_residency_strategy",
        "stream_disk_keep_blocks_resident",
        "packed_pinned_host_layers",
        "packed_host_ring_slots",
        "packed_vram_resident_layers",
        "packed_vram_budget_gib",
        "stream_disk_direct_shards",
        "expert_weight_access",
        "expert_dequant_chunk_size",
        "expert_device_cache_gib",
        "expert_device_cache_policy",
        "expert_device_cache_hysteresis_ratio",
        "expert_device_cache_hysteresis_margin",
        "expert_device_cache_hot_fraction",
        "expert_device_cache_cost_profile_path",
        "expert_cpu_offload_policy",
        "expert_cpu_roofline_profile_path",
        "expert_cpu_fp8_library_path",
        "microbatch_weight_cache",
        "microbatch_weight_cache_gib",
        "expert_transfer_profile_path",
        "device_residency_budget_gib",
        "unified_paged_vram_pool",
        "unified_paged_vram_pool_training",
        "unified_paged_vram_direct_fp4",
        "unified_paged_vram_pool_gib",
        "quantize_experts_on_load",
        "router_quantization",
        "router_quantization_calibration_path",
        "moe_kernel_backend",
        "flashinfer_graph_max_tokens",
        "cuda_memory_fraction",
        "dual_orientation_packed_backward",
        "dual_orientation_host_budget_gib",
        "minimum_system_memory_gib",
        "block_swap_memory_check_interval_seconds",
        "max_pinned_host_gib",
        "trainable_parameter_offload",
        "packed_state_preload",
        "packed_stream_cache_gib",
        "packed_stream_backend",
        "packed_stream_gds_batch_depth",
        "packed_stream_gds_vram_lookahead_slots",
        "packed_stream_gds_allow_compat",
        "packed_stream_overlap_telemetry",
        "packed_stream_persistent_wave_arena",
        "packed_stream_zero_copy_reads",
        "packed_stream_cache_eviction",
        "packed_stream_cache_pin_layers",
        "packed_stream_share_host_runs",
        "packed_stream_cache_pinned_fraction",
        "packed_stream_lossless_pages",
        "moe_device_group_offsets",
        "packed_stream_prefetch_depth",
        "packed_stream_io_uring_flags",
        "packed_stream_write_combined_staging",
        "packed_stream_cuda_batch_copy",
        "packed_stream_backward_oracle_depth",
        "packed_stream_backward_budget_mib",
        "packed_stream_timestep_warmup_bins",
        "packed_stream_online_lookahead_rank",
        "packed_stream_adaptive_backward",
        "packed_bitplane_streaming",
        "moe_dispatch",
        "moe_dispatch_preprocess",
        "moe_dispatch_counting_sort",
        "moe_autotune_warmup_rows",
        "moe_gemm_backend",
        "moe_gemm_backend_forward",
        "frozen_weight_backward_precision",
        "moe_permutation_elision",
        "moe_tile_skip_null_experts",
        "moe_gemm_backend_dx",
        "moe_gemm_backend_dw",
        "sharq_activation_decomp",
        "sharq_selector",
        "quant_grid_rotation_mode",
        "moe_fused_gated_mlp",
        "moe_fused_gated_mlp_backend",
        "pytorch_grouped_mm_dw",
        "pytorch_scaled_addmm",
        "cudagraph_partition_memory_budget",
        "moe_routed_gemm",
        "moe_routed_gemm_tuning",
        "moe_routed_gemm_cache_path",
        "moe_routed_gemm_architecture",
        "moe_batched_dequant",
        "moe_pair_dequant",
        "moe_batched_gather",
        "moe_expert_autograd",
        "moe_activation_backend",
        "moe_packed_backward",
        "moe_activation_quant",
        "moe_packed_autotune_warmup",
        "moe_capture_packed_compute_island",
        "moe_packed_graph_ring_depth",
        "packed_shard_size_mb",
        "int8_workspace_mb",
        "block_residency_planner",
        "block_swap_prefetch_depth",
        "block_residency_priority",
        "block_swap_transfer_strategy",
        "block_swap_adaptive_budget",
        "block_swap_adaptive_target_free_gib",
        "residency_exclusive_vram_ram",
        "residency_unified_boundary_budget",
        "bitplane_routed_cuda",
        "bitplane_lut_dtype",
        "require_disk_streaming_budget",
        "packed_stream_per_layer_slot_quotas_path",
        "packed_stream_readv_slot_bank",
        "packed_stream_native_victim_select",
        "packed_stream_caller_worker",
    }
    _forbid_unknown("memory", memory_table, memory_allowed)

    frozen_weight_packed_state_path = _validate_no_control_path(
        "memory.frozen_weight_packed_state_path",
        str(memory_table.get("frozen_weight_packed_state_path", "")),
    )
    expert_precision_plan_path = _validate_no_control_path(
        "memory.expert_precision_plan_path",
        str(memory_table.get("expert_precision_plan_path", "")),
    )
    expert_input_scale_path = _validate_no_control_path(
        "memory.expert_input_scale_path",
        str(memory_table.get("expert_input_scale_path", "")),
    )
    graph_tokens = memory_table.get("flashinfer_graph_max_tokens", 0)
    if type(graph_tokens) is not int or not 0 <= graph_tokens <= 8192:
        raise ValueError("memory.flashinfer_graph_max_tokens must be an integer in [0, 8192].")
    # Resolve the canonical frozen-weight quantization selector.
    non_expert = str(memory_table.get("non_expert_quantization", "none")).strip().lower()
    if non_expert != "none" and model.type != "magi2-preview":
        raise ConfigError("memory.non_expert_quantization supports fp8 or nf4 only for MAGI-2 Preview.")
    _fwq_raw = str(memory_table.get("frozen_weight_quantization", "none")).strip().lower()
    _nvfp4_scale_rule = str(memory_table.get("nvfp4_scale_rule", "standard")).strip().lower()
    if _nvfp4_scale_rule not in {"standard", "4over6_mse", "4over6_mae", "tile16"}:
        raise ValueError("memory.nvfp4_scale_rule must be standard, 4over6_mse, 4over6_mae or tile16.")
    _fwq_allowed = {
        "",
        "none",
        "fp8",
        "int8",
        "int4",
        "nf4",
        "w4a8",
        "gguf_iq4",
        "gguf_iq3",
        "gguf_iq2",
        "gguf_iq1",
        "mxfp8_e4m3",
        "mxfp4",
        "nvfp4",
    }
    if _fwq_raw not in _fwq_allowed:
        raise ValueError(
            "memory.frozen_weight_quantization must be one of: "
            + ", ".join(sorted(v for v in _fwq_allowed if v))
            + f"; got {_fwq_raw!r}."
        )
    _refiner_fwq_raw = str(
        memory_table.get("refiner_frozen_weight_quantization", "")
    ).strip().lower()
    _refiner_fwq_allowed = _fwq_allowed - {"int4"}
    if _refiner_fwq_raw not in _refiner_fwq_allowed:
        raise ValueError(
            "memory.refiner_frozen_weight_quantization must be empty or one of: "
            + ", ".join(sorted(v for v in _refiner_fwq_allowed if v))
            + f"; got {_refiner_fwq_raw!r}."
        )
    if (
        _nvfp4_scale_rule != "standard"
        and _fwq_raw != "nvfp4"
        and _refiner_fwq_raw != "nvfp4"
        and not expert_precision_plan_path
    ):
        raise ValueError("memory.nvfp4_scale_rule requires NVFP4 weights or an expert precision plan.")
    _fwq_strategy = str(
        memory_table.get("frozen_weight_quantization_strategy", "disabled")
    ).strip().lower()
    memory_cfg = MemoryConfig(
        hardware_policy=str(memory_table.get("hardware_policy", "disabled")),
        activation_checkpointing_policy=str(memory_table.get("activation_checkpointing_policy", "none")).strip().lower(),
        tape_sac_budget_gib=float(memory_table.get("tape_sac_budget_gib", 0.0)),
        tape_sac_recompute_moe_act=tape_sac_recompute_moe_act,
        tape_sac_reload_cost_ms_per_gb=memory_table.get("tape_sac_reload_cost_ms_per_gb", 0.0),
        tape_sac_layer_profile_path=memory_table.get("tape_sac_layer_profile_path", ""),
        expert_prefetch_predictor_mode=memory_table.get("expert_prefetch_predictor_mode", "off"),
        tape_sac_dependency_search=memory_table.get("tape_sac_dependency_search", False),
        frozen_weight_quantization=_fwq_raw,
        non_expert_quantization=non_expert,
        nvfp4_scale_rule=_nvfp4_scale_rule,
        frozen_weight_quantization_strategy=_fwq_strategy,
        refiner_frozen_weight_quantization=_refiner_fwq_raw,
        frozen_weight_packed_state_path=frozen_weight_packed_state_path,
        expert_precision_plan_path=expert_precision_plan_path,
        expert_ptq_rare_audit=memory_table.get("expert_ptq_rare_audit", False),
        expert_ptq_min_calibration_tokens=memory_table.get(
            "expert_ptq_min_calibration_tokens", 0
        ),
        expert_input_scale_path=expert_input_scale_path,
        expert_structured_sparsity=str(
            memory_table.get("expert_structured_sparsity", "disabled")
        ),
        expert_fused_iq1=memory_table.get("expert_fused_iq1", False),
        quantization_block_size=int(memory_table.get("quantization_block_size", 64)),
        weight_residency_strategy=str(
            memory_table.get("weight_residency_strategy", "disabled")
        ),
        stream_disk_keep_blocks_resident=memory_table.get("stream_disk_keep_blocks_resident", False),
        packed_pinned_host_layers=memory_table.get("packed_pinned_host_layers"),
        packed_host_ring_slots=memory_table.get("packed_host_ring_slots", 2),
        packed_vram_resident_layers=memory_table.get("packed_vram_resident_layers", 0),
        packed_vram_budget_gib=memory_table.get("packed_vram_budget_gib", 0.0),
        stream_disk_direct_shards=memory_table.get("stream_disk_direct_shards", False),
        expert_weight_access=str(memory_table.get("expert_weight_access", "auto")),
        expert_dequant_chunk_size=int(
            memory_table.get("expert_dequant_chunk_size", 0)
        ),
        expert_device_cache_gib=float(
            memory_table.get("expert_device_cache_gib", 0.0)
        ),
        expert_device_cache_policy=str(
            memory_table.get("expert_device_cache_policy", "lru")
        ),
        expert_device_cache_hysteresis_ratio=memory_table.get("expert_device_cache_hysteresis_ratio", 1.0),
        expert_device_cache_hysteresis_margin=memory_table.get("expert_device_cache_hysteresis_margin", 0.0),
        expert_device_cache_hot_fraction=float(memory_table.get("expert_device_cache_hot_fraction", 0.5)),
        expert_device_cache_cost_profile_path=_validate_no_control_path(
            "memory.expert_device_cache_cost_profile_path",
            str(memory_table.get("expert_device_cache_cost_profile_path", "")),
        ),
        expert_cpu_offload_policy=str(memory_table.get("expert_cpu_offload_policy", "static_tokens")),
        expert_cpu_roofline_profile_path=_validate_no_control_path(
            "memory.expert_cpu_roofline_profile_path",
            str(memory_table.get("expert_cpu_roofline_profile_path", "")),
        ),
        expert_cpu_fp8_library_path=_validate_no_control_path(
            "memory.expert_cpu_fp8_library_path", str(memory_table.get("expert_cpu_fp8_library_path", "")),
        ),
        microbatch_weight_cache=bool(memory_table.get("microbatch_weight_cache", False)),
        microbatch_weight_cache_gib=float(memory_table.get("microbatch_weight_cache_gib", 0.0)),
        expert_transfer_profile_path=_validate_no_control_path(
            "memory.expert_transfer_profile_path",
            str(memory_table.get("expert_transfer_profile_path", "")),
        ),
        device_residency_budget_gib=float(
            memory_table.get("device_residency_budget_gib", 0.0)
        ),
        unified_paged_vram_pool=memory_table.get("unified_paged_vram_pool", False),
        unified_paged_vram_pool_training=memory_table.get("unified_paged_vram_pool_training", False),
        unified_paged_vram_direct_fp4=memory_table.get("unified_paged_vram_direct_fp4", False),
        unified_paged_vram_pool_gib=memory_table.get("unified_paged_vram_pool_gib", 0.0),
        quantize_experts_on_load=bool(
            memory_table.get("quantize_experts_on_load", False)
        ),
        router_quantization=str(memory_table.get("router_quantization", "disabled")),
        router_quantization_calibration_path=_validate_no_control_path(
            "memory.router_quantization_calibration_path",
            str(
                memory_table.get(
                    "router_quantization_calibration_path",
                    "",
                )
            ),
        ),
        moe_kernel_backend=str(memory_table.get("moe_kernel_backend", "auto")),
        flashinfer_graph_max_tokens=graph_tokens,
        cuda_memory_fraction=float(memory_table.get("cuda_memory_fraction", 1.0)),
        dual_orientation_packed_backward=memory_table.get("dual_orientation_packed_backward", False),
        dual_orientation_host_budget_gib=memory_table.get("dual_orientation_host_budget_gib", 0.0),
        minimum_system_memory_gib=float(
            memory_table.get("minimum_system_memory_gib", 0.0)
        ),
        block_swap_memory_check_interval_seconds=float(
            memory_table.get("block_swap_memory_check_interval_seconds", 0.0)
        ),
        max_pinned_host_gib=float(
            memory_table.get("max_pinned_host_gib", 12.0)
        ),
        trainable_parameter_offload=bool(
            memory_table.get("trainable_parameter_offload", False)
        ),
        packed_state_preload=str(
            memory_table.get("packed_state_preload", "pinned")
        ),
        packed_stream_cache_gib=float(
            memory_table.get("packed_stream_cache_gib", 0.0)
        ),
        packed_stream_backend=str(
            memory_table.get("packed_stream_backend", "staged")
        ),
        packed_stream_gds_batch_depth=memory_table.get("packed_stream_gds_batch_depth", 0),
        packed_stream_gds_vram_lookahead_slots=memory_table.get(
            "packed_stream_gds_vram_lookahead_slots", 0
        ),
        packed_stream_gds_allow_compat=memory_table.get("packed_stream_gds_allow_compat", False),
        packed_stream_overlap_telemetry=memory_table.get("packed_stream_overlap_telemetry", False),
        moe_device_group_offsets=memory_table.get("moe_device_group_offsets", False),
        packed_stream_persistent_wave_arena=memory_table.get("packed_stream_persistent_wave_arena", False),
        packed_stream_zero_copy_reads=memory_table.get("packed_stream_zero_copy_reads", False),
        packed_stream_cache_pin_layers=memory_table.get("packed_stream_cache_pin_layers", 0),
        packed_stream_cache_eviction=memory_table.get("packed_stream_cache_eviction", "lru"),
        bitplane_routed_cuda=memory_table.get("bitplane_routed_cuda", False),
        bitplane_lut_dtype=memory_table.get("bitplane_lut_dtype", "fp32"),
        require_disk_streaming_budget=memory_table.get("require_disk_streaming_budget", False),
        packed_stream_per_layer_slot_quotas_path=memory_table.get(
            "packed_stream_per_layer_slot_quotas_path", ""
        ),
        packed_stream_readv_slot_bank=memory_table.get("packed_stream_readv_slot_bank", False),
        packed_stream_native_victim_select=memory_table.get("packed_stream_native_victim_select", False),
        packed_stream_caller_worker=memory_table.get("packed_stream_caller_worker", False),
        packed_stream_cache_pinned_fraction=memory_table.get("packed_stream_cache_pinned_fraction", 0.0),
        packed_stream_lossless_pages=memory_table.get("packed_stream_lossless_pages", False),
        packed_stream_prefetch_depth=int(memory_table.get("packed_stream_prefetch_depth", 0)),
        packed_stream_io_uring_flags=[
            str(item).strip().lower()
            for item in (
                memory_table.get("packed_stream_io_uring_flags", ())
                if isinstance(memory_table.get("packed_stream_io_uring_flags", ()), (list, tuple))
                else (
                    [part for part in str(memory_table.get("packed_stream_io_uring_flags", "")).split(",") if part.strip()]
                    if isinstance(memory_table.get("packed_stream_io_uring_flags", ()), str)
                    else (_ for _ in ()).throw(
                        ConfigError("memory.packed_stream_io_uring_flags must be a list of flag names or comma-separated string.")
                    )
                )
            )
        ],
        packed_stream_write_combined_staging=bool(
            memory_table.get("packed_stream_write_combined_staging", False)
        ),
        packed_stream_cuda_batch_copy=bool(
            memory_table.get("packed_stream_cuda_batch_copy", False)
        ),
        packed_stream_backward_oracle_depth=memory_table.get(
            "packed_stream_backward_oracle_depth", 0
        ),
        packed_stream_backward_budget_mib=memory_table.get("packed_stream_backward_budget_mib", 0),
        packed_stream_adaptive_backward=memory_table.get("packed_stream_adaptive_backward", False),
        packed_stream_share_host_runs=memory_table.get("packed_stream_share_host_runs", False),
        packed_stream_timestep_warmup_bins=memory_table.get(
            "packed_stream_timestep_warmup_bins", 0
        ),
        packed_stream_online_lookahead_rank=memory_table.get(
            "packed_stream_online_lookahead_rank", 0
        ),
        packed_bitplane_streaming=memory_table.get("packed_bitplane_streaming", False),
        moe_dispatch=str(memory_table.get("moe_dispatch", "vectorized")),
        moe_dispatch_preprocess=str(
            memory_table.get("moe_dispatch_preprocess", "host")
        ),
        moe_dispatch_counting_sort=bool(
            memory_table.get("moe_dispatch_counting_sort", False)
        ),
        moe_autotune_warmup_rows=int(
            memory_table.get("moe_autotune_warmup_rows", 0)
        ),
        moe_gemm_backend=str(memory_table.get("moe_gemm_backend", "auto")),
        moe_gemm_backend_forward=str(
            memory_table.get("moe_gemm_backend_forward", "")
        ),
        frozen_weight_backward_precision=memory_table.get("frozen_weight_backward_precision", "bf16"),
        moe_permutation_elision=memory_table.get("moe_permutation_elision", False),
        moe_tile_skip_null_experts=memory_table.get("moe_tile_skip_null_experts", False),
        moe_gemm_backend_dx=str(memory_table.get("moe_gemm_backend_dx", "")),
        moe_gemm_backend_dw=str(memory_table.get("moe_gemm_backend_dw", "")),
        sharq_activation_decomp=memory_table.get("sharq_activation_decomp", False),
        sharq_selector=str(memory_table.get("sharq_selector", "element24")).strip().lower(),
        quant_grid_rotation_mode=str(memory_table.get("quant_grid_rotation_mode", "off")).strip().lower(),
        moe_fused_gated_mlp=bool(memory_table.get("moe_fused_gated_mlp", False)),
        moe_fused_gated_mlp_backend=str(memory_table.get("moe_fused_gated_mlp_backend", "reference")).strip().lower(),
        pytorch_grouped_mm_dw=memory_table.get("pytorch_grouped_mm_dw", False),
        pytorch_scaled_addmm=memory_table.get("pytorch_scaled_addmm", False),
        cudagraph_partition_memory_budget=cudagraph_partition_memory_budget,
        moe_routed_gemm=str(memory_table.get("moe_routed_gemm", "disabled")),
        moe_routed_gemm_tuning=str(
            memory_table.get("moe_routed_gemm_tuning", "off")
        ),
        moe_routed_gemm_cache_path=str(
            memory_table.get("moe_routed_gemm_cache_path", "")
        ),
        moe_routed_gemm_architecture=str(
            memory_table.get("moe_routed_gemm_architecture", "auto")
        ),
        moe_batched_dequant=bool(
            memory_table.get("moe_batched_dequant", True)
        ),
        moe_pair_dequant=bool(memory_table.get("moe_pair_dequant", True)),
        moe_batched_gather=bool(
            memory_table.get("moe_batched_gather", False)
        ),
        moe_expert_autograd=str(
            memory_table.get("moe_expert_autograd", "standard")
        ),
        moe_packed_backward=memory_table.get("moe_packed_backward", "reference"),
        moe_activation_quant=memory_table.get("moe_activation_quant", "none"),
        moe_packed_autotune_warmup=memory_table.get("moe_packed_autotune_warmup", False),
        moe_capture_packed_compute_island=memory_table.get("moe_capture_packed_compute_island", False),
        moe_packed_graph_ring_depth=memory_table.get("moe_packed_graph_ring_depth", 1),
        moe_activation_backend=str(
            memory_table.get("moe_activation_backend", "torch")
        ),
        packed_shard_size_mb=int(
            memory_table.get("packed_shard_size_mb", 2048)
        ),
        int8_workspace_mb=int(memory_table.get("int8_workspace_mb", 0)),
        block_residency_planner=str(
            memory_table.get("block_residency_planner", "uniform")
        ),
        block_swap_prefetch_depth=int(
            memory_table.get("block_swap_prefetch_depth", 1)
        ),
        block_residency_priority=str(
            memory_table.get("block_residency_priority", "index")
        ),
        block_swap_transfer_strategy=str(
            memory_table.get("block_swap_transfer_strategy", "per_tensor")
        ),
        block_swap_adaptive_budget=bool(
            memory_table.get("block_swap_adaptive_budget", False)
        ),
        block_swap_adaptive_target_free_gib=float(
            memory_table.get("block_swap_adaptive_target_free_gib", 0.0)
        ),
        residency_exclusive_vram_ram=bool(
            memory_table.get("residency_exclusive_vram_ram", False)
        ),
        residency_unified_boundary_budget=bool(
            memory_table.get("residency_unified_boundary_budget", False)
        ),
    )
    if not isinstance(memory_table.get("block_swap_adaptive_budget", False), bool):
        raise ConfigError("memory.block_swap_adaptive_budget must be a boolean.")
    adaptive_target = memory_table.get("block_swap_adaptive_target_free_gib", 0.0)
    if (
        isinstance(adaptive_target, bool)
        or not isinstance(adaptive_target, (int, float))
        or not math.isfinite(float(adaptive_target))
        or float(adaptive_target) < 0.0
    ):
        raise ConfigError("memory.block_swap_adaptive_target_free_gib must be a non-negative finite number.")
    if float(adaptive_target) > 0.0 and not memory_cfg.block_swap_adaptive_budget:
        raise ConfigError("memory.block_swap_adaptive_target_free_gib requires memory.block_swap_adaptive_budget=true.")
    if not isinstance(memory_table.get("residency_exclusive_vram_ram", False), bool):
        raise ConfigError("memory.residency_exclusive_vram_ram must be a boolean.")
    if not isinstance(memory_table.get("residency_unified_boundary_budget", False), bool):
        raise ConfigError("memory.residency_unified_boundary_budget must be a boolean.")
    if memory_cfg.tape_sac_recompute_moe_act and memory_cfg.activation_checkpointing_policy != "tape_sac":
        raise ConfigError(
            "memory.tape_sac_recompute_moe_act requires "
            "memory.activation_checkpointing_policy='tape_sac'."
        )
    memory_cfg.expert_cpu_offload_policy = memory_cfg.expert_cpu_offload_policy.strip().lower()
    if memory_cfg.expert_cpu_offload_policy not in {"static_tokens", "roofline"}:
        raise ConfigError("memory.expert_cpu_offload_policy must be static_tokens or roofline.")
    if bool(memory_cfg.expert_cpu_roofline_profile_path.strip()) != (
        memory_cfg.expert_cpu_offload_policy == "roofline"
    ):
        raise ConfigError("roofline requires a profile path; static_tokens requires an empty profile path.")
    if memory_cfg.expert_cpu_fp8_library_path.strip() and memory_cfg.expert_cpu_offload_policy != "roofline":
        raise ConfigError("memory.expert_cpu_fp8_library_path requires roofline scheduling.")
    return memory_cfg


def _validate_expert_cache(
    memory_cfg: MemoryConfig,
    inference: InferenceConfig,
    model: ModelConfig,
    training: TrainingSection,
    adapter: AdapterConfig,
) -> None:
    _cache_aware_mode = str(model.params.cache_aware_routing_mode).strip().lower()
    temporal_feature_cache = inference.temporal_expert_feature_cache
    learned_expert_prefetch = inference.learned_expert_prefetch
    spec_prefetch_path = inference.spec_prefetch_artifact_path
    recovery_path = inference.expert_miss_surrogate_path
    temporal_cpu_max_misses = inference.temporal_expert_cpu_max_misses
    cecar_predictor_path = inference.cecar_predictor_path
    expert_folding_mode = inference.expert_folding_mode
    inference_moe_token_chunk_size = inference.moe_token_chunk_size
    inference_blocks_to_swap = inference.blocks_to_swap
    temporal_lookahead = inference.temporal_expert_lookahead_layers
    cfg_mode = inference.cfg_mode
    inference_task = inference.task
    coupling_mode = inference.sparse_cache_coupling
    temporal_device_policy = memory_cfg.expert_device_cache_policy.strip().lower()
    from mirai.core.moe.runtime.specs import validate_cache_hysteresis

    try:
        validate_cache_hysteresis(
            memory_cfg.expert_device_cache_hysteresis_ratio, memory_cfg.expert_device_cache_hysteresis_margin,
            temporal_device_policy, memory_cfg.expert_device_cache_gib,
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    hot_fraction = memory_cfg.expert_device_cache_hot_fraction
    tier_profile = memory_cfg.expert_device_cache_cost_profile_path.strip()
    if not math.isfinite(hot_fraction) or not 0 < hot_fraction < 1:
        raise ConfigError("memory.expert_device_cache_hot_fraction must be finite and between 0 and 1.")
    if bool(tier_profile) != (temporal_device_policy == "mira_hot_stage"):
        raise ConfigError("mira_hot_stage requires a measured cost profile; other policies require an empty profile path.")
    if temporal_device_policy != "mira_hot_stage" and hot_fraction != 0.5:
        raise ConfigError("memory.expert_device_cache_hot_fraction requires mira_hot_stage.")
    if temporal_device_policy == "mira_hot_stage" and (temporal_feature_cache or learned_expert_prefetch):
        raise ConfigError("mira_hot_stage does not support feature reuse or learned prefetch.")
    if learned_expert_prefetch and (
        temporal_device_policy != "oled_temporal"
        or _cache_aware_mode not in {"joint_aux", "joint_spatiotemporal"}
    ):
        raise ConfigError("Learned expert prefetch requires oled_temporal and a joint auxiliary model configuration.")
    if spec_prefetch_path and (
        temporal_device_policy != "oled_temporal" or _cache_aware_mode != "off"
        or learned_expert_prefetch or temporal_feature_cache or temporal_cpu_max_misses
        or recovery_path or expert_folding_mode != "off" or inference_moe_token_chunk_size
        or cecar_predictor_path
    ):
        raise ConfigError("Speculative expert prefetch requires oled_temporal and excludes competing expert policies.")
    if memory_cfg.weight_residency_strategy.strip().lower() == "layer_pingpong":
        if adapter.ladder_side_enabled and adapter.ladder_side_mode != "standalone":
            raise ConfigError("layer_pingpong requires standalone ladder side tuning.")
        if (model.type != "magi2-preview" or memory_cfg.frozen_weight_quantization not in {"nf4", "nvfp4"}
                or not memory_cfg.frozen_weight_packed_state_path or memory_cfg.packed_vram_budget_gib
                or training.blocks_to_swap or inference_blocks_to_swap or training.compile
                or memory_cfg.moe_capture_packed_compute_island):
            raise ConfigError(
                "layer_pingpong requires MAGI-2 packed NVFP4 or NF4, blocks_to_swap=0, no VRAM budget, "
                "torch.compile or CUDA graph capture."
            )
    if temporal_lookahead == 2 and (
        temporal_device_policy != "oled_temporal" or learned_expert_prefetch or spec_prefetch_path
        or recovery_path or cecar_predictor_path or inference_moe_token_chunk_size
        or cfg_mode != "sequential" or inference_task != "text_to_video" or coupling_mode != "off"
        or memory_cfg.weight_residency_strategy.strip().lower() != "disabled"
    ):
        raise ConfigError(
            "inference.temporal_expert_lookahead_layers=2 requires oled_temporal route history, "
            "sequential text-to-video inference, disabled weight residency and no competing "
            "predictors, cache coupling, token chunking or miss recovery."
        )
    if temporal_cpu_max_misses and temporal_device_policy != "oled_temporal":
        raise ConfigError("inference.temporal_expert_cpu_max_misses requires oled_temporal weights.")
    if recovery_path and temporal_device_policy != "oled_temporal":
        raise ConfigError("Expert miss recovery requires oled_temporal weights.")
    if temporal_feature_cache or temporal_device_policy in {"oled_temporal", "mira_hot_stage"}:
        if temporal_feature_cache and temporal_device_policy not in {"lru", "oled_temporal"}:
            raise ConfigError(
                "inference.temporal_expert_feature_cache requires "
                "memory.expert_device_cache_policy='lru' or 'oled_temporal'."
            )
        if (
            not math.isfinite(memory_cfg.expert_device_cache_gib)
            or memory_cfg.expert_device_cache_gib < 0
            or (temporal_device_policy in {"oled_temporal", "mira_hot_stage"} and memory_cfg.expert_device_cache_gib <= 0)
        ):
            raise ConfigError(
                "memory.expert_device_cache_gib must be finite and nonnegative; "
                "'oled_temporal' requires a positive capacity."
            )
        if (temporal_feature_cache and temporal_device_policy == "lru"
                and memory_cfg.expert_device_cache_gib != 0):
            raise ConfigError(
                "inference.temporal_expert_feature_cache with 'lru' requires "
                "memory.expert_device_cache_gib=0."
            )
        if (
            memory_cfg.frozen_weight_quantization != "int8"
            or memory_cfg.expert_weight_access.strip().lower() != "chunked_dequant"
            or memory_cfg.expert_dequant_chunk_size < 2
            or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
            or bool(memory_cfg.expert_precision_plan_path.strip())
        ):
            raise ConfigError(
                "Temporal expert caching requires memory.frozen_weight_quantization='int8', "
                "memory.expert_weight_access='chunked_dequant', "
                "memory.expert_dequant_chunk_size >= 2, memory.moe_kernel_backend "
                "'auto' or 'torch', and an empty memory.expert_precision_plan_path."
            )


def _validate_training_memory(
    memory_cfg: MemoryConfig,
    model: ModelConfig,
    training: TrainingSection,
    adapter: AdapterConfig,
    optimizer: OptimizerConfig,
) -> None:
    from mirai.core.moe.runtime.specs import MOE_EXPERT_AUTOGRAD_MODES

    memory_cfg.moe_expert_autograd = memory_cfg.moe_expert_autograd.strip().lower()
    if memory_cfg.moe_expert_autograd not in MOE_EXPERT_AUTOGRAD_MODES:
        raise ConfigError("memory.moe_expert_autograd must be one of: " + ", ".join(MOE_EXPERT_AUTOGRAD_MODES) + ".")
    if memory_cfg.moe_expert_autograd == "relay_per_expert" and optimizer.in_backward_expert_step:
        raise ConfigError("relay_per_expert is incompatible with in-backward expert optimizer updates.")
    if training.grad_accum_schedule == "layerwise":
        if training.layerwise_replay_read_ms_per_mib and memory_cfg.weight_residency_strategy != "stream_disk":
            raise ConfigError("training.layerwise_replay_read_ms_per_mib requires stream_disk.")
        if training.layerwise_window_prefetch_mib and (
            memory_cfg.weight_residency_strategy != "stream_disk"
            or not math.isfinite(memory_cfg.packed_stream_cache_gib)
            or memory_cfg.packed_stream_cache_gib < 2**-30
            or memory_cfg.packed_stream_backend == "gds"
        ):
            raise ConfigError("training.layerwise_window_prefetch_mib requires stream_disk with a positive host cache.")
        if training.layerwise_window_prefetch_policy in {"page_value", "page_prefix"} and not memory_cfg.packed_stream_lossless_pages:
            raise ConfigError("Page-based layerwise_window_prefetch_policy requires packed_stream_lossless_pages.")
        if training.layerwise_packed_reuse_mib and memory_cfg.weight_residency_strategy != "stream_disk":
            raise ConfigError("training.layerwise_packed_reuse_mib requires stream_disk.")
        if training.layerwise_host_head_layers and (
            memory_cfg.weight_residency_strategy != "stream_disk"
            or memory_cfg.packed_stream_cache_eviction != "scan_resistant"
            or not math.isfinite(memory_cfg.packed_stream_cache_gib)
            or memory_cfg.packed_stream_cache_gib < 2**-30
            or memory_cfg.packed_stream_backend == "gds"
        ):
            raise ConfigError("training.layerwise_host_head_layers requires stream_disk with a scan_resistant host cache.")
        if training.layerwise_prefer_device_rows and (
            not math.isfinite(memory_cfg.packed_stream_cache_gib)
            or memory_cfg.packed_stream_cache_gib < 2**-30
            or memory_cfg.packed_stream_backend == "gds"
        ):
            raise ConfigError("training.layerwise_prefer_device_rows requires a positive host cache without GDS.")
        if training.layerwise_joint_host_budget_gib and (
            memory_cfg.weight_residency_strategy != "stream_disk"
            or not math.isfinite(memory_cfg.packed_stream_cache_gib)
            or memory_cfg.packed_stream_cache_gib < 2**-30
            or memory_cfg.packed_stream_cache_eviction in {"pinned_fraction", "static_pin"}
            or memory_cfg.packed_stream_backend == "gds"
        ):
            raise ConfigError(
                "training.layerwise_joint_host_budget_gib requires stream_disk with a positive "
                "host-backed LRU, scan_resistant, hot_scales or schedule_opt packed cache."
            )
        if training.layerwise_microbatch_window > 0 and not (
            1 <= training.layerwise_microbatch_window <= training.gradient_accumulation
        ):
            raise ConfigError(
                "training.layerwise_microbatch_window must satisfy 1 <= window <= "
                "training.gradient_accumulation when training.grad_accum_schedule='layerwise'."
            )
        layerwise_incompatibilities = {
            "adapter.type='selected_expert'": str(adapter.type).strip().lower() == "selected_expert",
            "adapter.perft_e_enabled=true": bool(adapter.perft_e_enabled),
            "adapter.ladder_side_enabled=true": bool(adapter.ladder_side_enabled),
            "optimizer.in_backward_expert_step=true": bool(optimizer.in_backward_expert_step),
            "training.gradient_cpu_offload=true": bool(training.gradient_cpu_offload),
            "training.fp4_training_recipe!='off'": training.fp4_training_recipe != "off",
            "training.backward_compaction_mode!='off'": training.backward_compaction_mode != "off",
            "training.prior_ratio>0": float(training.prior_ratio) > 0.0,
            "training.activation_compression=true": bool(training.activation_compression),
            "training.activation_cpu_offload=true": bool(training.activation_cpu_offload),
            "memory.activation_checkpointing_policy='tape_sac'": (
                str(memory_cfg.activation_checkpointing_policy).strip().lower() == "tape_sac"
            ),
            "memory.microbatch_weight_cache=true": bool(memory_cfg.microbatch_weight_cache),
            "memory.unified_paged_vram_pool=true": (
                bool(memory_cfg.unified_paged_vram_pool) and not bool(memory_cfg.unified_paged_vram_pool_training)
            ),
            "GDS packed streaming": (
                str(memory_cfg.packed_stream_backend).strip().lower() == "gds"
                or str(memory_cfg.weight_residency_strategy).strip().lower() == "gds"
                or bool(getattr(memory_cfg, "packed_stream_gds", False))
                or bool(memory_cfg.packed_stream_gds_batch_depth)
                or bool(memory_cfg.packed_stream_gds_vram_lookahead_slots)
                or bool(memory_cfg.packed_stream_gds_allow_compat)
            ),
        }
        for incompatibility, enabled in layerwise_incompatibilities.items():
            if enabled:
                raise ConfigError(
                    "training.grad_accum_schedule='layerwise' is incompatible with "
                    + incompatibility + "."
                )
    if training.fp4_training_recipe not in {"off", "mxfp4_grad", "nvfp4_grad", "mxfp4_hybrid", "nvfp4_hybrid"}:
        raise ConfigError("training.fp4_training_recipe must be off, mxfp4_grad, nvfp4_grad, mxfp4_hybrid, or nvfp4_hybrid.")
    if training.fp4_lrmoe_triton_epilogue and (
        training.fp4_training_recipe != "mxfp4_grad"
        or training.backward_compaction_mode != "lrmoe"
    ):
        raise ConfigError(
            "training.fp4_lrmoe_triton_epilogue requires "
            "training.fp4_training_recipe='mxfp4_grad' and "
            "training.backward_compaction_mode='lrmoe'."
        )
    if training.fp4_training_recipe != "off" and (
        training.gradient_cpu_offload or training.optimizer_cpu_offload
        or optimizer.in_backward_expert_step
        or memory_cfg.moe_expert_autograd == "relay_per_expert"
    ):
        raise ConfigError("FP4 gradient reference requires deferred updates and no CPU gradient/optimizer offload or relay_per_expert autograd.")
    if training.fp4_training_recipe.endswith("_hybrid") and (
        str(adapter.type).strip().lower() != "selected_expert"
        or str(adapter.expert_selection).strip().lower() != "all"
        or str(model.params.moe_expert_backend).strip().lower() != "loop"
        or str(model.params.moe_routing_mode).strip().lower() != "token_choice"
        or str(memory_cfg.moe_kernel_backend).strip().lower() not in {"auto", "torch"}
        or str(memory_cfg.moe_routed_gemm).strip().lower() != "disabled"
        or str(memory_cfg.moe_expert_autograd).strip().lower() != "standard"
        or str(memory_cfg.frozen_weight_quantization).strip().lower() != "none"
        or str(memory_cfg.expert_structured_sparsity).strip().lower() not in {"", "disabled", "none"}
        or str(memory_cfg.weight_residency_strategy).strip().lower() not in {"disabled", "auto"}
        or int(training.blocks_to_swap) != 0
        or int(training.moe_token_chunk_size) != 0
        or bool(memory_cfg.trainable_parameter_offload)
        or bool(memory_cfg.microbatch_weight_cache)
        or bool(training.compile)
        or bool(training.activation_cpu_offload)
        or bool(training.activation_compression)
        or str(training.backward_compaction_mode).strip().lower() != "off"
        or bool(model.params.moe_chain_of_experts)
        or bool(model.params.moe_adjugate_experts)
        or any(int(value) != 0 for value in (model.params.moe_zero_experts,
               model.params.moe_copy_experts, model.params.moe_constant_experts))
    ):
        raise ConfigError("Hybrid FP4 requires manual selected-expert training, resident dense experts, token-choice loop dispatch, standard autograd, and no competing execution or offload policy.")
    compaction_mode = training.backward_compaction_mode
    if compaction_mode not in {"off", "lrmoe", "token_hypothesis"}:
        raise ConfigError("training.backward_compaction_mode must be off, lrmoe, or token_hypothesis.")
    if not 0 <= training.backward_compaction_fraction <= 1:
        raise ConfigError("training.backward_compaction_fraction must be finite and in [0, 1].")
    if training.backward_compaction_warmup_steps < 0:
        raise ConfigError("training.backward_compaction_warmup_steps must be >= 0.")
    if compaction_mode == "token_hypothesis" and (
        training.objective.strip().lower() != "flow_matching"
        or training.loss_function.strip().lower() != "mse"
        or training.contrastive_flow_weight != 0
        or training.latent_wavelet_loss_weight != 0
    ):
        raise ConfigError("token_hypothesis requires flow_matching MSE without contrastive or latent-wavelet loss.")
    validate_lrmoe_settings(model=model, memory=memory_cfg, training=training,
                            adapter=adapter, optimizer=optimizer)
    if model.params.vsqa_training and (
        str(adapter.type).strip().lower() != "lora"
        or str(model.attention_backend).strip().lower() != "auto"
        or bool(training.compile)
        or bool(model.params.moe_fused_qkv_linear)
        or str(training.backward_compaction_mode).strip().lower() != "off"
        or bool(training.lazy_sparse_attention_backward)
        or bool(training.ema_enabled) or bool(training.posthoc_ema_enabled)
    ):
        raise ConfigError("VSQA training requires LoRA, auto attention, unfused QKV, no compilation, EMA, lazy attention, or backward compaction.")


def _validate_weight_residency(
    memory_table: dict[str, Any],
    memory_cfg: MemoryConfig,
    inference: InferenceConfig,
    model: ModelConfig,
    training: TrainingSection,
    adapter: AdapterConfig,
    optimizer: OptimizerConfig,
) -> None:
    temporal_feature_cache = inference.temporal_expert_feature_cache
    temporal_device_policy = memory_cfg.expert_device_cache_policy.strip().lower()
    expert_input_scale_path = memory_cfg.expert_input_scale_path
    bitplane_provider = str(model.params.expert_weight_compression).strip().lower() == "paged_bitplane"
    if str(model.params.expert_weight_compression).strip().lower() == "shq_prism" and (
        memory_cfg.frozen_weight_quantization_strategy != "compressed_weights"
        or memory_cfg.frozen_weight_quantization != "int8"
        or not memory_cfg.frozen_weight_packed_state_path.strip()
        or memory_cfg.packed_state_preload.strip().lower() not in {"ram", "pinned"}
        or memory_cfg.expert_weight_access.strip().lower() != "active_dequant"
        or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
        or memory_cfg.moe_expert_autograd != "standard"
        or memory_cfg.moe_gemm_backend.strip().lower() not in {"auto", "bmm"}
        or any(str(getattr(memory_cfg, f"moe_gemm_backend_{role}")).strip().lower() not in {"", "auto", "bmm"} for role in ("forward", "dx", "dw"))
        or memory_cfg.moe_activation_backend.strip().lower() != "torch"
        or memory_cfg.moe_dispatch.strip().lower() != "vectorized"
        or memory_cfg.moe_dispatch_preprocess.strip().lower() != "host"
        or memory_cfg.moe_routed_gemm.strip().lower() not in {"disabled", "off", "none"}
        or memory_cfg.moe_dispatch_counting_sort or memory_cfg.moe_fused_gated_mlp
        or memory_cfg.pytorch_grouped_mm_dw or memory_cfg.pytorch_scaled_addmm
        or memory_cfg.sharq_activation_decomp or memory_cfg.quant_grid_rotation_mode != "off"
        or memory_cfg.packed_bitplane_streaming or memory_cfg.expert_device_cache_gib > 0
        or memory_cfg.microbatch_weight_cache or adapter.pact_nvfp4_dataflow
        or str(adapter.type).strip().lower() == "selected_expert"
        or temporal_feature_cache or temporal_device_policy == "oled_temporal"
        or optimizer.in_backward_expert_step or bool(memory_cfg.expert_precision_plan_path.strip())
        or bool(training.compile)
    ):
        raise ConfigError("SHq/Prism requires preloaded INT8 packed-state experts, active dequant, standard reference execution, and no competing expert policy.")
    if memory_cfg.packed_stream_io_uring_flags:
        allowed_uring_flags = {"iopoll", "single_issuer", "coop_taskrun"}
        invalid_uring_flags = [
            flag for flag in memory_cfg.packed_stream_io_uring_flags if flag not in allowed_uring_flags
        ]
        if invalid_uring_flags:
            raise ConfigError(
                "memory.packed_stream_io_uring_flags contains unsupported flags: "
                f"{invalid_uring_flags!r}. Expected a subset of {sorted(allowed_uring_flags)!r}."
            )
    if not isinstance(memory_table.get("packed_stream_write_combined_staging", False), bool):
        raise ConfigError("memory.packed_stream_write_combined_staging must be a boolean.")
    if not isinstance(memory_table.get("packed_stream_cuda_batch_copy", False), bool):
        raise ConfigError("memory.packed_stream_cuda_batch_copy must be a boolean.")
    if memory_cfg.packed_bitplane_streaming != bitplane_provider:
        raise ConfigError("Paged bitplane requires both memory.packed_bitplane_streaming=true and model.params.expert_weight_compression='paged_bitplane'.")
    if memory_cfg.packed_bitplane_streaming and (
        memory_cfg.frozen_weight_quantization_strategy != "compressed_weights"
        or memory_cfg.frozen_weight_quantization != "int8"
        or not memory_cfg.frozen_weight_packed_state_path.strip()
        or memory_cfg.packed_state_preload.strip().lower() != "off"
        or memory_cfg.packed_stream_prefetch_depth != 0
        or memory_cfg.expert_weight_access.strip().lower() != "active_dequant"
        or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
        or memory_cfg.moe_expert_autograd != "standard"
        or memory_cfg.moe_gemm_backend.strip().lower() != "auto"
        or any(str(getattr(memory_cfg, f"moe_gemm_backend_{role}")).strip() not in {"", "auto"} for role in ("forward", "dx", "dw"))
        or memory_cfg.moe_dispatch_counting_sort or memory_cfg.moe_fused_gated_mlp
        or memory_cfg.sharq_activation_decomp or memory_cfg.quant_grid_rotation_mode != "off"
        or memory_cfg.expert_device_cache_gib > 0 or adapter.pact_nvfp4_dataflow
        or str(adapter.type).strip().lower() == "selected_expert"
        or str(model.params.moe_routing_mode).strip().lower() != "token_choice"
        or temporal_feature_cache or temporal_device_policy == "oled_temporal"
        or optimizer.in_backward_expert_step or bool(memory_cfg.expert_precision_plan_path.strip())
    ):
        raise ConfigError("Paged bitplane requires explicit disk-backed INT8 packed-state token-choice experts with active dequant, standard autograd, and no competing execution or cache policy.")
    if memory_cfg.sharq_selector not in {"element24", "pair48"}:
        raise ConfigError("memory.sharq_selector must be element24 or pair48.")
    if memory_cfg.sharq_activation_decomp and (
        memory_cfg.frozen_weight_quantization != "nvfp4"
        or memory_cfg.frozen_weight_quantization_strategy != "compressed_weights"
        or memory_cfg.expert_weight_access.strip().lower() not in {"active_dequant", "chunked_dequant"}
        or memory_cfg.moe_gemm_backend.strip().lower() != "auto"
        or memory_cfg.moe_gemm_backend_forward.strip().lower() not in {"grouped_fp8_fp4_ref", "sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120"}
        or any(str(getattr(memory_cfg, f"moe_gemm_backend_{role}")).strip() not in {"", "auto"} for role in ("dx", "dw"))
        or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
        or memory_cfg.moe_expert_autograd != "standard"
        or memory_cfg.moe_routed_gemm.strip().lower() != "disabled"
        or memory_cfg.moe_dispatch_preprocess.strip().lower() != "host"
        or memory_cfg.moe_dispatch_counting_sort or memory_cfg.moe_fused_gated_mlp
        or adapter.pact_nvfp4_dataflow or temporal_feature_cache or temporal_device_policy == "oled_temporal"
        or optimizer.in_backward_expert_step
        or bool(memory_cfg.expert_precision_plan_path.strip())
    ):
        raise ConfigError("SharQ requires uniform compressed NVFP4 direct-routed experts, a grouped FP4 forward backend, standard autograd and no conflicting expert overrides.")
    if (memory_cfg.sharq_activation_decomp
            and memory_cfg.moe_gemm_backend_forward.strip().lower() in {"sharq_nvfp4_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120"}
            and memory_cfg.sharq_selector != "pair48"):
        raise ConfigError("SharQ SM120 requires memory.sharq_selector='pair48'.")
    if (memory_cfg.moe_gemm_backend_forward.strip().lower() in {"sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120"}
            and not memory_cfg.sharq_activation_decomp):
        raise ConfigError("SharQ SM120 backend requires memory.sharq_activation_decomp=true.")
    if memory_cfg.moe_kernel_backend.strip().lower() == "flashinfer_nvfp4_sm12x_pdl" and (
        memory_cfg.frozen_weight_quantization != "nvfp4" or memory_cfg.flashinfer_graph_max_tokens
    ):
        raise ConfigError("flashinfer_nvfp4_sm12x_pdl requires NVFP4 frozen weights and disables Mirai graph replay.")
    if (memory_cfg.moe_gemm_backend_forward.strip().lower() == "sm120_flashinfer_nvfp4"
            and memory_cfg.frozen_weight_quantization != "nvfp4"):
        raise ConfigError("sm120_flashinfer_nvfp4 requires memory.frozen_weight_quantization='nvfp4'.")
    if memory_cfg.quant_grid_rotation_mode not in {"off", "int8_mxfp4_ref", "int8_mxfp4_sm80", "int8_mxfp4_torch_sm80"}:
        raise ConfigError("memory.quant_grid_rotation_mode must be off, int8_mxfp4_ref, int8_mxfp4_sm80, or int8_mxfp4_torch_sm80.")
    if memory_cfg.quant_grid_rotation_mode != "off" and (
        memory_cfg.frozen_weight_quantization != "mxfp4"
        or memory_cfg.frozen_weight_quantization_strategy != "compressed_weights"
        or memory_cfg.expert_weight_access.strip().lower() not in {"active_dequant", "chunked_dequant"}
        or memory_cfg.moe_gemm_backend.strip().lower() != "auto"
        or memory_cfg.moe_gemm_backend_forward.strip().lower() != "grouped_fp8_fp4_ref"
        or any(str(getattr(memory_cfg, f"moe_gemm_backend_{role}")).strip() not in {"", "auto"} for role in ("dx", "dw"))
        or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
        or memory_cfg.moe_expert_autograd != "standard"
        or memory_cfg.moe_routed_gemm.strip().lower() != "disabled"
        or memory_cfg.moe_dispatch_preprocess.strip().lower() != "host"
        or memory_cfg.moe_dispatch_counting_sort or memory_cfg.moe_fused_gated_mlp
        or memory_cfg.sharq_activation_decomp or adapter.pact_nvfp4_dataflow
        or temporal_feature_cache or temporal_device_policy == "oled_temporal"
        or optimizer.in_backward_expert_step or bool(memory_cfg.expert_precision_plan_path.strip())
    ):
        raise ConfigError("INT8 MXFP4 requires uniform compressed MXFP4 direct-routed experts, the grouped reference backend and standard autograd without conflicting expert overrides.")
    if memory_cfg.moe_fused_gated_mlp_backend not in {
        "reference", "cudnn", "cudnn_packed", "triton_pdl",
        "triton_packed_nvfp4", "triton_packed_nvfp4_pdl",
    }:
        raise ConfigError(
            "memory.moe_fused_gated_mlp_backend must be reference, cudnn, "
            "cudnn_packed, triton_pdl, triton_packed_nvfp4, or "
            "triton_packed_nvfp4_pdl."
        )
    if memory_cfg.moe_fused_gated_mlp_backend in {
        "cudnn", "cudnn_packed", "triton_pdl", "triton_packed_nvfp4",
        "triton_packed_nvfp4_pdl",
    } and not memory_cfg.moe_fused_gated_mlp:
        raise ConfigError(
            "memory.moe_fused_gated_mlp_backend='cudnn', 'cudnn_packed', "
            "'triton_pdl', 'triton_packed_nvfp4', or "
            "'triton_packed_nvfp4_pdl' requires "
            "memory.moe_fused_gated_mlp=true."
        )
    if memory_cfg.moe_fused_gated_mlp_backend in {
        "triton_packed_nvfp4", "triton_packed_nvfp4_pdl",
    } and memory_cfg.frozen_weight_quantization.strip().lower() != "nvfp4":
        raise ConfigError(
            f"memory.moe_fused_gated_mlp_backend='"
            f"{memory_cfg.moe_fused_gated_mlp_backend}' requires "
            "memory.frozen_weight_quantization='nvfp4'."
        )
    if memory_cfg.moe_fused_gated_mlp and (
        memory_cfg.frozen_weight_quantization.strip().lower() not in {"int8", "mxfp4", "nvfp4"}
        or memory_cfg.expert_weight_access.strip().lower() not in {"active_dequant", "chunked_dequant"}
        or memory_cfg.moe_kernel_backend.strip().lower() not in {"auto", "torch"}
        or memory_cfg.moe_expert_autograd != "standard"
        or memory_cfg.moe_routed_gemm.strip().lower() not in {"disabled", "off", "none"}
        or memory_cfg.moe_gemm_backend.strip().lower() != "auto"
        or any(str(getattr(memory_cfg, f"moe_gemm_backend_{role}")).strip() for role in ("forward", "dx", "dw"))
        or memory_cfg.moe_dispatch_counting_sort
        or memory_cfg.moe_dispatch_preprocess.strip().lower() != "host"
        or temporal_feature_cache or temporal_device_policy == "oled_temporal"
        or optimizer.in_backward_expert_step
        or bool(memory_cfg.expert_precision_plan_path.strip())
    ):
        raise ConfigError("memory.moe_fused_gated_mlp requires resident INT8/MXFP4/NVFP4 direct routing with standard autograd and no other expert execution override.")
    if (
        str(model.params.router_repair_artifact_path).strip()
        and not str(memory_cfg.frozen_weight_packed_state_path).strip()
    ):
        raise ConfigError(
            "model.params.router_repair_artifact_path requires "
            "memory.frozen_weight_packed_state_path."
        )
    _router_quantization = str(memory_cfg.router_quantization).strip().lower()
    _router_calibration_path = str(
        memory_cfg.router_quantization_calibration_path
    ).strip()
    if _router_calibration_path and _router_quantization not in {
        "int8",
        "int8_per_channel",
        "per_channel_int8",
    }:
        raise ConfigError(
            "memory.router_quantization_calibration_path requires "
            "memory.router_quantization='int8_per_channel'."
        )
    if (
        str(model.params.router_quantization_calibration).strip().lower()
        == "eaquant"
        and (
            _router_quantization not in {"", "disabled", "none", "off"}
            or _router_calibration_path
        )
    ):
        raise ConfigError(
            "EAQuant evidence collection requires floating-point source "
            "routers: set memory.router_quantization='disabled' and leave "
            "memory.router_quantization_calibration_path empty."
        )
    _expert_precision_path = str(
        memory_cfg.expert_precision_plan_path
    ).strip()
    _frozen_quantization = str(
        memory_cfg.frozen_weight_quantization
    ).strip().lower()
    if expert_input_scale_path and (
        not _expert_precision_path
        or bool(str(memory_cfg.frozen_weight_packed_state_path).strip())
        or memory_cfg.quantize_experts_on_load
        or str(memory_cfg.router_quantization).strip().lower() not in {"", "disabled", "off", "none"}
    ):
        raise ConfigError(
            "memory.expert_input_scale_path requires a precision plan and "
            "floating source loading without a packed state, quantize_experts_on_load, "
            "or router quantization."
        )
    if _expert_precision_path and _frozen_quantization in {
        "",
        "none",
        "off",
        "disabled",
    }:
        raise ConfigError(
            "memory.expert_precision_plan_path requires frozen expert "
            "quantization."
        )
    if (
        str(model.params.expert_precision_calibration).strip().lower()
        in {"imatrix", "contrast"}
        and (
            _frozen_quantization not in {"", "none", "off", "disabled"}
            or str(memory_cfg.frozen_weight_packed_state_path).strip()
            or _expert_precision_path
        )
    ):
        raise ConfigError(
            "Dataset precision calibration requires floating-point source "
            "experts: set memory.frozen_weight_quantization='none' and "
            "leave packed-state and precision-plan paths empty."
        )
    if str(model.params.expert_upcycling).strip().lower() == "drop":
        if not str(memory_cfg.frozen_weight_packed_state_path).strip():
            raise ConfigError(
                "expert_upcycling='drop' requires "
                "memory.frozen_weight_packed_state_path."
            )
        if str(adapter.type).strip().lower() != "lora":
            raise ConfigError(
                "expert_upcycling='drop' requires adapter.type='lora'."
            )
        if adapter.train_router is not True:
            raise ConfigError(
                "expert_upcycling='drop' requires adapter.train_router=true so "
                "the newly initialized router rows can adapt."
            )
        if str(adapter.target_preset).strip() not in {
            "routed_experts_only",
            "attn_routed_experts",
            "attn_router_routed_experts",
        }:
            raise ConfigError(
                "expert_upcycling='drop' requires an adapter.target_preset "
                "that includes routed experts."
            )
        if str(model.params.expert_pruning).strip().lower() != "off":
            raise ConfigError(
                "expert_upcycling='drop' cannot be composed with structural "
                "expert pruning in the same artifact transform."
            )
        if str(model.params.expert_consolidation).strip().lower() != "off":
            raise ConfigError(
                "expert_upcycling='drop' cannot be composed with expert "
                "consolidation in the same artifact transform."
            )
        if str(model.params.expert_weight_compression).strip().lower() != "off":
            raise ConfigError(
                "expert_upcycling='drop' requires regular packed expert "
                "weights, not a physical-weight provider artifact."
            )


# Nested-dataclass fields that are TOML tables of their own, not leaf config
# keys: they are documented as their own sections, so they are excluded from the
# leaf-key set of their parent table.
_SUBTABLE_FIELDS: dict[str, set[str]] = {
    "": {
        "model",
        "strategy",
        "inference",
        "training",
        "optimizer",
        "adapter",
        "dataset",
        "logging",
        "compliance",
        "memory",
    },
    "model": {"params"},
    "dataset": {"moe_routing"},
}


def all_config_keys() -> dict[str, set[str]]:
    """Authoritative leaf config keys per TOML table, keyed by dotted table path.

    The empty string key ``""`` holds root-level keys (``preset``). Nested
    dataclass container fields (``model.params``, ``dataset.moe_routing``) are
    reported under their own dotted section and stripped from the parent's leaf
    set. This is the single source of truth the CONFIG_REFERENCE.md coverage
    test asserts against; it is derived directly from the schema dataclasses so
    it can never drift from what the loader actually accepts.
    """

    def _leaves(section: str, dc: type) -> set[str]:
        return {f.name for f in fields(dc)} - _SUBTABLE_FIELDS.get(section, set())

    return {
        "": _leaves("", TrainingConfig),
        "model": _leaves("model", ModelConfig),
        "model.params": _leaves("model.params", ModelParams),
        "strategy": _leaves("strategy", StrategyConfig),
        "inference": _leaves("inference", InferenceConfig),
        "training": _leaves("training", TrainingSection),
        "optimizer": _leaves("optimizer", OptimizerConfig),
        "adapter": _leaves("adapter", AdapterConfig),
        "dataset": _leaves("dataset", DatasetConfig),
        "dataset.moe_routing": _leaves("dataset.moe_routing", MoEDatasetRoutingConfig),
        "logging": _leaves("logging", LoggingConfig),
        "compliance": _leaves("compliance", ComplianceConfig),
        "memory": _leaves("memory", MemoryConfig),
    }
