"""Authoritative training runtime-contract validation."""

from __future__ import annotations

import importlib
import math
import warnings

from mirai.config.schema import ConfigError, TrainingConfig, validate_lrmoe_settings
from mirai.core.models.attention_backends import ALLOWED_ATTENTION_BACKENDS
from mirai.core.models.providers import (
    get_model_family_provider,
    load_configured_model_provider_module,
)
from mirai.core.moe.runtime.touch_guard import EXPERT_TOUCH_GUARD_MODES
from mirai.core.moe.runtime.kernels import megablocks_runtime_available
from mirai.core.moe.runtime.kernels import normalize_moe_kernel_backend
from mirai.core.moe.runtime.specs import CANONICAL_PACKED_EXPERT_MLP_SPEC
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.core.training.optim.optimizer import (
    OptimizerRegistry,
    OPTIMIZER_CAPABILITIES,
    get_optimizer_capabilities,
)
from mirai.core.training.preview.preview_solvers import PreviewSolverRegistry
from mirai.core.training.optim.scheduler import SchedulerRegistry
from mirai.core.training.objectives.sampling import (
    MODE_SHIFT_MAX_SCALE,
    MODE_SHIFT_MIN_SCALE,
    TIMESTEP_SAMPLING_MODES,
)
from mirai.core.training.data.curriculum import CurriculumSchedule
from mirai.core.training.runtime.compilation import CompilationPolicy
from mirai.core.training.training_policy import validate_training_policy_configs


_PAIRED_LORA_OPTIMIZER_TYPES = frozenset(
    name for name, caps in OPTIMIZER_CAPABILITIES.items() if caps.paired_lora
)
_STOCHASTIC_ROUNDING_OPTIMIZER_TYPES = frozenset(
    name for name, caps in OPTIMIZER_CAPABILITIES.items() if caps.supports_stochastic_rounding
)


ALLOWED_LOSS_FUNCTIONS = frozenset({"mse", "huber", "pseudo_huber"})
ALLOWED_LOSS_WEIGHTING = frozenset(
    {"uniform", "min_snr_gamma", "cosmap", "adaptive_uncertainty"}
)
ALLOWED_LOSS_BUCKET_NORMALIZATION = frozenset({"none", "per_bucket_mean"})
ALLOWED_NON_FINITE_POLICIES = frozenset({"abort", "skip_step"})
ALLOWED_CHECKPOINTING_MODES = frozenset(
    {"off", "standard", "selective", "moe_only", "aggressive"}
)
ALLOWED_BLOCK_SWAP_MODES = frozenset({"sync", "async"})
# Allowed optimizer/scheduler names are registry-driven: builtins register at
# import (optimizer.py / scheduler.py), and any out-of-tree type registered via
# @register_optimizer / @register_scheduler is accepted here automatically.
ALLOWED_OPTIMIZERS = frozenset(OptimizerRegistry.names())
ALLOWED_SCHEDULERS = frozenset(SchedulerRegistry.names())
ALLOWED_ADAPTER_TYPES = frozenset({"lora", "selected_expert", "sparse_delta"})
# Preview solver names are registry-driven: builtins register at import
# (preview_solvers.py registers "euler"), and any additional solver registered
# via @register_preview_solver is accepted here automatically.
ALLOWED_SAMPLE_SOLVERS = frozenset(PreviewSolverRegistry.names())
def validate_lora_pro_state_budget(required_bytes: int, budget_bytes: int) -> None:
    """Check equivalent FP32 moments once the actual grouped shapes are bound."""
    if required_bytes > budget_bytes:
        raise ValueError(
            f"LoRA-Pro grouped MoE requires {required_bytes} bytes for two dense FP32 "
            f"moments, exceeding the available state budget of {budget_bytes} bytes. "
            "Reduce the targeted expert tensors or choose a factor-space optimizer."
        )


def require_module(module_name: str, *, reason: str) -> None:
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(reason) from exc


def normalize_checkpointing_mode(value: bool | str) -> str:
    if isinstance(value, bool):
        return "standard" if value else "off"
    mode = str(value).strip().lower()
    if mode in {"false", "0", "off"}:
        return "off"
    if mode in {"true", "1", "standard"}:
        return "standard"
    if mode == "aggressive":
        return "aggressive"
    return mode


def validate_training_runtime_config(config: TrainingConfig) -> None:
    from mirai.config.schema import canonical_muon_quantization, dual_orientation_error, token_merge_error, validate_layout_options

    validate_layout_options(config.training, config.memory)
    memory = config.memory
    memory.validate_prefetch_and_reload()
    canonical_muon_quantization(config.optimizer.type, config.optimizer.muon_state_quantization)
    if config.training.spatiotemporal_token_merge_mode != "off":
        error = token_merge_error(config.model.params, config.training.policy_options)
        if error:
            raise ValueError(error)
    if memory.dual_orientation_packed_backward:
        error = dual_orientation_error(memory, config.training.blocks_to_swap, config.adapter.type)
        if error:
            raise ValueError(error)
    load_configured_model_provider_module(config)
    provider = get_model_family_provider(str(config.model.type))
    if memory.packed_stream_online_lookahead_rank and (
        str(memory.weight_residency_strategy).strip().lower() != "stream_disk" or memory.packed_stream_cache_gib <= 0
        or str(memory.packed_stream_backend).strip().lower() not in ("staged", "direct_io", "io_uring")
    ):
        raise ValueError("packed_stream_online_lookahead_rank requires stream_disk with a positive host cache.")
    mode = memory.expert_prefetch_predictor_mode
    if mode != "off":
        if provider is None or mode not in provider.expert_prefetch_predictor_modes:
            raise ValueError(f"expert_prefetch_predictor_mode={mode} requires a supporting provider.")
        provider.validate_expert_prefetch(config)
    if provider is not None and not provider.is_trainable_config(config):
        raise ValueError(
            f"Model family '{provider.model_type}' is inference-only and does not support training."
        )
    CompilationPolicy.from_training_config(config.training, config.memory)
    errors: list[str] = []
    optimizer_type = str(config.optimizer.type).strip().lower()
    caps = get_optimizer_capabilities(optimizer_type)

    def _check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    if config.training.expert_major_grad_accum:
        _check(str(config.training.fp4_training_recipe).strip().lower() == "off",
               "expert_major_grad_accum requires fp4_training_recipe=off.")
        _check(config.training.grad_accum_schedule != "layerwise",
               "expert_major_grad_accum is incompatible with layerwise accumulation.")
    if config.adapter.moe_adapter_basis_mode == "shared_a":
        _check(config.adapter.type != "selected_expert" and not caps.paired_lora,
               "shared_a is incompatible with selected_expert and paired LoRA optimizers.")
        from mirai.config.schema import SHARED_A_INCOMPATIBLE_INITS

        _check(str(config.adapter.lora_init).strip().lower() not in SHARED_A_INCOMPATIBLE_INITS,
               f"shared_a is incompatible with lora_init={config.adapter.lora_init}.")
        _check(not config.adapter.use_lora_fa and not config.adapter.use_dora,
               "shared_a is incompatible with LoRA-FA and DoRA.")
    if config.training.router_drift_control_weight:
        _check(config.training.grad_accum_schedule == "sequential",
               "router_drift_control_weight requires sequential accumulation.")
        _check(config.adapter.train_router is True,
               "router_drift_control_weight requires adapter.train_router=true.")
    if config.optimizer.zenflow_async_offload:
        _check(optimizer_type == "adamw" and not config.optimizer.stochastic_rounding,
               f"zenflow requires standard AdamW, incompatible with {optimizer_type} or stochastic rounding.")
        _check(not config.optimizer.in_backward_expert_step,
               "zenflow is incompatible with in_backward_expert_step.")

    from mirai.core.models.attention_backends import VSQA_BACKENDS

    _check(str(config.model.attention_backend).strip().lower() not in VSQA_BACKENDS,
           "Explicit VSQA attention backends are inference-only; train with auto attention.")

    try:
        validate_lrmoe_settings(model=config.model, memory=config.memory, training=config.training,
                                adapter=config.adapter, optimizer=config.optimizer)
    except ConfigError as exc:
        errors.append(str(exc))

    from mirai.config.schema import validate_video_execution

    validate_video_execution(config.training, config.memory)
    pool_training = getattr(config.memory, "unified_paged_vram_pool_training", False)
    _check(type(pool_training) is bool,
           "memory.unified_paged_vram_pool_training must be a boolean.")
    _check(
        type(config.memory.unified_paged_vram_pool) is bool
        and (not config.memory.unified_paged_vram_pool or pool_training is True),
        "memory.unified_paged_vram_pool is inference-only and cannot be used for training.",
    )
    _check(pool_training is not True or config.memory.unified_paged_vram_pool is True,
           "memory.unified_paged_vram_pool_training requires memory.unified_paged_vram_pool=true.")
    _check(not getattr(config.memory, "unified_paged_vram_direct_fp4", False),
           "memory.unified_paged_vram_direct_fp4 is inference-only and cannot be used for training.")

    lazy_backward = getattr(config.training, "lazy_sparse_attention_backward", False)
    _check(type(lazy_backward) is bool,
           "training.lazy_sparse_attention_backward must be a boolean.")
    energy = getattr(config.training, "lazy_sparse_attention_energy_fraction", 0.9)
    tail = getattr(config.training, "lazy_sparse_attention_tail_probability", 0.25)
    block_size = getattr(config.training, "lazy_sparse_attention_block_size", 128)
    _check(isinstance(energy, (int, float)) and math.isfinite(energy) and 0 <= energy <= 1,
           "training.lazy_sparse_attention_energy_fraction must be finite and in [0, 1].")
    _check(isinstance(tail, (int, float)) and math.isfinite(tail) and 0 < tail <= 1,
           "training.lazy_sparse_attention_tail_probability must be finite and in (0, 1].")
    _check(type(block_size) is int and block_size > 0,
           "training.lazy_sparse_attention_block_size must be a positive integer.")
    if lazy_backward is True:
        from mirai.core.models.lazy_sparse_backward_attention import LazySparseBackwardPolicy
        try:
            LazySparseBackwardPolicy.from_training_config(config)
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))

    try:
        curriculum = CurriculumSchedule.from_config(
            config.training.curriculum,
            max_steps=int(config.training.max_steps),
        )
    except (TypeError, ValueError) as exc:
        curriculum = None
        errors.append(str(exc))
    if curriculum is not None:
        _check(
            not curriculum.uses_task_mix
            or str(config.strategy.type).strip().lower() == "multi_task_video",
            "training.curriculum.task_mix_schedule requires "
            "strategy.type='multi_task_video'.",
        )
        _check(
            str(config.strategy.type).strip().lower() != "multi_task_video"
            or curriculum.uses_task_mix,
            "strategy.type='multi_task_video' requires an enabled "
            "training.curriculum.task_mix_schedule.",
        )
        _check(
            not curriculum.uses_pool_mix or not curriculum.uses_task_mix,
            "training.curriculum.pool_mix_schedule cannot be combined with "
            "task_mix_schedule.",
        )
        _check(
            not curriculum.uses_pool_mix
            or str(config.strategy.type).strip().lower() != "multi_task_video",
            "training.curriculum.pool_mix_schedule cannot be combined with "
            "strategy.type='multi_task_video'.",
        )
        _check(
            not curriculum.uses_pool_mix
            or str(config.dataset.caption_format).strip().lower() == "raw",
            "training.curriculum.pool_mix_schedule requires "
            "dataset.caption_format='raw'.",
        )

    routing_mode = str(config.model.params.moe_routing_mode).strip().lower()
    cache_aware_mode = str(config.model.params.cache_aware_routing_mode).strip().lower()
    if cache_aware_mode in {"maskcoft", "joint_aux", "joint_spatiotemporal"}:
        _check(normalize_checkpointing_mode(config.training.gradient_checkpointing) == "off",
               "Cache-aware training requires training.gradient_checkpointing='off'.")
        _check(not bool(config.training.compile), "Cache-aware training requires training.compile=false.")
        _check(str(config.adapter.type).strip().lower() == "lora"
               and str(config.adapter.target_preset).strip() == "attn_router_routed_experts"
               and config.adapter.train_router is True,
               "Cache-aware training requires trainable router and routed-expert LoRA adapters.")
        _check(str(config.dataset.moe_routing.specialization_mode).strip().lower() == "emergent",
               "Cache-aware training cannot compose with dataset routing affinity.")
        for policy in ("diversity_routing", "selective_sinkhorn", "prototypical_routing",
                       "router_temperature", "expert_dropout", "simbal"):
            _check(not bool(config.training.policy_options.get(policy, {}).get("enabled", False)),
                   f"Cache-aware training cannot compose with training policy '{policy}'.")
        _check(not caps.paired_lora,
               "Cache-aware training requires an optimizer that updates its auxiliary parameters.")
        if cache_aware_mode in {"joint_aux", "joint_spatiotemporal"}:
            for policy in ("mixture_of_depths", "sharp_moe"):
                _check(not bool(config.training.policy_options.get(policy, {}).get("enabled", False)),
                       f"Joint auxiliary training cannot compose with '{policy}'.")
    if routing_mode == "expert_choice":
        _check(
            int(config.model.params.moe_dynamic_topk_min) == 0
            and float(config.model.params.moe_dynamic_topk_average) == 0.0,
            "Expert-Choice routing cannot be combined with token-choice dynamic top-k.",
        )
        _check(
            float(config.model.params.expert_subset_fraction) == 1.0,
            "Expert-Choice routing cannot be combined with token-choice expert subsets.",
        )
        _check(
            str(config.dataset.moe_routing.specialization_mode).strip().lower()
            == "emergent",
            "Expert-Choice routing cannot be combined with token-choice dataset affinity.",
        )
        _check(
            float(config.model.params.moe_bias_update_rate) == 0.0,
            "Expert-Choice routing has equal expert capacity and cannot use "
            "token-choice router-bias balancing.",
        )
        _check(
            float(config.model.params.moe_phi_balance_weight) == 0.0,
            "Expert-Choice routing cannot use token-choice phi balancing.",
        )
        _check(
            str(config.model.params.moe_balance_scope).strip().lower()
            == "microbatch",
            "Expert-Choice routing does not use token-choice accumulation-wide balancing.",
        )
        policy_options = config.training.policy_options
        for policy_name in ("diversity_routing", "expert_dropout", "dataset_routing"):
            options = policy_options.get(policy_name, {})
            _check(
                not bool(options.get("enabled", False)),
                f"Expert-Choice routing cannot be combined with '{policy_name}'.",
            )

    _check(int(config.training.batch_size) >= 1, "training.batch_size must be >= 1.")
    _check(
        int(config.training.gradient_accumulation) >= 1,
        "training.gradient_accumulation must be >= 1.",
    )
    _check(int(config.training.max_steps) >= 1, "training.max_steps must be >= 1.")
    _check(int(config.training.warmup_steps) >= 0, "training.warmup_steps must be >= 0.")
    _check(
        int(config.training.max_consecutive_skipped_steps) >= 0,
        "training.max_consecutive_skipped_steps must be >= 0.",
    )
    _check(
        str(config.training.moe_expert_touch_guard).strip().lower()
        in EXPERT_TOUCH_GUARD_MODES,
        "training.moe_expert_touch_guard must be one of: off, warn, error.",
    )
    _check(
        0.0 < float(config.training.moe_expert_touch_max_fraction) <= 1.0,
        "training.moe_expert_touch_max_fraction must be in (0, 1].",
    )
    _check(
        int(config.training.val_every_n_steps) >= 0,
        "training.val_every_n_steps must be >= 0.",
    )
    _check(
        int(config.training.early_stop_patience) >= 0,
        "training.early_stop_patience must be >= 0.",
    )
    _check(
        int(config.training.log_grad_breakdown_every_n_steps) >= 0,
        "training.log_grad_breakdown_every_n_steps must be >= 0.",
    )
    _check(
        float(config.training.prior_loss_weight) >= 0.0,
        "training.prior_loss_weight must be >= 0.",
    )
    _check(
        0.0 <= float(config.training.prior_ratio) <= 1.0,
        "training.prior_ratio must be in [0, 1].",
    )
    _check(
        float(config.training.timestep_eps) > 0.0 and float(config.training.timestep_eps) < 0.5,
        "training.timestep_eps must be > 0 and < 0.5.",
    )
    timestep_sampling = str(config.training.timestep_sampling).strip().lower()
    _check(
        timestep_sampling in TIMESTEP_SAMPLING_MODES,
        "training.timestep_sampling must be one of: "
        + ", ".join(sorted(TIMESTEP_SAMPLING_MODES))
        + ".",
    )
    _check(
        math.isfinite(float(config.training.timestep_sampling_mean)),
        "training.timestep_sampling_mean must be finite.",
    )
    _check(
        math.isfinite(float(config.training.timestep_sampling_std))
        and float(config.training.timestep_sampling_std) > 0.0,
        "training.timestep_sampling_std must be finite and > 0.",
    )
    _check(
        math.isfinite(float(config.training.timestep_sampling_mode_scale))
        and MODE_SHIFT_MIN_SCALE
        <= float(config.training.timestep_sampling_mode_scale)
        <= MODE_SHIFT_MAX_SCALE,
        "training.timestep_sampling_mode_scale must be finite and in "
        f"[{MODE_SHIFT_MIN_SCALE}, {MODE_SHIFT_MAX_SCALE}].",
    )
    from mirai.core.training.objectives.sampling import TIMESTEP_SCHEDULE_MODES
    from mirai.core.training.masking import MASKDIT_MAX_RATIO

    _check(
        isinstance(getattr(config.training, "timestep_stratified", False), bool),
        "training.timestep_stratified must be a boolean.",
    )
    timestep_schedule = str(getattr(config.training, "timestep_schedule", "")).strip().lower()
    _check(
        timestep_schedule in TIMESTEP_SCHEDULE_MODES,
        "training.timestep_schedule must be one of: "
        + ", ".join(sorted(TIMESTEP_SCHEDULE_MODES))
        + ".",
    )
    maskdit_ratio = float(getattr(config.training, "maskdit_mask_ratio", 0.0))
    maskdit_tail = float(getattr(config.training, "maskdit_unmasked_tail_fraction", 0.15))
    _check(
        math.isfinite(maskdit_ratio) and 0.0 <= maskdit_ratio <= MASKDIT_MAX_RATIO,
        f"training.maskdit_mask_ratio must be finite and in [0.0, {MASKDIT_MAX_RATIO}].",
    )
    _check(
        math.isfinite(maskdit_tail) and 0.0 <= maskdit_tail <= 1.0,
        "training.maskdit_unmasked_tail_fraction must be finite and in [0.0, 1.0].",
    )
    if maskdit_ratio > 0.0:
        _check(
            provider is not None and provider.supports_token_masking(config),
            f"model.type='{config.model.type}' does not support training.maskdit_mask_ratio > 0 "
            "(provider-owned MaskDiT token masking is only enabled on verified families).",
        )
        _check(
            str(getattr(config.training, "grad_accum_schedule", "microbatch")).strip().lower() != "layerwise"
            and int(getattr(config.training, "layerwise_microbatch_window", 0)) == 0,
            "training.maskdit_mask_ratio > 0 cannot be combined with layerwise gradient accumulation.",
        )
        _check(
            float(getattr(config.training, "contrastive_flow_weight", 0.0)) == 0.0
            and float(getattr(config.training, "latent_wavelet_loss_weight", 0.0)) == 0.0
            and str(getattr(config.training, "objective", "")).strip().lower() != "sharp_moe",
            "training.maskdit_mask_ratio > 0 cannot be combined with contrastive_flow_weight, "
            "latent_wavelet_loss_weight, or sharp_moe trajectory objectives.",
        )
        attn_backend_norm = str(config.model.attention_backend).strip().lower()
        sparse_attn_active = (
            bool(getattr(config.training, "lazy_sparse_attention_backward", False))
            or bool(getattr(config.model.params, "vsqa_training", False))
            or str(getattr(config.inference, "sparse_attention_mode", "dense")).strip().lower() != "dense"
            or any(tok in attn_backend_norm for tok in ("sparse", "basa", "vsqa", "spade", "hva"))
        )
        _check(
            not sparse_attn_active,
            "training.maskdit_mask_ratio > 0 cannot be combined with sparse attention.",
        )
    _check(float(config.training.min_snr_gamma) > 0.0, "training.min_snr_gamma must be > 0.")
    _check(float(config.training.max_grad_norm) > 0.0, "training.max_grad_norm must be > 0.")
    _check(
        str(config.training.loss_function).strip().lower() in ALLOWED_LOSS_FUNCTIONS,
        "training.loss_function must be one of: mse, huber, pseudo_huber.",
    )
    contrastive_flow_weight = float(config.training.contrastive_flow_weight)
    _check(
        math.isfinite(contrastive_flow_weight)
        and 0.0 <= contrastive_flow_weight < 1.0,
        "training.contrastive_flow_weight must be finite and in [0, 1).",
    )
    if contrastive_flow_weight > 0.0:
        _check(
            str(config.training.objective).strip().lower() == "flow_matching",
            "training.contrastive_flow_weight requires "
            "training.objective='flow_matching'.",
        )
        _check(
            str(config.training.loss_function).strip().lower() == "mse",
            "training.contrastive_flow_weight requires training.loss_function='mse'.",
        )
        _check(
            str(config.training.loss_weighting).strip().lower() == "uniform",
            "training.contrastive_flow_weight requires "
            "training.loss_weighting='uniform'.",
        )
        _check(
            str(config.training.loss_bucket_normalization).strip().lower() == "none",
            "training.contrastive_flow_weight is incompatible with "
            "training.loss_bucket_normalization.",
        )
        _check(
            int(config.training.batch_size) >= 2,
            "training.contrastive_flow_weight requires training.batch_size >= 2 "
            "because negatives are drawn within each microbatch.",
        )
    latent_wavelet_weight = float(config.training.latent_wavelet_loss_weight)
    _check(
        math.isfinite(latent_wavelet_weight) and latent_wavelet_weight >= 0.0,
        "training.latent_wavelet_loss_weight must be finite and >= 0.",
    )
    if latent_wavelet_weight > 0.0:
        _check(
            str(config.training.objective).strip().lower() == "flow_matching",
            "training.latent_wavelet_loss_weight requires "
            "training.objective='flow_matching'.",
        )
        _check(
            str(config.training.loss_function).strip().lower() == "mse",
            "training.latent_wavelet_loss_weight requires "
            "training.loss_function='mse'.",
        )
        _check(
            str(config.strategy.type).strip().lower() == "text_to_video",
            "training.latent_wavelet_loss_weight currently requires "
            "strategy.type='text_to_video'.",
        )
        _check(
            contrastive_flow_weight == 0.0,
            "training.latent_wavelet_loss_weight is incompatible with "
            "training.contrastive_flow_weight.",
        )
        _check(
            not bool(config.training.masked_loss),
            "training.latent_wavelet_loss_weight is incompatible with "
            "training.masked_loss.",
        )
    _check(
        str(config.training.loss_weighting).strip().lower() in ALLOWED_LOSS_WEIGHTING,
        "training.loss_weighting must be one of: adaptive_uncertainty, "
        "cosmap, min_snr_gamma, uniform.",
    )
    adaptive_uncertainty = (
        str(config.training.loss_weighting).strip().lower()
        == "adaptive_uncertainty"
    )
    if adaptive_uncertainty:
        _check(
            str(config.training.objective).strip().lower() == "flow_matching",
            "training.loss_weighting='adaptive_uncertainty' requires "
            "training.objective='flow_matching'.",
        )
        _check(
            str(config.training.loss_function).strip().lower() == "mse",
            "training.loss_weighting='adaptive_uncertainty' requires "
            "training.loss_function='mse'.",
        )
        _check(
            str(config.training.loss_bucket_normalization).strip().lower()
            == "none",
            "training.loss_weighting='adaptive_uncertainty' is incompatible "
            "with training.loss_bucket_normalization.",
        )
        _check(
            not (caps.paired_lora or caps.selected_expert),
            "training.loss_weighting='adaptive_uncertainty' requires a "
            "general-purpose optimizer; paired-LoRA and selected-expert "
            "optimizers cannot update the objective-owned uncertainty head.",
        )
    _check(
        str(config.training.loss_bucket_normalization).strip().lower()
        in ALLOWED_LOSS_BUCKET_NORMALIZATION,
        "training.loss_bucket_normalization must be one of: none, per_bucket_mean.",
    )
    _check(
        str(config.training.non_finite_grad_policy).strip().lower() in ALLOWED_NON_FINITE_POLICIES,
        "training.non_finite_grad_policy must be one of: abort, skip_step.",
    )
    _check(
        normalize_checkpointing_mode(config.training.gradient_checkpointing)
        in ALLOWED_CHECKPOINTING_MODES,
        "training.gradient_checkpointing must be one of: off, standard, selective, moe_only, aggressive.",
    )
    if normalize_checkpointing_mode(config.training.gradient_checkpointing) == "moe_only":
        _check(
            not config.training.blocks_to_swap
            and str(config.memory.weight_residency_strategy).strip().lower() == "disabled",
            "moe_only requires resident blocks.",
        )
    tape_policy = str(config.memory.activation_checkpointing_policy).strip().lower()
    tape_budget = float(config.memory.tape_sac_budget_gib)
    tape_recompute_moe_act = getattr(config.memory, "tape_sac_recompute_moe_act", False)
    dependency_search = getattr(config.memory, "tape_sac_dependency_search", False)
    _check(type(dependency_search) is bool and (not dependency_search or tape_policy == "tape_sac"),
           "memory.tape_sac_dependency_search must be boolean and requires the tape_sac policy when enabled.")
    _check(tape_policy in {"none", "tape_sac"},
           "memory.activation_checkpointing_policy must be none or tape_sac.")
    _check(type(tape_recompute_moe_act) is bool,
           "memory.tape_sac_recompute_moe_act must be a boolean.")
    _check(tape_recompute_moe_act is not True or tape_policy == "tape_sac",
           "memory.tape_sac_recompute_moe_act requires memory.activation_checkpointing_policy='tape_sac'.")
    _check(math.isfinite(tape_budget) and 0 <= tape_budget <= ((1 << 63) - 1) / 1024**3,
           "memory.tape_sac_budget_gib must be finite, nonnegative, and within the supported byte range.")
    loss_spike_mode = str(getattr(config.training, "loss_spike_detection", "off")).strip().lower()
    _check(loss_spike_mode in {"off", "warn_snapshot", "rerun_once"},
           "training.loss_spike_detection must be one of: off, warn_snapshot, rerun_once.")
    for field_name in ("loss_spike_zscore_threshold", "loss_spike_grad_norm_multiplier"):
        value = getattr(config.training, field_name, 0.0)
        _check(type(value) in {int, float} and math.isfinite(float(value)) and float(value) > 0.0,
               f"training.{field_name} must be a finite positive float.")
    for field_name in ("loss_spike_warmup_steps", "loss_spike_timestep_buckets"):
        value = getattr(config.training, field_name, 0)
        _check(type(value) is int and value >= 1,
               f"training.{field_name} must be an integer >= 1.")
    if tape_policy == "tape_sac":
        _check(tape_budget > 0, "TapeSAC requires memory.tape_sac_budget_gib > 0.")
        _check(normalize_checkpointing_mode(config.training.gradient_checkpointing) == "off",
               "TapeSAC requires training.gradient_checkpointing='off'.")
        _check(not config.training.compile and not config.training.activation_cpu_offload
               and not config.training.activation_compression,
               "TapeSAC cannot share saved-tensor hooks with compile, activation offload, or compression.")
        _check(int(config.training.moe_token_chunk_size) == 0
               and not config.optimizer.in_backward_expert_step,
               "TapeSAC cannot use token-chunk recomputation or in-backward expert updates.")
        _check(int(config.training.blocks_to_swap) == 0
               and str(config.memory.weight_residency_strategy).strip().lower() == "disabled"
               and not bool(config.training.compile)
               and not config.memory.trainable_parameter_offload,
               "TapeSAC requires resident model weights and trainable parameters.")
    _check(int(config.training.blocks_to_swap) >= 0, "training.blocks_to_swap must be >= 0.")
    _check(int(config.inference.blocks_to_swap) >= 0, "inference.blocks_to_swap must be >= 0.")
    _check(
        str(config.inference.block_swap_mode).strip().lower() in ALLOWED_BLOCK_SWAP_MODES,
        "inference.block_swap_mode must be one of: sync, async.",
    )
    _check(
        int(config.inference.blocks_to_swap) == 0
        or str(config.memory.weight_residency_strategy).strip().lower()
        in {"", "auto", "block_swap", "stream_disk"},
        "inference.blocks_to_swap > 0 requires "
        "memory.weight_residency_strategy='block_swap' or 'stream_disk'.",
    )
    _check(
        int(config.inference.blocks_to_swap) == 0
        or str(config.memory.block_residency_planner).strip().lower()
        in {"", "uniform", "none", "off"},
        "memory.block_residency_planner='phase_aware' is a training-phase policy "
        "and cannot be combined with inference.blocks_to_swap.",
    )
    _check(
        str(config.training.block_swap_mode).strip().lower() in ALLOWED_BLOCK_SWAP_MODES,
        "training.block_swap_mode must be one of: sync, async.",
    )
    _check(
        0.0 < float(config.training.pinned_memory_budget_fraction) <= 1.0,
        "training.pinned_memory_budget_fraction must be in (0, 1].",
    )
    _check(
        0.0 < float(config.memory.cuda_memory_fraction) <= 1.0,
        "memory.cuda_memory_fraction must be in (0, 1].",
    )
    _check(
        float(config.memory.minimum_system_memory_gib) >= 0.0,
        "memory.minimum_system_memory_gib must be >= 0.",
    )
    memory_check_interval = float(config.memory.block_swap_memory_check_interval_seconds)
    _check(
        math.isfinite(memory_check_interval) and memory_check_interval >= 0.0,
        "memory.block_swap_memory_check_interval_seconds must be finite and >= 0.",
    )
    _check(
        float(config.memory.max_pinned_host_gib) > 0.0,
        "memory.max_pinned_host_gib must be > 0.",
    )
    _check(
        str(config.memory.moe_dispatch).strip().lower()
        in {"vectorized", "legacy", "triton", "triton_persistent"},
        "memory.moe_dispatch must be one of: vectorized, legacy, triton, "
        "triton_persistent.",
    )
    _check(
        str(config.memory.moe_dispatch_preprocess).strip().lower()
        in {"host", "device", "sonic"},
        "memory.moe_dispatch_preprocess must be one of: host, device, sonic.",
    )
    _check(
        not config.memory.moe_dispatch_counting_sort
        or str(config.memory.moe_dispatch_preprocess).strip().lower() == "device",
        "memory.moe_dispatch_counting_sort requires memory.moe_dispatch_preprocess='device'.",
    )
    _warmup_rows = int(config.memory.moe_autotune_warmup_rows)
    _check(
        _warmup_rows >= 0,
        "memory.moe_autotune_warmup_rows must be >= 0.",
    )
    _check(
        _warmup_rows == 0
        or config.memory.moe_packed_autotune_warmup is True
        or str(config.memory.moe_dispatch).strip().lower() == "triton_persistent"
        or str(config.memory.moe_gemm_backend).strip().lower() == "persistent",
        "memory.moe_autotune_warmup_rows > 0 requires "
        "persistent grouped GEMM or memory.moe_packed_autotune_warmup=true.",
    )
    _gemm_backends = {"auto", "bmm", "persistent", "torch_grouped", "deepgemm_fp8", "scaled_mm_fp8", "scaled_mm_fp4", "triton_nf4_w4a16", "grouped_fp8_fp4_ref", "sm120_grouped_fp8_fp4", "sm120_flashinfer_mxfp8_mxfp4", "sm120_flashinfer_nvfp4", "sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120", "w4a16_triton", "sm120_fp8_dx"}
    _check(
        str(config.memory.moe_gemm_backend).strip().lower() in _gemm_backends,
        "memory.moe_gemm_backend must be one of: auto, bmm, persistent, "
        "torch_grouped, deepgemm_fp8, scaled_mm_fp8, scaled_mm_fp4, triton_nf4_w4a16, grouped_fp8_fp4_ref, sm120_grouped_fp8_fp4, sm120_flashinfer_mxfp8_mxfp4, sm120_flashinfer_nvfp4, sharq_nvfp4_sm120, sharq_nvfp4_dense_sm120, sharq_nvfp4_sparse_triton_sm120, sharq_nvfp4_cusparselt_sm120, w4a16_triton, sm120_fp8_dx.",
    )
    for _role in ("forward", "dx", "dw"):
        _value = str(getattr(config.memory, f"moe_gemm_backend_{_role}")).strip().lower()
        _check(
            _value in ({""} | _gemm_backends),
            f"memory.moe_gemm_backend_{_role} must be '' (inherit) or one of: "
            "auto, bmm, persistent, torch_grouped, deepgemm_fp8, scaled_mm_fp8, scaled_mm_fp4, triton_nf4_w4a16, grouped_fp8_fp4_ref, sm120_grouped_fp8_fp4, sm120_flashinfer_mxfp8_mxfp4, sm120_flashinfer_nvfp4, sharq_nvfp4_sm120, sharq_nvfp4_dense_sm120, sharq_nvfp4_sparse_triton_sm120, sharq_nvfp4_cusparselt_sm120, w4a16_triton, sm120_fp8_dx.",
        )
    forward_only = {"deepgemm_fp8", "scaled_mm_fp8", "scaled_mm_fp4", "triton_nf4_w4a16", "grouped_fp8_fp4_ref", "sm120_grouped_fp8_fp4", "sm120_flashinfer_mxfp8_mxfp4", "sm120_flashinfer_nvfp4", "sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120"}
    dx_only = {"w4a16_triton", "sm120_fp8_dx"}
    forward_backend = str(config.memory.moe_gemm_backend_forward).strip().lower()
    dx_backend = str(config.memory.moe_gemm_backend_dx).strip().lower()
    dw_backend = str(config.memory.moe_gemm_backend_dw).strip().lower()
    _check(
        str(config.memory.moe_gemm_backend).strip().lower() not in forward_only,
        "FP8 GEMM selection requires a forward-only frozen-expert backend; select it with "
        "memory.moe_gemm_backend_forward, not memory.moe_gemm_backend.",
    )
    _check(
        all(
            str(getattr(config.memory, f"moe_gemm_backend_{role}")).strip().lower()
            not in forward_only
            for role in ("dx", "dw")
        ),
        "Forward-only GEMM backends may only be selected for memory.moe_gemm_backend_forward.",
    )
    _check(
        str(config.memory.moe_gemm_backend).strip().lower() not in dx_only
        and forward_backend not in dx_only
        and dw_backend not in dx_only,
        "dX-only GEMM backends may only be selected for memory.moe_gemm_backend_dx.",
    )
    if dx_backend == "w4a16_triton":
        _check(
            str(config.memory.frozen_weight_quantization).strip().lower() == "nvfp4",
            "memory.moe_gemm_backend_dx='w4a16_triton' requires memory.frozen_weight_quantization='nvfp4'.",
        )
        _check(
            str(config.memory.moe_expert_autograd).strip().lower() == "standard"
            and str(config.memory.moe_routed_gemm).strip().lower() == "disabled",
            "memory.moe_gemm_backend_dx='w4a16_triton' requires standard expert autograd and disabled routed GEMM fusion.",
        )
        _check(
            not bool(config.memory.moe_fused_gated_mlp)
            and not bool(config.memory.sharq_activation_decomp)
            and str(config.memory.quant_grid_rotation_mode).strip().lower() == "off",
            "memory.moe_gemm_backend_dx='w4a16_triton' cannot be combined with fused gated MLP, SharQ, or grid rotation.",
        )
        _check(
            str(getattr(config.memory, "moe_packed_backward", "reference")).strip().lower() == "reference"
            and str(getattr(config.memory, "moe_activation_quant", "none")).strip().lower() == "none",
            "memory.moe_gemm_backend_dx='w4a16_triton' cannot be combined with packed fused backward or MoE activation quantization.",
        )
    if dx_backend == "sm120_fp8_dx":
        _check(
            str(config.memory.frozen_weight_quantization).strip().lower() in {"fp8", "nvfp4"},
            "memory.moe_gemm_backend_dx='sm120_fp8_dx' requires memory.frozen_weight_quantization='fp8' or 'nvfp4'.",
        )
        _check(
            str(config.memory.moe_expert_autograd).strip().lower() == "standard"
            and str(config.memory.moe_routed_gemm).strip().lower() == "disabled",
            "memory.moe_gemm_backend_dx='sm120_fp8_dx' requires standard expert autograd and disabled routed GEMM fusion.",
        )
        _check(
            not bool(config.memory.moe_fused_gated_mlp)
            and not bool(config.memory.sharq_activation_decomp)
            and str(config.memory.quant_grid_rotation_mode).strip().lower() == "off",
            "memory.moe_gemm_backend_dx='sm120_fp8_dx' cannot be combined with fused gated MLP, SharQ, or grid rotation.",
        )
        _check(
            str(getattr(config.memory, "moe_packed_backward", "reference")).strip().lower() == "reference"
            and str(getattr(config.memory, "moe_activation_quant", "none")).strip().lower() == "none",
            "memory.moe_gemm_backend_dx='sm120_fp8_dx' cannot be combined with packed fused backward or MoE activation quantization.",
        )
    _check(
        forward_backend not in {"deepgemm_fp8", "scaled_mm_fp8"}
        or str(config.memory.frozen_weight_quantization).strip().lower() == "fp8",
        f"memory.moe_gemm_backend_forward='{forward_backend}' requires "
        "memory.frozen_weight_quantization='fp8'.",
    )
    _check(
        forward_backend != "scaled_mm_fp4"
        or str(config.memory.frozen_weight_quantization).strip().lower() in {"nvfp4", "mxfp4"},
        "memory.moe_gemm_backend_forward='scaled_mm_fp4' requires NVFP4 or MXFP4 frozen weights.",
    )
    _check(
        forward_backend not in {"grouped_fp8_fp4_ref", "sm120_grouped_fp8_fp4"}
        or str(config.memory.frozen_weight_quantization).strip().lower() in {"nvfp4", "mxfp4"},
        "grouped FP8/FP4 requires NVFP4 or MXFP4 frozen weights.",
    )
    _check(
        forward_backend != "sm120_flashinfer_mxfp8_mxfp4"
        or str(config.memory.frozen_weight_quantization).strip().lower() == "mxfp4",
        "sm120_flashinfer_mxfp8_mxfp4 requires MXFP4 frozen weights.",
    )
    _check(
        forward_backend != "sm120_flashinfer_nvfp4"
        or str(config.memory.frozen_weight_quantization).strip().lower() == "nvfp4",
        "sm120_flashinfer_nvfp4 requires NVFP4 frozen weights.",
    )
    if forward_backend in {"grouped_fp8_fp4_ref", "sm120_grouped_fp8_fp4", "sm120_flashinfer_mxfp8_mxfp4", "sm120_flashinfer_nvfp4", "sharq_nvfp4_sm120", "sharq_nvfp4_dense_sm120", "sharq_nvfp4_sparse_triton_sm120", "sharq_nvfp4_cusparselt_sm120"}:
        _check(
            str(config.memory.expert_weight_access).strip().lower() in {"active_dequant", "chunked_dequant"},
            "grouped_fp8_fp4_ref requires direct routed expert access.",
        )
        _check(
            str(config.memory.moe_expert_autograd).strip().lower() == "standard"
            and str(config.memory.moe_routed_gemm).strip().lower() == "disabled",
            "grouped_fp8_fp4_ref requires standard expert autograd and disabled routed GEMM fusion.",
        )
        _check(
            str(config.memory.moe_kernel_backend).strip().lower() in {"auto", "torch"}
            and str(config.memory.moe_dispatch_preprocess).strip().lower() == "host"
            and not bool(config.memory.moe_dispatch_counting_sort),
            "grouped FP8/FP4 requires the torch expert backend and host routing without counting sort.",
        )
    _check(
        forward_backend != "triton_nf4_w4a16"
        or str(config.memory.frozen_weight_quantization).strip().lower() == "nf4",
        "memory.moe_gemm_backend_forward='triton_nf4_w4a16' requires NF4 frozen weights.",
    )
    if (
        str(config.memory.moe_dispatch_preprocess).strip().lower()
        in {"device", "sonic"}
        and str(config.memory.packed_state_preload).strip().lower() == "off"
    ):
        warnings.warn(
            "device-resident moe_dispatch_preprocess dequantizes zero-count "
            "experts each step; with memory.packed_state_preload='off' (disk "
            "streaming) that re-reads idle experts off disk. Prefer 'host' "
            "preprocessing or a RAM-resident packed_state_preload.",
            stacklevel=2,
        )
    _check(
        int(config.memory.packed_shard_size_mb) > 0,
        "memory.packed_shard_size_mb must be > 0.",
    )
    _check(
        int(config.memory.int8_workspace_mb) >= 0,
        "memory.int8_workspace_mb must be >= 0.",
    )
    _check(
        str(config.memory.block_residency_planner).strip().lower()
        in {"uniform", "phase_aware"},
        "memory.block_residency_planner must be one of: uniform, phase_aware.",
    )
    _check(
        str(config.memory.block_residency_priority).strip().lower()
        in {"index", "routing_hot"},
        "memory.block_residency_priority must be one of: index, routing_hot.",
    )
    _check(
        1 <= int(config.memory.block_swap_prefetch_depth) <= 4,
        "memory.block_swap_prefetch_depth must be in [1, 4].",
    )
    _check(
        str(config.memory.block_swap_transfer_strategy).strip().lower()
        in {"per_tensor", "flat_ring", "pinned_staging", "routed_experts", "split_block"},
        "memory.block_swap_transfer_strategy must be one of: per_tensor, flat_ring, pinned_staging, routed_experts, split_block.",
    )
    _balance_mode = str(config.model.params.moe_balance_mode).strip().lower()
    _check(
        _balance_mode in {"aux_loss", "bias_only", "off"},
        "model.params.moe_balance_mode must be one of: aux_loss, bias_only, off.",
    )
    _check(
        not (
            _balance_mode == "bias_only"
            and float(config.model.params.moe_bias_update_rate) <= 0.0
        ),
        "model.params.moe_balance_mode='bias_only' requires "
        "model.params.moe_bias_update_rate > 0 (bias-only balancing has no "
        "pressure otherwise).",
    )
    _balance_loss_disable_step = int(
        config.model.params.moe_balance_loss_disable_step
    )
    _check(
        _balance_loss_disable_step >= 0,
        "model.params.moe_balance_loss_disable_step must be >= 0.",
    )
    if _balance_loss_disable_step > 0:
        _provider = get_model_family_provider(config.model.type)
        _check(
            _provider is not None
            and _provider.supports_balance_loss_schedule(config),
            f"model.type '{config.model.type}' does not support scheduled "
            "auxiliary balance-loss relaxation.",
        )
        _check(
            _balance_mode == "aux_loss",
            "model.params.moe_balance_loss_disable_step requires "
            "moe_balance_mode='aux_loss'.",
        )
        _check(
            float(config.model.params.moe_aux_loss_weight) > 0.0,
            "model.params.moe_balance_loss_disable_step requires "
            "moe_aux_loss_weight > 0.",
        )
        _check(
            str(config.model.params.moe_aux_loss_type).strip().lower()
            != "disabled",
            "model.params.moe_balance_loss_disable_step requires an enabled "
            "moe_aux_loss_type.",
        )
        _check(
            float(config.model.params.moe_bias_update_rate) == 0.0,
            "model.params.moe_balance_loss_disable_step schedules only the "
            "auxiliary loss and requires moe_bias_update_rate=0.",
        )
    _balance_scope = str(config.model.params.moe_balance_scope).strip().lower()
    _check(
        _balance_scope in {"microbatch", "global_batch"},
        "model.params.moe_balance_scope must be one of: microbatch, global_batch.",
    )
    if bool(config.model.params.moe_balance_grad_ratio_telemetry):
        _provider = get_model_family_provider(config.model.type)
        _check(
            _provider is not None
            and _provider.supports_balance_gradient_ratio_telemetry(config),
            f"model.type '{config.model.type}' does not expose graph-bearing "
            "router probabilities for balance-gradient telemetry.",
        )
        _check(
            normalize_checkpointing_mode(
                config.training.gradient_checkpointing
            )
            != "aggressive",
            "model.params.moe_balance_grad_ratio_telemetry=true cannot use "
            "training.gradient_checkpointing='aggressive': reentrant "
            "checkpointing does not expose graph-bearing router probabilities. "
            "Use standard, selective, or off checkpointing for this diagnostic.",
        )
    if bool(config.model.params.router_fp32_master) and (
        config.adapter.train_router is not True
    ):
        warnings.warn(
            "model.params.router_fp32_master=true has no effect while the router "
            "is not trainable (adapter.train_router is not true): no router "
            "parameters are optimized, so no fp32 master is created. Set "
            "adapter.train_router=true to train the router, or leave "
            "router_fp32_master=false.",
            stacklevel=2,
        )
    _check(
        not (bool(config.training.activation_cpu_offload) and bool(config.training.compile)),
        "training.activation_cpu_offload=true is not supported with "
        "training.compile=true because saved-tensor residency hooks are outside the "
        "compiled graph contract.",
    )
    _check(float(config.optimizer.lr) > 0.0, "optimizer.lr must be > 0.")
    _check(float(config.optimizer.weight_decay) >= 0.0, "optimizer.weight_decay must be >= 0.")
    _check(
        float(config.model.params.moe_cross_layer_coupling_loss_weight) >= 0.0,
        "model.params.moe_cross_layer_coupling_loss_weight must be >= 0.",
    )
    _check(
        float(config.model.params.moe_router_similarity_loss_weight) >= 0.0,
        "model.params.moe_router_similarity_loss_weight must be >= 0.",
    )
    _check(
        int(config.model.params.moe_dynamic_topk_min) >= 0,
        "model.params.moe_dynamic_topk_min must be >= 0.",
    )
    _check(
        float(config.model.params.moe_spatiotemporal_routing_weight) >= 0.0,
        "model.params.moe_spatiotemporal_routing_weight must be >= 0.",
    )
    _check(
        int(config.model.params.moe_spatiotemporal_routing_max_edges) > 0,
        "model.params.moe_spatiotemporal_routing_max_edges must be > 0.",
    )
    dynamic_min = int(config.model.params.moe_dynamic_topk_min)
    dynamic_average = float(config.model.params.moe_dynamic_topk_average)
    _check(
        (dynamic_min == 0 and dynamic_average == 0.0)
        or (
            dynamic_min > 0
            and dynamic_min
            <= dynamic_average
            <= int(config.model.params.experts_per_token)
        ),
        "Dynamic top-k requires min <= average <= experts_per_token, or both "
        "values zero.",
    )
    _check(
        int(config.training.activation_cpu_offload_min_mib) >= 0,
        "training.activation_cpu_offload_min_mib must be >= 0.",
    )
    _check(
        int(config.training.activation_cpu_offload_defer_layers) >= 0,
        "training.activation_cpu_offload_defer_layers must be >= 0.",
    )
    _check(
        int(config.training.activation_cpu_offload_prefetch_layers) >= 0,
        "training.activation_cpu_offload_prefetch_layers must be >= 0.",
    )
    scheduled_activation_offload = bool(
        int(config.training.activation_cpu_offload_defer_layers)
        or int(config.training.activation_cpu_offload_prefetch_layers)
        or bool(config.training.activation_cpu_offload_view_replay)
    )
    _check(
        not scheduled_activation_offload
        or bool(config.training.activation_cpu_offload),
        "Activation offload scheduling and view replay require "
        "training.activation_cpu_offload=true.",
    )
    _check(
        int(config.training.activation_cpu_offload_prefetch_layers) == 0
        or bool(config.training.activation_cpu_offload_pin_memory),
        "Activation offload prefetch requires "
        "training.activation_cpu_offload_pin_memory=true.",
    )
    _check(
        config.training.activation_compression_codec in {"low_rank", "int8", "int8_block", "fp8_e4m3_block"},
        "training.activation_compression_codec must be low_rank, int8, int8_block, or fp8_e4m3_block.",
    )
    _check(
        config.training.activation_compression_codec != "low_rank" or int(config.training.activation_compression_rank) > 0,
        "training.activation_compression_rank must be > 0 when activation_compression_codec='low_rank'.",
    )
    _check(
        int(config.training.activation_compression_block_size) in {64, 128, 256},
        "training.activation_compression_block_size must be 64, 128, or 256.",
    )
    _check(
        int(config.training.activation_compression_min_mib) >= 0,
        "training.activation_compression_min_mib must be >= 0.",
    )
    _check(
        not (
            bool(config.training.activation_compression)
            and bool(config.training.activation_cpu_offload)
        ),
        "training.activation_compression and activation_cpu_offload are mutually exclusive.",
    )
    _check(
        float(config.training.activation_cpu_offload_max_gib) >= 0.0,
        "training.activation_cpu_offload_max_gib must be >= 0.",
    )
    _check(
        not bool(config.training.activation_cpu_offload)
        or float(config.training.activation_cpu_offload_max_gib) > 0.0,
        "training.activation_cpu_offload=true requires "
        "training.activation_cpu_offload_max_gib > 0.",
    )
    _check(
        not bool(config.training.activation_cpu_offload_pin_memory)
        or float(config.training.activation_cpu_offload_max_gib)
        <= float(config.memory.max_pinned_host_gib),
        "Pinned activation offload must fit within memory.max_pinned_host_gib.",
    )
    _check(
        float(config.model.params.moe_swiglu_specialization_loss_weight) >= 0.0,
        "model.params.moe_swiglu_specialization_loss_weight must be >= 0.",
    )
    _check(
        float(config.optimizer.loraplus_lr_ratio) > 0.0,
        "optimizer.loraplus_lr_ratio must be > 0.",
    )
    _check(
        optimizer_type in ALLOWED_OPTIMIZERS,
        "optimizer.type must be one of: "
        + ", ".join(sorted(ALLOWED_OPTIMIZERS))
        + ".",
    )
    stochastic_rounding = bool(config.optimizer.stochastic_rounding)
    _check(
        math.isfinite(float(config.optimizer.router_lr_scale))
        and float(config.optimizer.router_lr_scale) > 0.0,
        "optimizer.router_lr_scale must be finite and > 0.",
    )
    _check(
        config.optimizer.moe_weight_decay is None
        or (
            math.isfinite(float(config.optimizer.moe_weight_decay))
            and float(config.optimizer.moe_weight_decay) >= 0.0
        ),
        "optimizer.moe_weight_decay must be finite and >= 0.",
    )
    _check(
        not stochastic_rounding
        or caps.supports_stochastic_rounding,
        "optimizer.stochastic_rounding=true requires optimizer.type to be one "
        "of: "
        + ", ".join(
            repr(value)
            for value in sorted(_STOCHASTIC_ROUNDING_OPTIMIZER_TYPES)
        )
        + ".",
    )
    _check(
        not stochastic_rounding
        or not bool(config.training.optimizer_cpu_offload),
        "optimizer.stochastic_rounding=true requires "
        "training.optimizer_cpu_offload=false; FP32 CPU shadow weights would "
        "bypass BF16 stochastic updates.",
    )
    if caps.async_cpu:
        _check(
            not (config.training.optimizer_cpu_offload or config.optimizer.in_backward_expert_step
                 or config.training.ema_enabled or config.training.posthoc_ema_enabled
                 or config.model.params.router_fp32_master and config.adapter.train_router is True),
            "Asynchronous CPU AdamW requires separate optimizer offload, in-backward updates, "
            "trainable router masters and EMA disabled.",
        )
    _check(
        not caps.requires_device_state
        or not bool(config.training.optimizer_cpu_offload),
        "BF16, 8-bit SR, and FlashAdamW optimizers require training.optimizer_cpu_offload=false.",
    )
    try:
        MoEOptimizationPolicy.from_memory_config(config.memory)
    except ValueError as exc:
        errors.append(str(exc))
    _check(
        not config.memory.moe_capture_packed_compute_island or config.memory.moe_activation_quant == "none",
        "Packed compute-island graph capture requires memory.moe_activation_quant='none'.",
    )
    _check(not config.adapter.pact_nvfp4_compiled_backward or config.adapter.pact_nvfp4_dataflow,
           "PACT compiled backward requires the PACT dataflow.")
    if config.adapter.pact_nvfp4_dataflow:
        _check(str(config.adapter.type).strip().lower() == "lora"
               and str(config.memory.frozen_weight_quantization).strip().lower() == "nvfp4"
               and str(config.memory.frozen_weight_quantization_strategy).strip().lower() == "compressed_weights",
               "PACT requires LoRA and compressed_weights NVFP4 frozen weights.")
        _check(str(config.memory.weight_residency_strategy).strip().lower() == "disabled"
               and int(config.training.blocks_to_swap) == 0
               and str(config.memory.expert_weight_access).strip().lower() in {"active_dequant", "chunked_dequant"},
               "PACT requires resident experts and active_dequant or chunked_dequant access.")
        _check(not bool(config.training.compile) and not bool(config.training.activation_compression)
               and not bool(config.training.activation_cpu_offload) and not bool(config.memory.microbatch_weight_cache)
               and not bool(config.adapter.use_dora) and not bool(config.adapter.use_lora_fa),
               "PACT does not support compilation, activation hooks, microbatch cache, DoRA or LoRA-FA.")
    _check(
        str(config.memory.weight_residency_strategy).strip().lower()
        in {"disabled", "block_swap", "stream_disk", "layer_pingpong"},
        "memory.weight_residency_strategy must be one of: disabled, block_swap, "
        "stream_disk, layer_pingpong.",
    )
    cache_gib = float(config.memory.microbatch_weight_cache_gib)
    _check(math.isfinite(cache_gib) and 0.0 <= cache_gib <= 1024.0,
           "memory.microbatch_weight_cache_gib must be finite and in [0, 1024].")
    if config.memory.microbatch_weight_cache:
        _check(math.isfinite(cache_gib) and 0.0 < cache_gib <= 1024.0
               and int(cache_gib * 1024**3) > 0,
               "memory.microbatch_weight_cache requires a positive byte capacity.")
        _check(int(config.training.gradient_accumulation) > 1,
               "memory.microbatch_weight_cache requires gradient_accumulation > 1.")
        _check(str(config.adapter.type).strip().lower() == "lora",
               "memory.microbatch_weight_cache requires frozen expert LoRA training.")
        _check(str(config.memory.frozen_weight_quantization).strip().lower()
               in {"int8", "nf4", "fp8", "mxfp4", "nvfp4"},
               "memory.microbatch_weight_cache requires int8, nf4, fp8, mxfp4 or nvfp4.")
        _check(str(config.memory.weight_residency_strategy).strip().lower() == "disabled"
               and int(config.training.blocks_to_swap) == 0,
               "memory.microbatch_weight_cache requires resident weights without block swap.")
        _check(str(config.memory.expert_weight_access).strip().lower() == "chunked_dequant",
               "memory.microbatch_weight_cache requires expert_weight_access='chunked_dequant'.")
        _check(int(config.memory.expert_dequant_chunk_size) > 1,
               "memory.microbatch_weight_cache requires expert_dequant_chunk_size > 1.")
        _check(str(config.memory.moe_kernel_backend).strip().lower() in {"auto", "torch"}
               and str(config.memory.moe_dispatch).strip().lower() == "vectorized"
               and str(config.memory.moe_routed_gemm).strip().lower() == "disabled",
               "memory.microbatch_weight_cache requires the vectorized torch expert path.")
        _check(str(config.memory.moe_gemm_backend).strip().lower() in {"auto", "bmm"}
               and str(config.memory.moe_gemm_backend_forward).strip().lower() in {"", "auto", "bmm"},
               "memory.microbatch_weight_cache requires the BMM reference backend.")
        _check(not bool(config.training.compile),
               "memory.microbatch_weight_cache requires training.compile=false.")
        _check(str(config.memory.frozen_weight_quantization).strip().lower() not in {"mxfp4", "nvfp4"}
               or not bool(config.memory.moe_batched_dequant),
               "microbatch FP4 reuse requires memory.moe_batched_dequant=false.")
        _check(not str(config.memory.expert_precision_plan_path).strip(),
               "memory.microbatch_weight_cache does not support mixed-precision expert pools.")
        _check(str(config.memory.moe_expert_autograd).strip().lower() == "standard",
               "memory.microbatch_weight_cache requires memory.moe_expert_autograd='standard'.")
    try:
        resolved_moe_kernel = normalize_moe_kernel_backend(config.memory.moe_kernel_backend)
        expert_access = str(config.memory.expert_weight_access).strip().lower()
        frozen_quantization = str(
            config.memory.frozen_weight_quantization
        ).strip().lower()
        _check(
            resolved_moe_kernel != "w4a8_int8" or frozen_quantization == "w4a8",
            "memory.moe_kernel_backend='w4a8_int8' requires "
            "memory.frozen_weight_quantization='w4a8'.",
        )
        if frozen_quantization == "w4a8":
            strategy = str(
                config.memory.frozen_weight_quantization_strategy
            ).strip().lower()
            _check(
                strategy in {"", "auto", "compressed_weights"},
                "memory.frozen_weight_quantization='w4a8' requires "
                "memory.frozen_weight_quantization_strategy='auto' or "
                "'compressed_weights'.",
            )
            _check(
                expert_access == "chunked_dequant",
                "memory.frozen_weight_quantization='w4a8' requires "
                "memory.expert_weight_access='chunked_dequant'.",
            )
            _check(
                int(config.memory.expert_dequant_chunk_size) > 0,
                "memory.frozen_weight_quantization='w4a8' requires "
                "memory.expert_dequant_chunk_size > 0.",
            )
            _check(
                resolved_moe_kernel in {"auto", "torch", "w4a8_int8"},
                "memory.frozen_weight_quantization='w4a8' supports only "
                "memory.moe_kernel_backend='auto', 'torch', or 'w4a8_int8'.",
            )
            _check(
                str(config.memory.weight_residency_strategy).strip().lower()
                != "stream_disk",
                "memory.frozen_weight_quantization='w4a8' does not support "
                "disk-backed packed streaming.",
            )
            _check(
                not bool(str(config.memory.frozen_weight_packed_state_path).strip())
                or str(config.memory.packed_state_preload).strip().lower()
                in {"ram", "pinned"},
                "Packed W4A8 artifacts require memory.packed_state_preload='ram' "
                "or 'pinned'; disk streaming is unsupported.",
            )
            _check(
                str(config.model.params.expert_quantization_rotation).strip().lower()
                not in {"hadamard", "learned"},
                "memory.frozen_weight_quantization='w4a8' does not support "
                "expert rotations.",
            )
            _check(
                not bool(str(config.memory.expert_precision_plan_path).strip()),
                "memory.frozen_weight_quantization='w4a8' does not support "
                "mixed expert precision plans.",
            )
            provider = get_model_family_provider(config.model.type)
            if provider is not None:
                _check(
                    provider.expert_mlp_execution_spec
                    == CANONICAL_PACKED_EXPERT_MLP_SPEC,
                    "memory.frozen_weight_quantization='w4a8' requires a provider "
                    "with the canonical routed expert layout (w1/w3/w2 gated SiLU).",
                )
            if resolved_moe_kernel == "w4a8_int8":
                try:
                    import torch
                except ModuleNotFoundError:
                    torch = None  # type: ignore[assignment]
                _check(
                    torch is not None and bool(torch.cuda.is_available()),
                    "memory.moe_kernel_backend='w4a8_int8' requires CUDA.",
                )
                if torch is not None and torch.cuda.is_available():
                    major, _minor = torch.cuda.get_device_capability()
                    _check(
                        int(major) >= 8,
                        "memory.moe_kernel_backend='w4a8_int8' requires CUDA SM80+.",
                    )
                require_module(
                    "triton",
                    reason="memory.moe_kernel_backend='w4a8_int8' requires Triton.",
                )
        if expert_access == "fused_kernel":
            _check(
                str(config.memory.frozen_weight_quantization).strip().lower() == "int8",
                "memory.expert_weight_access='fused_kernel' requires "
                "memory.frozen_weight_quantization='int8'.",
            )
            _check(
                int(config.memory.expert_dequant_chunk_size) > 1,
                "memory.expert_weight_access='fused_kernel' requires "
                "memory.expert_dequant_chunk_size > 1.",
            )
            _check(
                resolved_moe_kernel in {"auto", "rotated_int8"},
                "memory.expert_weight_access='fused_kernel' requires "
                "memory.moe_kernel_backend='auto' or 'rotated_int8'.",
            )
        if resolved_moe_kernel == "rotated_int8":
            _check(
                str(config.memory.frozen_weight_quantization).strip().lower() == "int8",
                "memory.moe_kernel_backend='rotated_int8' requires "
                "memory.frozen_weight_quantization='int8'.",
            )
            _check(
                str(config.memory.expert_weight_access).strip().lower()
                in {"chunked_dequant", "fused_kernel"},
                "memory.moe_kernel_backend='rotated_int8' requires "
                "memory.expert_weight_access='chunked_dequant' or 'fused_kernel'.",
            )
        if resolved_moe_kernel == "compiled_packed":
            _check(
                str(config.memory.frozen_weight_quantization).strip().lower()
                in {"gguf_iq4", "gguf_iq3", "gguf_iq2", "mxfp8_e4m3", "mxfp4", "nvfp4"},
                "memory.moe_kernel_backend='compiled_packed' requires "
                "GGUF or microscaling frozen weights.",
            )
            _check(
                str(config.memory.expert_weight_access).strip().lower()
                in {"active_dequant", "chunked_dequant"},
                "memory.moe_kernel_backend='compiled_packed' requires "
                "active_dequant or chunked_dequant expert access.",
            )
        if resolved_moe_kernel in {"flashinfer", "flashinfer_grouped", "flashinfer_nvfp4", "flashinfer_nvfp4_w4a16", "flashinfer_nvfp4_sm12x_pdl", "flashinfer_nvfp4_lora"}:
            if int(config.memory.flashinfer_graph_max_tokens):
                _check(not bool(config.training.compile),
                       "FlashInfer graph replay requires training.compile=false.")
            allowed_formats = (
                {"mxfp4"} if resolved_moe_kernel == "flashinfer"
                else {"fp8", "mxfp8_e4m3"} if resolved_moe_kernel == "flashinfer_grouped"
                else {"nvfp4"}
            )
            _check(
                frozen_quantization in allowed_formats,
                f"memory.moe_kernel_backend='{resolved_moe_kernel}' requires frozen experts in "
                + ", ".join(sorted(allowed_formats)) + " format.",
            )
            _check(
                expert_access in {"active_dequant", "chunked_dequant"},
                f"memory.moe_kernel_backend='{resolved_moe_kernel}' requires active_dequant "
                "or chunked_dequant expert access.",
            )
            _check(
                str(config.memory.moe_gemm_backend).strip().lower() == "auto"
                and all(
                    str(getattr(config.memory, f"moe_gemm_backend_{role}")).strip().lower() in {"", "auto"}
                    for role in ("forward", "dx", "dw")
                ),
                f"memory.moe_kernel_backend='{resolved_moe_kernel}' cannot be combined with an explicit grouped GEMM backend.",
            )
            _check(
                str(config.memory.moe_expert_autograd).strip().lower() == "standard"
                and str(config.memory.moe_routed_gemm).strip().lower() == "disabled"
                and str(config.memory.moe_dispatch_preprocess).strip().lower() == "host"
                and not bool(config.memory.moe_dispatch_counting_sort),
                f"memory.moe_kernel_backend='{resolved_moe_kernel}' requires standard expert autograd, disabled routed GEMM, "
                "and host dispatch without counting sort.",
            )
            if resolved_moe_kernel in {"flashinfer_grouped", "flashinfer_nvfp4", "flashinfer_nvfp4_w4a16", "flashinfer_nvfp4_sm12x_pdl", "flashinfer_nvfp4_lora"}:
                _check(
                    not bool(str(config.memory.expert_precision_plan_path).strip())
                    and str(config.memory.weight_residency_strategy).strip().lower() != "stream_disk",
                    f"memory.moe_kernel_backend='{resolved_moe_kernel}' requires resident, "
                    "uniform-format expert weights.",
                )
            if resolved_moe_kernel == "flashinfer_nvfp4_lora":
                _check(
                    str(config.memory.nvfp4_scale_rule).strip().lower() == "standard",
                    "memory.moe_kernel_backend='flashinfer_nvfp4_lora' requires standard NVFP4 scaling.",
                )
        if resolved_moe_kernel == "megablocks" and not megablocks_runtime_available():
            errors.append(
                "memory.moe_kernel_backend='megablocks' requires importable "
                "megablocks.ops and grouped_gemm CUDA operators."
            )
        if str(config.memory.frozen_weight_quantization).strip().lower() == "nf4":
            require_module(
                "bitsandbytes.functional",
                reason="memory.frozen_weight_quantization='nf4' requires bitsandbytes "
                "with CUDA 4-bit (NF4) operators.",
            )
    except ValueError as exc:
        errors.append(str(exc))
    _check(
        not (
            caps.bitsandbytes
            and bool(config.training.optimizer_cpu_offload)
        ),
        "optimizer.type='adamw_8bit' requires training.optimizer_cpu_offload=false; "
        "the same applies to paged_adamw_8bit because bitsandbytes kernels require "
        "CUDA-resident state.",
    )
    _check(
        not bool(config.memory.trainable_parameter_offload)
        or caps.paged
        or bool(config.training.optimizer_cpu_offload),
        "memory.trainable_parameter_offload requires "
        "optimizer.type='paged_adamw_8bit' or training.optimizer_cpu_offload=true.",
    )
    _check(
        str(config.optimizer.scheduler).strip().lower() in ALLOWED_SCHEDULERS,
        "optimizer.scheduler must be one of: "
        + ", ".join(sorted(ALLOWED_SCHEDULERS))
        + ".",
    )
    _check(
        float(config.optimizer.min_lr_ratio) >= 0.0
        and float(config.optimizer.min_lr_ratio) < 1.0,
        "optimizer.min_lr_ratio must be in [0, 1).",
    )
    _check(
        str(config.model.attention_backend).strip().lower() in ALLOWED_ATTENTION_BACKENDS,
        "model.attention_backend must be one of: "
        + ", ".join(sorted(ALLOWED_ATTENTION_BACKENDS))
        + ".",
    )
    _check(
        str(config.adapter.type).strip().lower() in ALLOWED_ADAPTER_TYPES,
        "adapter.type must be 'lora', 'sparse_delta', or 'selected_expert'.",
    )
    _check(
        not bool(str(config.memory.expert_precision_plan_path).strip())
        or str(config.memory.frozen_weight_quantization).strip().lower()
        in {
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
            "w4a8",
        },
        "memory.expert_precision_plan_path requires frozen expert quantization.",
    )
    structured_sparsity = str(config.memory.expert_structured_sparsity).strip().lower()
    _check(
        structured_sparsity in {"disabled", "2:4"},
        "memory.expert_structured_sparsity must be 'disabled' or '2:4'.",
    )
    _check(
        structured_sparsity != "2:4"
        or str(config.memory.frozen_weight_quantization).strip().lower() == "none",
        "memory.expert_structured_sparsity='2:4' cannot be combined with frozen quantization.",
    )
    _check(
        structured_sparsity != "2:4"
        or str(config.adapter.target_preset).strip().lower() == "attn_only",
        "2:4 expert execution requires adapter.target_preset='attn_only'.",
    )
    direct_expert = str(config.adapter.type).strip().lower() == "selected_expert"
    selected_expert_optimizer = caps.selected_expert
    skew_mesh_optimizer = caps.skew_mesh
    mixed_roles = config.adapter.selected_expert_mixed_roles
    _check(isinstance(mixed_roles, bool),
           "adapter.selected_expert_mixed_roles must be a boolean.")
    if mixed_roles:
        _check(direct_expert and skew_mesh_optimizer,
               "Mixed selected-expert roles require selected-expert SkewAdam, MESH, or MESH-Full.")
        _check(config.adapter.train_router is not False,
               "Mixed selected-expert roles train the router; adapter.train_router cannot be false.")
        _check(str(config.optimizer.weight_decay_filter).strip().lower() == "none"
               and float(config.optimizer.loraplus_lr_ratio) == 1.0
               and not config.adapter.lr_multipliers,
               "Mixed selected-expert roles require weight_decay_filter='none', loraplus_lr_ratio=1, and no lr_multipliers.")
        _check(str(config.memory.frozen_weight_quantization).strip().lower() == "none"
               and not str(config.memory.frozen_weight_packed_state_path).strip()
               and not bool(config.memory.quantize_experts_on_load)
               and str(config.memory.router_quantization).strip().lower() in {"", "disabled", "none", "off"}
               and str(config.memory.expert_structured_sparsity).strip().lower() in {"", "disabled", "none", "off"}
               and str(config.model.params.expert_weight_compression).strip().lower() == "off"
               and str(config.training.fp4_training_recipe).strip().lower() == "off",
               "Mixed selected-expert roles require uncompressed dense floating-point weights and no FP4 recipe.")
        _check(int(config.training.blocks_to_swap) == 0
               and str(config.memory.weight_residency_strategy).strip().lower() == "disabled"
               and not bool(config.memory.trainable_parameter_offload)
               and not bool(config.training.optimizer_cpu_offload)
               and not bool(config.training.gradient_cpu_offload)
               and not bool(config.model.params.router_fp32_master),
               "Mixed selected-expert roles require resident weights, compilation disabled, and no parameter, gradient, optimizer, or router-master offload.")
        _check(not bool(config.training.ema_enabled) and not bool(config.training.posthoc_ema_enabled),
               "Mixed selected-expert roles do not support EMA exports.")
    _check(
        not skew_mesh_optimizer or not bool(config.training.gradient_cpu_offload),
        "Selected-expert SkewAdam and MESH optimizers require gradient_cpu_offload=false.",
    )
    if caps.hidden_momentum:
        _check(int(config.training.gradient_accumulation) == 1,
               "MESH hidden momentum requires training.gradient_accumulation=1.")
        _check(float(config.training.max_grad_norm) == math.inf,
               "MESH hidden momentum requires training.max_grad_norm=inf to preserve raw gradient clipping semantics.")
        _check(not bool(config.training.optimizer_cpu_offload) and not bool(config.training.gradient_cpu_offload)
               and not bool(config.memory.trainable_parameter_offload),
               "MESH hidden momentum requires resident parameters, gradients, and optimizer state.")
        _check(not bool(config.training.compile) and normalize_checkpointing_mode(config.training.gradient_checkpointing) == "off"
               and int(config.training.moe_token_chunk_size) == 0,
               "MESH hidden momentum requires compilation, checkpointing, and token chunking disabled.")
        _check(int(config.training.blocks_to_swap) == 0
               and str(config.memory.weight_residency_strategy).strip().lower() == "disabled"
               and not bool(config.training.activation_cpu_offload) and not bool(config.training.activation_compression)
               and str(config.training.fp4_training_recipe).strip().lower() == "off"
               and not bool(config.model.params.router_fp32_master),
               "MESH hidden momentum requires resident, unscaled gradients without FP4 or offload hooks.")
        _check(not any(bool(options.get("enabled", False)) for options in config.training.policy_options.values()),
               "MESH hidden momentum does not support enabled training policies.")
    if bool(config.optimizer.in_backward_expert_step):
        _check(not skew_mesh_optimizer,
               "Selected-expert SkewAdam and MESH optimizers do not support in-backward updates.")
        _check(direct_expert and selected_expert_optimizer,
               "optimizer.in_backward_expert_step requires adapter.type='selected_expert' and a selected-expert optimizer.")
        _check(int(config.training.gradient_accumulation) == 1,
               "optimizer.in_backward_expert_step requires training.gradient_accumulation=1.")
        _check(float(config.training.max_grad_norm) == math.inf,
               "optimizer.in_backward_expert_step requires training.max_grad_norm=inf; global clipping cannot include already-released gradients.")
        _check(not bool(config.training.optimizer_cpu_offload) and not bool(config.training.gradient_cpu_offload)
               and not bool(config.memory.trainable_parameter_offload),
               "optimizer.in_backward_expert_step does not support optimizer, gradient, or trainable-parameter CPU offload.")
        _check(normalize_checkpointing_mode(config.training.gradient_checkpointing) == "off"
               and int(config.training.moe_token_chunk_size) == 0,
               "optimizer.in_backward_expert_step requires checkpointing and MoE token chunk recomputation disabled.")
        _check(not bool(config.training.compile),
               "optimizer.in_backward_expert_step does not support compiled graphs.")
        _check(int(config.training.blocks_to_swap) == 0
               and str(config.memory.weight_residency_strategy).strip().lower() == "disabled",
               "optimizer.in_backward_expert_step requires resident weights without block swapping or streaming.")
        _check(not bool(config.training.activation_cpu_offload) and not bool(config.training.activation_compression),
               "optimizer.in_backward_expert_step does not support activation offload or compression hooks.")
        _check(not bool(config.optimizer.stochastic_rounding),
               "optimizer.in_backward_expert_step does not support stochastic rounding because backward changes update order.")
    expert_selection = str(config.adapter.expert_selection).strip().lower()
    esft_selection = expert_selection in {"esft_gate", "esft_token"}
    sparse_delta = str(config.adapter.type).strip().lower() == "sparse_delta"
    _check(
        not sparse_delta
        or 0.0 < float(config.adapter.sparse_delta_density) <= 1.0,
        "adapter.sparse_delta_density must be in (0, 1].",
    )
    _check(
        str(config.adapter.sparse_delta_selection).strip().lower()
        in {"magnitude", "random"},
        "adapter.sparse_delta_selection must be magnitude or random.",
    )
    _check(
        not sparse_delta
        or str(config.adapter.target_preset).strip().lower() == "attn_only",
        "adapter.type='sparse_delta' requires target_preset='attn_only'.",
    )
    _check(
        not direct_expert
        or selected_expert_optimizer,
        "adapter.type='selected_expert' requires a selected-expert optimizer.",
    )
    _check(
        not selected_expert_optimizer or direct_expert,
        "Selected-expert optimizers require adapter.type='selected_expert'.",
    )
    _check(
        not direct_expert
        or esft_selection
        or bool(config.optimizer.selected_expert_ids),
        "Manual adapter.type='selected_expert' requires "
        "optimizer.selected_expert_ids; select esft_gate/esft_token to calibrate "
        "a per-layer plan automatically.",
    )
    selected_ids = config.optimizer.selected_expert_ids
    _check(
        isinstance(selected_ids, list)
        and all(type(value) is int and 0 <= value < config.model.params.num_experts
                for value in selected_ids)
        and len(set(selected_ids)) == len(selected_ids),
        "optimizer.selected_expert_ids must contain unique non-negative integer ids "
        "below model.params.num_experts.",
    )
    esft_provider = get_model_family_provider(config.model.type) if esft_selection else None
    lora_esft_selection = bool(
        esft_selection
        and str(config.adapter.type).strip().lower() == "lora"
        and esft_provider is not None
        and esft_provider.supports_esft_expert_selection(config)
    )
    _check(
        not esft_selection or direct_expert or lora_esft_selection,
        "adapter.expert_selection='esft_gate'/'esft_token' requires "
        "adapter.type='selected_expert' or a provider-supported LoRA configuration.",
    )
    _check(
        not esft_selection or not bool(config.optimizer.selected_expert_ids),
        "ESFT selection is automatic; optimizer.selected_expert_ids must be empty.",
    )
    if esft_selection:
        _check(
            esft_provider is not None
            and esft_provider.supports_esft_expert_selection(config),
            f"model.type='{config.model.type}' does not expose ESFT calibration targets.",
        )
        _check(
            routing_mode == "token_choice",
            "ESFT Equations 6--8 require fixed-cardinality token-choice routing.",
        )
        _check(
            int(config.model.params.moe_zero_experts) == 0
            and int(config.model.params.moe_copy_experts) == 0
            and int(config.model.params.moe_constant_experts) == 0,
            "ESFT calibrates the physical expert bank and is incompatible with "
            "an active lightweight-expert topology.",
        )
        _check(
            not bool(config.training.compile),
            "ESFT pre-optimizer router calibration requires training.compile=false.",
        )
    _check(
        not direct_expert
        or str(config.memory.frozen_weight_quantization).strip().lower() == "none",
        "adapter.type='selected_expert' requires unquantized dense expert weights.",
    )
    _check(
        not direct_expert or not bool(config.training.optimizer_cpu_offload),
        "adapter.type='selected_expert' does not support optimizer CPU offload.",
    )
    if str(config.adapter.expert_selection).strip().lower() == "moe_sieve":
        provider = get_model_family_provider(config.model.type)
        _check(provider is not None and provider.supports_moe_sieve(config)
               and config.adapter.sparse_expert_export and not selected_ids,
               "moe_sieve requires provider-supported compact routed LoRA and sparse export.")
    if str(config.adapter.expert_selection).strip().lower() in {"routing_topk", "moe_sieve"}:
        from mirai.core.models.quantization import expert_quantization_formats

        _check(
            str(config.memory.frozen_weight_quantization).strip().lower()
            in expert_quantization_formats(),
            f"adapter.expert_selection='{config.adapter.expert_selection}' requires a quantized expert "
            "format supported by routed experts "
            "(routed-expert LoRA masking exists only on the quantized expert "
            "module; unquantized bf16 expert LoRA silently ignores the selection), "
            "or drop adapter.expert_selection.",
        )
    _check(int(config.adapter.perft_e_experts) >= 0, "adapter.perft_e_experts must be >= 0.")
    _check(int(config.adapter.perft_e_top_k) >= 1, "adapter.perft_e_top_k must be >= 1.")
    _check(int(config.adapter.perft_e_rank) >= 1, "adapter.perft_e_rank must be >= 1.")
    if bool(config.adapter.perft_e_enabled):
        perft_e_provider = get_model_family_provider(config.model.type)
        _check(
            perft_e_provider is not None
            and perft_e_provider.supports_perft_e_adapter(config),
            f"model.type='{config.model.type}' does not support adapter.perft_e_enabled=true.",
        )
        _check(
            str(config.adapter.type).strip().lower() == "lora",
            "adapter.perft_e_enabled=true requires adapter.type='lora'.",
        )
        _check(int(config.adapter.perft_e_experts) >= 1, "adapter.perft_e_experts must be >= 1.")
        _check(
            1 <= int(config.adapter.perft_e_top_k) <= int(config.adapter.perft_e_experts),
            "adapter.perft_e_top_k must satisfy 1 <= top_k <= perft_e_experts.",
        )
    if bool(getattr(config.adapter, "ladder_side_enabled", False)):
        lst_provider = get_model_family_provider(config.model.type)
        _check(
            lst_provider is not None
            and lst_provider.supports_ladder_side_tuning(config),
            f"model.type='{config.model.type}' does not support adapter.ladder_side_enabled=true.",
        )
        _check(
            str(config.adapter.type).strip().lower() == "lora",
            "adapter.ladder_side_enabled=true requires adapter.type='lora'.",
        )
        _check(
            not bool(config.adapter.perft_e_enabled),
            "adapter.ladder_side_enabled=true cannot be combined with PERFT-E.",
        )
        _check(
            str(config.adapter.expert_selection).strip().lower() == "all",
            "adapter.ladder_side_enabled=true cannot be combined with selected_expert LoRA.",
        )
    _objective = str(getattr(config.training, "objective", "flow_matching")).strip().lower()
    if _objective in {
        "dpo_offline",
        "offline_teacher_distill",
        "videorepa",
        "velocity_diff",
    }:
        _check(bool(config.training.offline_lineage_path.strip()), "Offline objectives require offline_lineage_path.")
        _check(config.strategy.type == "text_to_video" and not maskdit_ratio
               and not config.training.noise_offset and not config.training.policy_modules,
               "Offline replay requires text_to_video without masking, noise offsets or policy overrides.")
    _check(int(config.adapter.rank) >= 1, "adapter.rank must be >= 1.")
    _check(float(config.adapter.alpha) > 0.0, "adapter.alpha must be > 0.")
    _check(
        0.0 <= float(config.adapter.rank_dropout) <= 1.0,
        "adapter.rank_dropout must be in [0, 1].",
    )
    _check(
        math.isfinite(float(config.adapter.lora_parameter_dropout))
        and 0.0 <= float(config.adapter.lora_parameter_dropout) < 1.0,
        "adapter.lora_parameter_dropout must be finite and in [0, 1).",
    )
    _check(
        int(config.adapter.rank_schedule_start) >= 0,
        "adapter.rank_schedule_start must be >= 0.",
    )
    _check(
        int(config.adapter.rank_schedule_end) >= 0,
        "adapter.rank_schedule_end must be >= 0.",
    )
    _check(
        int(config.adapter.rank_schedule_end) >= int(config.adapter.rank_schedule_start),
        "adapter.rank_schedule_end must be >= adapter.rank_schedule_start.",
    )
    _check(
        0.0 < float(config.adapter.rank_schedule_min_scale) <= 1.0,
        "adapter.rank_schedule_min_scale must be in (0, 1].",
    )
    _check(
        str(config.adapter.timestep_rank_schedule).strip().lower()
        in {"none", "tlora", "tc_gate"},
        "adapter.timestep_rank_schedule must be 'none', 'tlora' or 'tc_gate'.",
    )
    _check(
        int(config.adapter.tc_gate_hidden_dim) >= 1,
        "adapter.tc_gate_hidden_dim must be >= 1.",
    )
    _check(
        0.0 < float(config.adapter.timestep_rank_min_fraction) <= 1.0,
        "adapter.timestep_rank_min_fraction must be in (0, 1].",
    )
    _check(
        bool(str(config.adapter.lora_init).strip()),
        "adapter.lora_init must name a registered LoRA initializer.",
    )
    if caps.paired_lora:
        _check(
            str(config.adapter.type).strip().lower() == "lora",
            "Paired LoRA optimizers require adapter.type='lora'.",
        )
        _check(
            float(config.optimizer.loraplus_lr_ratio) == 1.0,
            "Paired LoRA optimizers require optimizer.loraplus_lr_ratio=1.",
        )
        _check(
            not bool(config.training.optimizer_cpu_offload),
            "Paired LoRA optimizers do not support optimizer CPU offload "
            "because their state and updates jointly own each factor pair.",
        )
        _check(
            not bool(config.adapter.use_dora)
            and not bool(config.adapter.use_lora_fa),
            "Paired LoRA optimizers cannot be combined with DoRA or LoRA-FA.",
        )
        _check(
            float(config.adapter.rank_dropout) == 0.0
            and float(config.adapter.lora_parameter_dropout) == 0.0,
            "Paired LoRA optimizers require LoRA dropout to be "
            "disabled because the correction assumes one fixed factor pair.",
        )
        _check(
            int(config.adapter.rank_schedule_start) == 0
            and int(config.adapter.rank_schedule_end) == 0
            and float(config.adapter.rank_schedule_min_scale) == 1.0,
            "Paired LoRA optimizers cannot be combined with a scalar rank schedule.",
        )
        _check(
            str(config.adapter.timestep_rank_schedule).strip().lower() == "none"
            and float(config.adapter.timestep_band_min) == 0.0
            and float(config.adapter.timestep_band_max) == 1.0,
            "Paired LoRA optimizers cannot be combined with timestep rank masks.",
        )
        _check(
            str(config.adapter.expert_selection).strip().lower() == "all",
            "Paired LoRA optimizers require expert_selection='all'.",
        )
        _check(
            int(config.adapter.condenser_rank) == 0,
            "Paired LoRA optimizers require adapter.condenser_rank=0.",
        )
    if caps.requires_zero_decay:
        _check(
            float(config.optimizer.weight_decay) == 0.0,
            "optimizer.type='lora_pro_adamw' requires optimizer.weight_decay=0; "
            "the published decay rule mutates the frozen base weight.",
        )
        _check(
            math.isfinite(float(config.optimizer.lora_pro_damping))
            and float(config.optimizer.lora_pro_damping) > 0.0,
            "optimizer.lora_pro_damping must be finite and > 0.",
        )
    if caps.muon:
        _check(
            math.isfinite(float(config.optimizer.muon_momentum))
            and 0.0 <= float(config.optimizer.muon_momentum) < 1.0,
            "optimizer.muon_momentum must be finite and in [0, 1).",
        )
        _check(
            int(config.optimizer.muon_ns_steps) >= 1,
            "optimizer.muon_ns_steps must be >= 1.",
        )
        _check(
            math.isfinite(float(config.optimizer.muon_eps))
            and float(config.optimizer.muon_eps) > 0.0,
            "optimizer.muon_eps must be finite and > 0.",
        )
        _check(
            math.isfinite(float(config.optimizer.muon_rms_target))
            and float(config.optimizer.muon_rms_target) > 0.0,
            "optimizer.muon_rms_target must be finite and > 0.",
        )
    if caps.paired_lora and caps.muon:
        _check(
            int(config.optimizer.lora_muon_gauge_rebalance_interval) >= 0,
            "optimizer.lora_muon_gauge_rebalance_interval must be >= 0.",
        )
        _check(
            math.isfinite(
                float(config.optimizer.lora_muon_gauge_rebalance_alpha)
            )
            and 0.0
            < float(config.optimizer.lora_muon_gauge_rebalance_alpha)
            <= 1.0,
            "optimizer.lora_muon_gauge_rebalance_alpha must be in (0, 1].",
        )
        _check(
            float(config.optimizer.weight_decay) == 0.0
            or str(config.optimizer.weight_decay_filter).strip().lower()
            == "none",
            "optimizer.type='lora_muon' with nonzero weight decay requires "
            "optimizer.weight_decay_filter='none' so both factors receive the "
            "paper's split decay.",
        )
    if caps.hybrid_lora:
        _check(
            str(config.adapter.type).strip().lower() == "lora",
            "optimizer.type='lora_muon_hybrid' requires adapter.type='lora'.",
        )
        _check(
            float(config.optimizer.loraplus_lr_ratio) == 1.0,
            "optimizer.type='lora_muon_hybrid' requires optimizer.loraplus_lr_ratio=1.",
        )
        _check(
            not bool(config.training.optimizer_cpu_offload),
            "optimizer.type='lora_muon_hybrid' does not support optimizer CPU offload "
            "because its Muon state and updates jointly own each factor pair.",
        )
        _check(
            not bool(config.adapter.use_dora),
            "optimizer.type='lora_muon_hybrid' cannot be combined with DoRA.",
        )
        _check(
            int(config.optimizer.lora_muon_gauge_rebalance_interval) >= 0,
            "optimizer.lora_muon_gauge_rebalance_interval must be >= 0.",
        )
        _check(
            math.isfinite(
                float(config.optimizer.lora_muon_gauge_rebalance_alpha)
            )
            and 0.0
            < float(config.optimizer.lora_muon_gauge_rebalance_alpha)
            <= 1.0,
            "optimizer.lora_muon_gauge_rebalance_alpha must be in (0, 1].",
        )
    if str(config.adapter.lora_init).strip().lower() == "lora_ga":
        _check(
            int(config.adapter.lora_ga_calibration_steps) > 0,
            "adapter.lora_ga_calibration_steps must be > 0.",
        )
        _check(
            float(config.adapter.lora_ga_stable_gamma) > 0.0,
            "adapter.lora_ga_stable_gamma must be > 0.",
        )
        _check(
            str(config.adapter.target_preset).strip().lower() == "attn_only",
            "adapter.lora_init='lora_ga' requires "
            "adapter.target_preset='attn_only'.",
        )
        _check(
            str(config.memory.frozen_weight_quantization).strip().lower() == "none",
            "adapter.lora_init='lora_ga' requires unquantized dense calibration weights.",
        )
        _check(
            not bool(config.training.compile),
            "adapter.lora_init='lora_ga' requires training.compile=false.",
        )
        _check(
            not bool(str(config.adapter.init_from).strip()),
            "adapter.lora_init='lora_ga' cannot be combined with adapter.init_from.",
        )
    if str(config.adapter.lora_init).strip().lower() == "gora":
        _check(
            int(config.adapter.gora_calibration_steps) > 0,
            "adapter.gora_calibration_steps must be > 0.",
        )
        _check(
            float(config.adapter.gora_stable_gamma) > 0.0,
            "adapter.gora_stable_gamma must be > 0.",
        )
        _check(
            bool(config.adapter.use_rslora),
            "adapter.lora_init='gora' requires adapter.use_rslora=true.",
        )
        _check(
            not bool(config.adapter.rank_pattern)
            and int(config.adapter.rank_budget) == 0
            and not bool(str(config.adapter.adaptive_rank_plan_path).strip()),
            "adapter.lora_init='gora' owns rank allocation and cannot be combined "
            "with rank_pattern, rank_budget, or adaptive_rank_plan_path.",
        )
        _check(
            not bool(config.adapter.use_lora_fa),
            "adapter.lora_init='gora' cannot be combined with adapter.use_lora_fa.",
        )
        _check(
            int(config.adapter.condenser_rank) == 0,
            "adapter.lora_init='gora' requires adapter.condenser_rank=0.",
        )
        _check(
            str(config.adapter.timestep_rank_schedule).strip().lower() == "none"
            and float(config.adapter.timestep_band_min) == 0.0
            and float(config.adapter.timestep_band_max) == 1.0,
            "adapter.lora_init='gora' cannot be combined with timestep rank masks.",
        )
        _check(
            not bool(config.adapter.sparse_expert_export),
            "adapter.lora_init='gora' cannot use sparse_expert_export.",
        )
        _check(
            str(config.memory.frozen_weight_quantization).strip().lower() == "none"
            and str(config.memory.frozen_weight_quantization).strip().lower() != "fp8"
            and str(
                config.memory.frozen_weight_quantization_strategy
            ).strip().lower()
            in {"", "none", "disabled", "auto"}
            and not bool(
                str(config.memory.frozen_weight_packed_state_path).strip()
            ),
            "adapter.lora_init='gora' requires unquantized dense calibration weights.",
        )
        _check(
            not bool(config.training.compile),
            "adapter.lora_init='gora' requires training.compile=false.",
        )
        _check(
            not bool(str(config.adapter.init_from).strip()),
            "adapter.lora_init='gora' cannot be combined with adapter.init_from.",
        )
    if bool(config.adapter.use_dora):
        dora_provider = get_model_family_provider(config.model.type)
        _check(
            str(config.adapter.type).strip().lower() == "lora",
            "adapter.use_dora=true requires adapter.type='lora'.",
        )
        _check(
            dora_provider is not None and dora_provider.supports_dora(config),
            f"model.type='{config.model.type}' does not expose weight-space DoRA targets.",
        )
        _check(
            str(config.adapter.expert_tensor_lora_backend).strip().lower()
            == "weight_space",
            "adapter.use_dora=true requires "
            "adapter.expert_tensor_lora_backend='weight_space'.",
        )
        _check(
            not bool(config.adapter.use_lora_fa),
            "adapter.use_dora=true cannot be combined with adapter.use_lora_fa.",
        )
        _check(
            float(config.adapter.rank_dropout) == 0.0,
            "adapter.use_dora=true requires adapter.rank_dropout=0 because "
            "input-space rank dropout does not define one normalized weight.",
        )
        _check(
            str(config.adapter.timestep_rank_schedule).strip().lower() == "none"
            and float(config.adapter.timestep_band_min) == 0.0
            and float(config.adapter.timestep_band_max) == 1.0,
            "adapter.use_dora=true cannot be combined with per-sample timestep "
            "rank masks because DoRA normalizes one shared weight direction.",
        )
        _check(
            str(config.adapter.expert_selection).strip().lower() == "all"
            and not bool(config.adapter.sparse_expert_export),
            "adapter.use_dora=true requires expert_selection='all' and "
            "sparse_expert_export=false.",
        )
        _check(
            int(config.adapter.condenser_rank) == 0,
            "adapter.use_dora=true requires adapter.condenser_rank=0.",
        )
        _check(
            str(config.adapter.lora_init).strip().lower()
            not in {"loftq", "lora_ga", "gora"},
            "adapter.use_dora=true supports kaiming, orthogonal, "
            "PiSSA, or EVA initialization; LoftQ and gradient-derived "
            "initializers require a different calibration derivative.",
        )
        _check(
            str(config.memory.frozen_weight_quantization).strip().lower() == "none"
            and str(config.memory.frozen_weight_quantization).strip().lower() != "fp8"
            and str(
                config.memory.frozen_weight_quantization_strategy
            ).strip().lower()
            in {"", "none", "disabled", "auto"}
            and not bool(
                str(config.memory.frozen_weight_packed_state_path).strip()
            ),
            "adapter.use_dora=true requires unpacked frozen weights.",
        )
    _check(
        not bool(config.adapter.use_lora_fa)
        or (
            float(config.adapter.rank_dropout) == 0.0
            and float(config.adapter.lora_parameter_dropout) == 0.0
            and str(config.adapter.timestep_rank_schedule).strip().lower() == "none"
            and float(config.adapter.timestep_band_min) == 0.0
            and float(config.adapter.timestep_band_max) == 1.0
        ),
        "adapter.use_lora_fa requires a fixed A projection and fixed B factor; "
        "it cannot be combined with LoRA dropout or timestep rank masks.",
    )
    _check(
        0.0 <= float(config.adapter.timestep_band_min)
        and float(config.adapter.timestep_band_min)
        < float(config.adapter.timestep_band_max)
        and float(config.adapter.timestep_band_max) <= 1.0,
        "adapter timestep band requires 0 <= timestep_band_min < "
        "timestep_band_max <= 1.",
    )
    _check(
        0.0 <= float(config.dataset.online_tag_shuffle_dropout) <= 1.0,
        "dataset.online_tag_shuffle_dropout must be in [0, 1].",
    )
    _check(
        int(config.dataset.online_tag_shuffle_keep_first_n_tags) >= 0,
        "dataset.online_tag_shuffle_keep_first_n_tags must be >= 0.",
    )
    _check(int(config.dataset.num_workers) >= 0, "dataset.num_workers must be >= 0.")
    _check(int(config.dataset.prefetch_factor) >= 1, "dataset.prefetch_factor must be >= 1.")
    _check(
        0.0 <= float(config.dataset.max_cache_skip_ratio) <= 1.0,
        "dataset.max_cache_skip_ratio must be in [0, 1].",
    )
    errors.extend(validate_training_policy_configs(config))
    _check(
        int(config.logging.save_every_n_steps) >= 1,
        "logging.save_every_n_steps must be >= 1.",
    )
    _check(
        math.isfinite(float(config.logging.async_checkpoint_max_gib))
        and float(config.logging.async_checkpoint_max_gib) >= 0.0,
        "logging.async_checkpoint_max_gib must be finite and >= 0.",
    )
    _check(
        not bool(config.logging.async_checkpoint)
        or float(config.logging.async_checkpoint_max_gib) >= 1 / 1024**3,
        "logging.async_checkpoint=true requires "
        "logging.async_checkpoint_max_gib to allow at least one byte.",
    )
    _check(
        int(config.logging.sample_every_n_steps) >= 0,
        "logging.sample_every_n_steps must be >= 0.",
    )
    _check(
        int(config.logging.sample_frame_count) >= 1,
        "logging.sample_frame_count must be >= 1.",
    )
    _check(float(config.logging.sample_cfg_scale) >= 0.0, "logging.sample_cfg_scale must be >= 0.")
    _check(
        int(config.logging.sample_blocks_to_swap) >= -1,
        "logging.sample_blocks_to_swap must be >= -1.",
    )
    _check(
        str(config.logging.sample_solver).strip().lower() in ALLOWED_SAMPLE_SOLVERS,
        "logging.sample_solver must be one of: "
        + ", ".join(sorted(ALLOWED_SAMPLE_SOLVERS))
        + ".",
    )
    if bool(config.training.ema_enabled):
        _check(
            0.0 < float(config.training.ema_decay) <= 1.0,
            "training.ema_decay must be in (0, 1] when ema_enabled=true.",
        )
    _posthoc_snapshot_interval = int(
        config.training.posthoc_ema_snapshot_every_n_steps
    )
    _check(
        _posthoc_snapshot_interval >= 0,
        "training.posthoc_ema_snapshot_every_n_steps must be >= 0.",
    )
    if bool(config.training.posthoc_ema_enabled):
        from mirai.core.training.optim.posthoc_ema import normalize_profile_stds

        _check(
            _posthoc_snapshot_interval > 0,
            "training.posthoc_ema_snapshot_every_n_steps must be > 0 when "
            "posthoc_ema_enabled=true.",
        )
        try:
            normalize_profile_stds(config.training.posthoc_ema_profile_stds)
        except ValueError as exc:
            errors.append(str(exc))
    else:
        _check(
            _posthoc_snapshot_interval == 0,
            "training.posthoc_ema_snapshot_every_n_steps must be 0 when "
            "posthoc_ema_enabled=false.",
        )

    if errors:
        raise ValueError("Invalid training runtime configuration:\n- " + "\n- ".join(errors))

    if bool(config.logging.tensorboard):
        require_module(
            "torch.utils.tensorboard",
            reason="logging.tensorboard=true requires the 'tensorboard' package to be installed.",
        )
    if bool(config.logging.wandb):
        require_module(
            "wandb",
            reason="logging.wandb=true requires the 'wandb' package to be installed.",
        )
    if int(config.logging.sample_every_n_steps) > 0:
        has_video_writer = True
        try:
            importlib.import_module("av")
        except ModuleNotFoundError:
            has_video_writer = False
        if not has_video_writer:
            require_module(
                "PIL",
                reason=(
                    "logging.sample_every_n_steps > 0 requires either 'av' for MP4 previews "
                    "or 'Pillow' for PNG fallback previews."
                ),
            )
