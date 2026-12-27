"""Trainer parameter and optimizer/scheduler assembly for sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mirai.core.training.optim.optimizer import (
    OptimizerBuildResult,
    SELECTED_EXPERT_OPTIMIZER_TYPES,
    build_cpu_offload_optimizer,
    build_optimizer,
    warmup_optimizer_warning,
)
from mirai.core.training.optim.scheduler import build_scheduler


@dataclass(frozen=True)
class TrainingRuntimeComponents:
    params: list[Any]
    named_params: list[tuple[str, Any]]
    optimizer_result: Any
    scheduler: Any
    warmup_warning: str


def build_training_runtime_components(
    *,
    trainer: Any,
    config: Any,
) -> TrainingRuntimeComponents:
    params = list(trainer.get_trainable_parameters())
    if not params:
        raise ValueError("No trainable parameters exposed by pipeline.")
    named_params = list(trainer.get_named_trainable_parameters())
    selected_expert_optimizer = (
        str(config.optimizer.type).strip().lower()
        in SELECTED_EXPERT_OPTIMIZER_TYPES
    )
    plan_getter = getattr(
        trainer.pipeline,
        "get_selected_expert_parameter_plan",
        None,
    )
    selected_expert_plan = (
        dict(plan_getter())
        if selected_expert_optimizer and callable(plan_getter)
        else {}
    )
    if selected_expert_optimizer and not selected_expert_plan:
        raise ValueError("Selected-expert optimizer has no bound per-parameter plan.")
    selected_expert_roles = None
    if getattr(config.adapter, "selected_expert_mixed_roles", False):
        selected_expert_roles = dict(trainer.pipeline.get_selected_expert_parameter_roles())
        names = [name for name, _ in named_params]
        parameter_ids = [id(parameter) for _, parameter in named_params]
        if (len(set(names)) != len(names) or len(set(parameter_ids)) != len(parameter_ids)
                or set(names) != set(selected_expert_roles)):
            raise ValueError("Mixed selected-expert roles must cover every trainable parameter exactly once.")
    lora_pairs: tuple[Any, ...] = ()
    optimizer_type_key = str(config.optimizer.type).strip().lower()
    if optimizer_type_key in {
        "lora_pro_adamw",
        "lora_muon",
        "lora_muon_hybrid",
    }:
        from mirai.core.training.optim.lora_pairs import (
            collect_lora_factor_pairs,
        )

        training_model = trainer.pipeline.get_training_model()
        if training_model is None:
            raise ValueError("Paired LoRA optimizer requires a training model.")
        if optimizer_type_key == "lora_pro_adamw":
            optimizer_name = "LoRA-Pro"
        elif optimizer_type_key == "lora_muon_hybrid":
            optimizer_name = "LoRA-Muon-Hybrid"
        else:
            optimizer_name = "LoRA-Muon"
        lora_pairs = collect_lora_factor_pairs(
            training_model,
            consumer=optimizer_name,
            include_only_trainable=(optimizer_type_key == "lora_muon_hybrid"),
            allow_zero_runtime_scale=(optimizer_type_key == "lora_muon_hybrid"),
            trainable_param_ids=(
                {id(param) for param in params}
                if optimizer_type_key == "lora_muon_hybrid"
                else None
            ),
        )
    if str(config.optimizer.type).strip().lower() in {"async_cpu_adamw", "async_cpu_flash_adamw"}:
        from mirai.core.training.training_policy import TrainingPolicy

        for policy in getattr(getattr(trainer, "training_policies", None), "_policies", ()):
            if (type(policy).before_optimizer_step is not TrainingPolicy.before_optimizer_step
                    or type(policy).after_optimizer_step is not TrainingPolicy.after_optimizer_step):
                raise ValueError(f"Asynchronous CPU AdamW does not support optimizer hooks from {policy.name}.")
    expert_decay = config.optimizer.moe_weight_decay
    if (
        optimizer_type_key == "adamw_8bit_sr" and expert_decay is None
        and config.model.params.num_experts > 0
        and 0 < config.model.params.experts_per_token <= config.model.params.num_experts
    ):
        from mirai.core.training.optim.adamw_8bit_sr import routed_expert_decay

        expert_decay = routed_expert_decay(
            config.optimizer.weight_decay,
            top_k=config.model.params.experts_per_token,
            num_experts=config.model.params.num_experts,
        )
    optimizer_result = build_optimizer(
        zenflow_async_offload=config.optimizer.zenflow_async_offload,
        zenflow_hot_expert_fraction=config.optimizer.zenflow_hot_expert_fraction,
        zenflow_cold_update_interval=config.optimizer.zenflow_cold_update_interval,
        params=params,
        named_params=named_params,
        optimizer_type=config.optimizer.type,
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
        weight_decay_filter=config.optimizer.weight_decay_filter,
        loraplus_lr_ratio=config.optimizer.loraplus_lr_ratio,
        module_lr_multipliers=config.adapter.lr_multipliers,
        allow_fallback=config.optimizer.allow_fallback,
        selected_expert_ids=(),
        selected_expert_plan=selected_expert_plan,
        selected_expert_parameter_roles=selected_expert_roles,
        stochastic_rounding=config.optimizer.stochastic_rounding,
        prodigy_beta3=config.optimizer.prodigy_beta3,
        prodigy_decouple=config.optimizer.prodigy_decouple,
        prodigy_use_bias_correction=config.optimizer.prodigy_use_bias_correction,
        prodigy_safeguard_warmup=config.optimizer.prodigy_safeguard_warmup,
        prodigy_d0=config.optimizer.prodigy_d0,
        prodigy_d_coef=config.optimizer.prodigy_d_coef,
        prodigy_growth_rate=config.optimizer.prodigy_growth_rate,
        prodigy_slice_p=config.optimizer.prodigy_slice_p,
        lora_pairs=lora_pairs,
        lora_pro_damping=config.optimizer.lora_pro_damping,
        muon_state_quantization=config.optimizer.muon_state_quantization,
        muon_momentum=config.optimizer.muon_momentum,
        muon_nesterov=config.optimizer.muon_nesterov,
        muon_ns_steps=config.optimizer.muon_ns_steps,
        muon_eps=config.optimizer.muon_eps,
        muon_rms_target=config.optimizer.muon_rms_target,
        lora_muon_gauge_rebalance_interval=(
            config.optimizer.lora_muon_gauge_rebalance_interval
        ),
        lora_muon_gauge_rebalance_alpha=(
            config.optimizer.lora_muon_gauge_rebalance_alpha
        ),
        router_lr_scale=config.optimizer.router_lr_scale,
        moe_weight_decay=expert_decay,
        seed=config.training.seed,
    )
    if config.training.optimizer_cpu_offload and not config.optimizer.zenflow_async_offload:
        optimizer_result = OptimizerBuildResult(
            optimizer=build_cpu_offload_optimizer(
                optimizer_result.optimizer, named_params=named_params,
            ),
            resolved_type=optimizer_result.resolved_type,
            used_fallback=optimizer_result.used_fallback,
        )
    if bool(config.optimizer.in_backward_expert_step):
        active_policies = tuple(trainer.training_policies.active_names)
        if active_policies:
            raise ValueError(
                "In-backward expert updates do not support active training policies: "
                + ", ".join(active_policies)
                + "; policy optimizer hooks run after backward."
            )
        from mirai.core.training.optim.in_backward_experts import InBackwardExpertStep

        owner = InBackwardExpertStep(
            optimizer_result.optimizer, trainer.pipeline.get_training_model()
        )
        optimizer_result.optimizer._mirai_in_backward_experts = owner
    if (str(config.training.backward_compaction_mode).strip().lower() == "lrmoe"
            and str(config.adapter.type).strip().lower() == "selected_expert"):
        trainer.pipeline.configure_selected_expert_backward_compaction(optimizer_result.optimizer)
    trainer.training_policies.bind_optimizer(optimizer_result.optimizer)
    warning = warmup_optimizer_warning(
        optimizer_type=config.optimizer.type,
        warmup_steps=config.training.warmup_steps,
    )
    scheduler = build_scheduler(
        optimizer_result.optimizer,
        warmup_steps=config.training.warmup_steps,
        total_steps=config.training.max_steps,
        scheduler=config.optimizer.scheduler,
        num_cycles=config.optimizer.scheduler_num_cycles,
        power=config.optimizer.scheduler_power,
        min_lr_ratio=config.optimizer.min_lr_ratio,
    )
    return TrainingRuntimeComponents(
        params=params,
        named_params=named_params,
        optimizer_result=optimizer_result,
        scheduler=scheduler,
        warmup_warning=str(warning or ""),
    )
