"""Progressive teacher-forced QAD over a provider's native block sequence.

See https://arxiv.org/abs/2609.33601 for the local-to-global objective.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.optim.optimizer import SELECTED_EXPERT_OPTIMIZER_TYPES
from mirai.core.training.training_policy import TrainingPolicy, register_training_policy


_NAME = "theseus_qad"
_OPTIONS = frozenset({"enabled", "teacher", "warmup_steps", "gamma", "max_teacher_mib"})


def _options(config: Any) -> Mapping[str, Any]:
    return config.training.policy_options.get(_NAME, {})


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class TheseusSpec:
    model_type: str
    teacher: str
    warmup_steps: int
    gamma: float
    max_teacher_mib: int


def _spec(config: Any) -> TheseusSpec:
    options = _options(config)
    teacher = options.get("teacher")
    if teacher != "base":
        raise ValueError("teacher must explicitly select 'base'")
    steps = _positive_int(options.get("warmup_steps"), "warmup_steps")
    budget = _positive_int(options.get("max_teacher_mib"), "max_teacher_mib")
    gamma = options.get("gamma", 1.0)
    if isinstance(gamma, bool) or not isinstance(gamma, (float, int)):
        raise ValueError("gamma must be a finite non-negative number")
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be a finite non-negative number")
    if steps >= int(config.training.max_steps):
        raise ValueError("warmup_steps must leave at least one task-objective step")
    return TheseusSpec(str(config.model.type), teacher, steps, gamma, budget)


def _validate_config(config: Any) -> list[str]:
    options = _options(config)
    if type(options.get("enabled", False)) is not bool:
        return ["enabled must be a boolean"]
    if not bool(options.get("enabled", False)):
        return []
    errors = []
    unknown = sorted(set(options) - _OPTIONS)
    if unknown:
        errors.append("unknown option(s): " + ", ".join(str(key) for key in unknown))
    try:
        _spec(config)
    except (ValueError, TypeError, OverflowError) as exc:
        errors.append(str(exc))
    p, t, m, a, o = config.model.params, config.training, config.memory, config.adapter, config.optimizer
    provider = get_model_family_provider(str(config.model.type))
    if provider is None or not provider.theseus_qad:
        errors.append("the model provider does not support Theseus QAD")
    if (str(a.type).lower() != "selected_expert" or str(a.expert_selection).lower() != "all"
            or str(o.type).lower() not in SELECTED_EXPERT_OPTIMIZER_TYPES
            or not o.selected_expert_ids or bool(o.in_backward_expert_step)):
        errors.append("requires explicit selected experts and a deferred selected-expert optimizer")
    if (str(config.strategy.type).lower() != "text_to_video" or str(t.objective).lower() != "flow_matching"
            or str(t.loss_weighting).lower() != "uniform" or str(t.loss_bucket_normalization).lower() != "none"
            or t.masked_loss or float(t.prior_ratio) != 0.0
            or t.contrastive_flow_weight or t.latent_wavelet_loss_weight or int(t.batch_size) != 1):
        errors.append("requires physical batch_size=1 and unmasked, unweighted text-to-video flow matching without prior batches")
    if (str(t.fp4_training_recipe).lower() != "off" or str(t.gradient_checkpointing).lower() != "off"
            or str(m.activation_checkpointing_policy).lower() != "none" or t.compile
            or t.activation_cpu_offload or t.activation_compression or t.optimizer_cpu_offload
            or t.gradient_cpu_offload or t.blocks_to_swap or t.moe_token_chunk_size
            or str(t.backward_compaction_mode).lower() != "off" or t.lazy_sparse_attention_backward
            or m.trainable_parameter_offload or m.microbatch_weight_cache
            or str(m.hardware_policy).lower() != "disabled"
            or str(m.weight_residency_strategy).lower() not in {"auto", "disabled"}
            or str(m.frozen_weight_quantization).lower() != "none" or m.quantize_experts_on_load
            or str(m.router_quantization).lower() not in {"disabled", "off", "none"}
            or m.frozen_weight_packed_state_path or str(p.expert_weight_compression).lower() != "off"):
        errors.append("requires resident uncompressed weights without other low-bit, checkpoint, compile or offload paths")
    if (str(p.moe_expert_backend).lower() != "loop" or str(p.moe_routing_mode).lower() != "token_choice"
            or str(m.moe_kernel_backend).lower() not in {"auto", "torch"}
            or str(m.moe_routed_gemm).lower() != "disabled" or str(m.moe_expert_autograd).lower() != "standard"
            or str(m.expert_structured_sparsity).lower() not in {"", "disabled", "none"}
            or p.moe_chain_of_experts or p.moe_adjugate_experts or p.moe_lightweight_top_k
            or any(int(v) for v in (p.moe_zero_experts, p.moe_copy_experts, p.moe_constant_experts))
            or p.moe_layer_router_policy or p.moe_progressive_sparsification_policy
            or float(p.expert_subset_fraction) != 1.0 or p.moe_dynamic_topk_min or p.moe_dynamic_topk_average
            or p.moe_bias_update_rate or str(p.cache_aware_routing_mode).lower() != "off"):
        errors.append("requires unmodified token-choice routing and native loop experts")
    if (str(config.dataset.moe_routing.specialization_mode).lower() != "emergent"
            or p.moe_router_timestep_weight or p.moe_router_z_loss_weight
            or p.moe_router_similarity_loss_weight or p.moe_spatiotemporal_routing_weight
            or p.moe_phi_balance_weight or p.moe_router_variance_loss_weight
            or p.moe_expert_orthogonality_loss_weight or p.moe_swiglu_specialization_loss_weight
            or p.moe_cross_layer_coupling_loss_weight or p.moe_balance_grad_ratio_telemetry
            or (str(p.moe_balance_mode).lower() != "off" and p.moe_aux_loss_weight != 0)
            or str(p.moe_balance_scope).lower() != "microbatch"):
        errors.append("cannot combine with routing modifications or auxiliary expert objectives")
    if any(name != _NAME and bool(value.get("enabled", False))
           for name, value in t.policy_options.items()):
        errors.append("cannot combine with another training policy")
    return errors


class TheseusTrainingPolicy(TrainingPolicy):
    name = _NAME

    def __init__(self, spec: TheseusSpec) -> None:
        self.spec = spec
        self.teacher: Any | None = None
        self.qad: Any | None = None
        self.optimizer: Any | None = None

    def validate_peers(self, names: tuple[str, ...]) -> None:
        if names != (_NAME,):
            raise ValueError("Theseus cannot combine with another active training policy")

    def configure_pipeline(self, pipeline: Any) -> None:
        provider = get_model_family_provider(self.spec.model_type)
        if provider is None or not provider.theseus_qad:
            raise ValueError("The model provider does not support Theseus QAD")
        self.teacher = provider.build_theseus_qad_teacher(
            pipeline, max_bytes=self.spec.max_teacher_mib * 1024**2,
        )

    def validate_records(self, records: Sequence[Any]) -> list[str]:
        for record in records:
            if (str(record.get("source_type", "")).lower() == "regularization"
                    or float(record.get("source_loss_multiplier", 1.0)) != 1.0):
                return ["Theseus warmup cannot use regularization or source-weighted records"]
        return []

    def bind_optimizer(self, optimizer: Any) -> None:
        if self.optimizer is not None:
            if optimizer is not self.optimizer:
                raise ValueError("Theseus optimizer identity changed")
            return
        if self.teacher is None:
            raise RuntimeError("Theseus teacher must be configured before optimizer binding")
        self.qad = self.teacher.bind(optimizer, steps=self.spec.warmup_steps, gamma=self.spec.gamma)
        self.optimizer = optimizer

    def prepared_loss(self, *, pipeline: Any, inputs: Any, gradient_accumulation: int) -> Any | None:
        if self.qad is None or self.teacher is None or self.teacher.pipeline is not pipeline:
            raise RuntimeError("Theseus provider or optimizer is not bound")
        if self.qad.width is None:
            return None
        if inputs.loss_mask is not None:
            raise ValueError("Theseus warmup does not support masked losses")
        if int(inputs.noisy_latents.shape[0]) != 1:
            raise ValueError("Theseus warmup requires physical batch_size=1")
        from mirai.core.training.objectives.engine import TrainingLossResult

        loss = self.teacher.loss(inputs)
        metric = loss.detach().reshape(1)
        return TrainingLossResult(
            loss=loss / max(1, gradient_accumulation), loss_pre_accum=loss,
            per_sample_loss=metric, per_sample_loss_normalized=metric,
            loss_weights=metric.new_ones((1,)), weighted_loss=metric,
            timesteps=inputs.timestep, diagnostics={"theseus_width": self.qad.width},
        )

    def after_optimizer_step(self, optimizer: Any, *, applied: bool) -> None:
        if self.qad is None or optimizer is not self.optimizer:
            raise ValueError("Theseus optimizer binding changed")
        self.qad.advance(applied=applied)
        if self.qad.width is None:
            self.teacher.release_device()

    def validate_completed_steps(self, completed_steps: int) -> None:
        if self.qad is None or self.qad.step != min(completed_steps, self.spec.warmup_steps):
            raise ValueError("Theseus checkpoint step does not match completed optimizer steps")

    def state_dict(self) -> Mapping[str, Any]:
        if self.qad is None or self.teacher is None:
            raise RuntimeError("Theseus requires a bound optimizer before checkpointing")
        return {"schema_version": 1, "policy": asdict(self.spec),
                "teacher_sha256": self.teacher.fingerprint, "schedule": self.qad.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if (self.qad is None or self.teacher is None or state.get("schema_version") != 1
                or state.get("policy") != asdict(self.spec)
                or state.get("teacher_sha256") != self.teacher.fingerprint
                or not isinstance(state.get("schedule"), Mapping)):
            raise ValueError("Theseus checkpoint policy or base-teacher lineage mismatch")
        self.qad.load_state_dict(dict(state["schedule"]))
        if self.qad.width is None:
            self.teacher.release_device()

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        if self.teacher is None:
            raise RuntimeError("Theseus teacher has not been configured")
        return {**asdict(self.spec), "teacher_sha256": self.teacher.fingerprint,
                "teacher_resident_bytes_bound": self.teacher.resident_bytes_bound}


@register_training_policy(_NAME, validate_config=_validate_config)
def build_theseus_training_policy(config: Any) -> TheseusTrainingPolicy | None:
    if not bool(_options(config).get("enabled", False)):
        return None
    errors = _validate_config(config)
    if errors:
        raise ValueError("Theseus QAD: " + "; ".join(errors))
    return TheseusTrainingPolicy(_spec(config))
