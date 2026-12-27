"""Model-agnostic sparse-MoE trainer."""

from __future__ import annotations

import inspect
from typing import Any

from mirai.config.runtime_policy import validate_native_backend_availability
from mirai.config.schema import TrainingConfig
from mirai.core.models.providers import (
    get_model_family_provider,
    load_configured_model_provider_module,
)
from mirai.core.registry import (
    LossRegistry,
    ObjectiveRegistry,
    StrategyRegistry,
)
from mirai.core.tensors import to_jsonable, to_list, to_python_scalar
from mirai.core.training.objectives.engine import (
    TrainingLossResult,
    compute_training_loss,
    evaluate_prepared_task_loss,
)
from mirai.core.training.objectives.flow_loss import apply_noise_offset
from mirai.core.training.residency.memory_safety import (
    assert_system_memory_headroom,
    configure_memory_safety,
)
from mirai.core.training.residency.activation_offload import (
    ActivationOffloadPolicy,
    prepare_activation_offload,
)
from mirai.core.training.residency.activation_compression import (
    activation_compression_context,
)
from mirai.core.training.objectives.sampling import (
    NoiseGenerator,
    build_timestep_sampler,
)
from mirai.core.training.lifecycle.session_state import (
    capture_torch_rng_state,
    restore_torch_rng_state,
)
from mirai.core.training.runtime.trainer import (
    initialize_trainer_runtime,
    resolve_weight_residency_strategy,
)
from mirai.core.training.training_policy import TrainingPolicySet
from mirai.core.training.training_policy import load_training_policy_modules

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


class Trainer:
    def __init__(self, config: TrainingConfig):
        self._training_paged_pool = None
        pool_training = getattr(config.memory, "unified_paged_vram_pool_training", False)
        if type(pool_training) is not bool:
            raise ValueError("memory.unified_paged_vram_pool_training must be a boolean.")
        if config.memory.unified_paged_vram_pool and not pool_training:
            raise ValueError("memory.unified_paged_vram_pool is inference-only and cannot be used by Trainer.")
        if pool_training and not config.memory.unified_paged_vram_pool:
            raise ValueError("memory.unified_paged_vram_pool_training requires memory.unified_paged_vram_pool=true.")
        if getattr(config.memory, "unified_paged_vram_direct_fp4", False):
            raise ValueError("memory.unified_paged_vram_direct_fp4 is inference-only and cannot be used by Trainer.")
        self.config = config
        configure_memory_safety(config.memory)
        assert_system_memory_headroom(context="model construction")
        load_configured_model_provider_module(config)
        load_training_policy_modules(
            getattr(config.training, "policy_modules", ())
        )
        provider = get_model_family_provider(config.model.type)
        if provider is None:
            raise ValueError(
                f"Model family '{config.model.type}' has no registered provider."
            )
        family_param_errors = provider.validate_family_params(
            dict(getattr(config.model.params, "family_params", {}) or {})
        )
        if family_param_errors:
            joined = "\n".join(f"- {message}" for message in family_param_errors)
            raise ValueError(
                "[trainer] Model-family parameter validation failed before "
                f"pipeline construction:\n{joined}"
            )
        validate_native_backend_availability(config, entrypoint="trainer")
        if config.memory.frozen_weight_backward_precision != "bf16":
            from mirai.core.models.compressed_weights.quantization.sm120_fp8_dx import (
                probe_sm120_scaled_mm_backward_support,
            )

            status = probe_sm120_scaled_mm_backward_support(config.memory.frozen_weight_backward_precision)
            if not status.available:
                raise RuntimeError(status.reason)
        model_cls = provider.require_pipeline_type()
        strategy_cls = StrategyRegistry.get(config.strategy.type)
        self.loss_fn = LossRegistry.get(config.training.loss_function)
        self.objective = ObjectiveRegistry.get(config.training.objective)()
        if torch is None:
            self.objective.configure(config)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.training.seed) + 10_003)
                self.objective.configure(config)

        if torch is None:
            self.pipeline = _instantiate_model_pipeline(model_cls, config)
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.training.seed))
                self.pipeline = _instantiate_model_pipeline(model_cls, config)
        if config.training.fused_dit_block:
            from mirai.core.models.fused_dit_triton import FusedDiTBlockPolicy

            self.pipeline.configure_fused_dit_block(FusedDiTBlockPolicy(enabled=True))
        if config.training.sparse_video_attention_train_mode != "none":
            from mirai.core.models.block_sparse_video_attention import SparseVideoAttentionTrainPolicy

            self.pipeline.configure_sparse_video_attention_train(SparseVideoAttentionTrainPolicy(
                mode=config.training.sparse_video_attention_train_mode,
                density=config.training.sparse_video_attention_density,
                sla_linear_weight=config.training.sla_linear_weight,
            ))
        lazy_backward = getattr(config.training, "lazy_sparse_attention_backward", False)
        if type(lazy_backward) is not bool:
            raise ValueError("training.lazy_sparse_attention_backward must be a boolean.")
        if lazy_backward:
            from mirai.core.models.lazy_sparse_backward_attention import LazySparseBackwardPolicy
            policy = LazySparseBackwardPolicy.from_training_config(config)
            configure = getattr(self.pipeline, "configure_lazy_sparse_backward", None)
            if not callable(configure):
                raise ValueError("The model provider does not support lazy sparse attention backward.")
            configure(policy)
        self.training_policies = TrainingPolicySet.from_config(config)
        self.training_policies.configure_pipeline(self.pipeline)
        assert_system_memory_headroom(context="model construction")
        runtime_setup = initialize_trainer_runtime(
            config=self.config,
            pipeline=self.pipeline,
        )
        if config.memory.dual_orientation_packed_backward:
            from mirai.core.models.compressed_weights.execution.dual_orientation import install_dual_orientation

            self.dual_orientation_cache = install_dual_orientation(self.pipeline.transformer, config.memory)
        if config.training.spatiotemporal_token_merge_ratio:
            provider.configure_token_merge(self.pipeline, config.training.spatiotemporal_token_merge_ratio)
        self.runtime_policy_notes = runtime_setup.runtime_policy_notes
        self.fp8_frozen_weights_enabled = runtime_setup.fp8_frozen_weights_enabled
        self.frozen_weight_quantization = runtime_setup.frozen_weight_quantization
        self.requested_weight_residency_strategy = (
            runtime_setup.requested_weight_residency_strategy
        )
        self.weight_residency_strategy = runtime_setup.weight_residency_strategy
        self.expert_weight_access = runtime_setup.expert_weight_access
        self.expert_dequant_chunk_size = runtime_setup.expert_dequant_chunk_size
        self.quantize_experts_on_load = runtime_setup.quantize_experts_on_load
        self.router_quantization = runtime_setup.router_quantization
        self.moe_kernel_backend = runtime_setup.moe_kernel_backend
        self.trainable_parameter_offload = runtime_setup.trainable_parameter_offload
        self.memory_feature_notes = runtime_setup.memory_feature_notes
        self._forward_fn = runtime_setup.forward_fn
        self.compile_enabled = runtime_setup.compile_enabled
        self.compile_warning = runtime_setup.compile_warning
        self._compilation_session = runtime_setup.compilation_session
        self._tape_sac_controller = None
        if str(config.memory.activation_checkpointing_policy).strip().lower() == "tape_sac":
            from mirai.core.training.residency.selective_checkpoint import make_tape_sac_policy

            self._tape_sac_controller = make_tape_sac_policy(
                config.memory.tape_sac_budget_gib,
                recompute_moe_act=bool(config.memory.tape_sac_recompute_moe_act),
                dependency_search=config.memory.tape_sac_dependency_search,
                reload_cost_ms_per_gb=config.memory.tape_sac_reload_cost_ms_per_gb,
                layer_profile_path=config.memory.tape_sac_layer_profile_path,
                architecture=config.model.type,
            )
        self.loss_spike_detector = None
        loss_spike_mode = str(getattr(config.training, "loss_spike_detection", "off")).strip().lower()
        if loss_spike_mode != "off":
            from pathlib import Path

            from mirai.core.training.runtime.loss_spike import (
                LossSpikeConfig,
                TimestepLossSpikeDetector,
            )

            self.loss_spike_detector = TimestepLossSpikeDetector(
                LossSpikeConfig(
                    mode=loss_spike_mode,
                    zscore_threshold=float(config.training.loss_spike_zscore_threshold),
                    grad_norm_multiplier=float(config.training.loss_spike_grad_norm_multiplier),
                    warmup_steps=int(config.training.loss_spike_warmup_steps),
                    timestep_buckets=int(config.training.loss_spike_timestep_buckets),
                    snapshot_dir=str(Path(config.logging.output_dir) / "spike_snapshots"),
                ),
                auto_record=False,
            )
        if getattr(runtime_setup, "replay", None) is not None:
            self.objective.replay = runtime_setup.replay
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.training.seed) + 10_004)
                runtime_setup.replay.configure(self.objective, self.pipeline)
        self._place_objective_trainables()
        self._activation_offload_session = prepare_activation_offload(
            pipeline=self.pipeline,
            policy=ActivationOffloadPolicy.from_training_config(
                self.config.training
            ),
        )
        self.strategy = strategy_cls(config.strategy)
        prepare_params = inspect.signature(self.strategy.prepare_inputs).parameters
        self._strategy_prepare_accepts_training = "training" in prepare_params
        self._strategy_prepare_accepts_objective = "objective" in prepare_params
        self.timestep_sampler = build_timestep_sampler(
            mode=config.training.timestep_sampling,
            seed=config.training.seed,
            eps=config.training.timestep_eps,
            mean=config.training.timestep_sampling_mean,
            std=config.training.timestep_sampling_std,
            mode_scale=config.training.timestep_sampling_mode_scale,
            stratified=bool(getattr(config.training, "timestep_stratified", False)),
            schedule=str(getattr(config.training, "timestep_schedule", "")),
        )
        if float(getattr(config.training, "maskdit_mask_ratio", 0.0)) > 0.0:
            configure_maskdit = getattr(self.pipeline, "configure_maskdit", None)
            if callable(configure_maskdit):
                configure_maskdit(
                    mask_ratio=float(config.training.maskdit_mask_ratio),
                    unmasked_tail_fraction=float(
                        getattr(config.training, "maskdit_unmasked_tail_fraction", 0.15)
                    ),
                    seed=int(config.training.seed),
                )
        self.noise_generator = NoiseGenerator(seed=config.training.seed + 1)
        self.routing_batch_profile = None
        if config.training.routing_batch_profile:
            from mirai.core.training.data.routing_batches import RoutingBatchProfile

            if (
                config.strategy.type != "text_to_video" or config.training.objective != "flow_matching"
                or config.dataset.online_temporal_resampling or self.training_policies.active_names
            ):
                raise ValueError(
                    "Routing batch profiles require text-to-video flow matching and deterministic record selection."
                )
            self.routing_batch_profile = RoutingBatchProfile.load(config.training.routing_batch_profile)

        model_errors = self.pipeline.validate_config(config)
        if (getattr(config.model.params, "vsqa_training", False)
                and not getattr(self.pipeline, "supports_vsqa_training_progress", lambda: False)()):
            model_errors.append("The model provider does not support trainable VSQA.")
        strategy_errors = self.strategy.validate_config()
        strategy_param_errors = self.strategy.validate_params()
        all_errors = [*model_errors, *strategy_errors, *strategy_param_errors]
        if all_errors:
            joined = "\n".join(f"- {e}" for e in all_errors)
            raise ValueError(f"Config validation failed:\n{joined}")

        if pool_training:
            self._initialize_training_paged_pool()

    def _initialize_training_paged_pool(self) -> None:
        from mirai.core.training.residency.unified_paged_pool import TrainingPagedPoolManager

        pipeline = self.pipeline
        device = torch.device(getattr(pipeline, "device", None) or "cpu")
        parameters = getattr(pipeline, "parameters", None)
        if device.type != "cuda" and callable(parameters):
            device = next((p.device for p in parameters() if p.is_cuda), torch.device("cpu"))
        if device.type != "cuda":
            device = torch.device("cpu")
        capacity = int(self.config.memory.unified_paged_vram_pool_gib * 1024**3)
        if device.type == "cpu":
            capacity = min(capacity, 16 * 1024**2)
        page_bytes = 2 * 1024**2 if capacity >= 2 * 1024**2 else 4096
        capacity = capacity // page_bytes * page_bytes
        get_planner = getattr(pipeline, "get_device_residency_planner", None)
        planner = get_planner() if callable(get_planner) else None
        if planner is not None and not planner.enabled:
            planner = None

        manager = TrainingPagedPoolManager(capacity, page_bytes=page_bytes, device=device, planner=planner)
        try:
            pipeline._training_paged_pool = manager
            bind = getattr(pipeline, "bind_training_paged_pool", None)
            if callable(bind):
                bind(manager)
        except BaseException:
            manager.close()
            raise
        self._training_paged_pool = manager

    def close(self) -> None:
        try:
            if self._training_paged_pool is not None:
                self._training_paged_pool.close()
                self.pipeline._training_paged_pool = None
                self._training_paged_pool = None
        finally:
            close = getattr(self.pipeline, "close_packed_streams", None)
            if callable(close):
                close()

    @staticmethod
    def _resolve_weight_residency_strategy(config: TrainingConfig) -> str:
        return resolve_weight_residency_strategy(config)

    def _validate_input_batch(self, batch: dict[str, Any]) -> None:
        if torch is None:  # pragma: no cover
            return
        for field in ("latents", "text_embeds"):
            value = batch.get(field)
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                raise ValueError(
                    f"Non-finite input tensor detected in batch field '{field}'."
                )

    def _sampling_state_dict(self) -> dict[str, Any]:
        return {
            "timestep_sampler": self.timestep_sampler.state_dict(),
            "noise_generator": self.noise_generator.state_dict(),
        }

    def _load_sampling_state_dict(self, state: dict[str, Any]) -> None:
        timestep_state = state.get("timestep_sampler")
        if isinstance(timestep_state, dict):
            self.timestep_sampler.load_state_dict(timestep_state)
        noise_state = state.get("noise_generator")
        if isinstance(noise_state, dict):
            self.noise_generator.load_state_dict(noise_state)

    def _pipeline_is_training(self) -> bool:
        if hasattr(self.pipeline, "training"):
            return bool(getattr(self.pipeline, "training"))
        return bool(getattr(self.pipeline, "_is_training", True))

    def begin_validation(self) -> dict[str, Any]:
        state = {
            "sampling": self._sampling_state_dict(),
            "torch_rng": capture_torch_rng_state(),
            "pipeline_was_training": self._pipeline_is_training(),
            "objective_was_training": self._objective_is_training(),
        }
        self.pipeline.eval()
        self.objective.train(False)
        return state

    def end_validation(self, state: dict[str, Any]) -> None:
        restore_torch_rng_state(state.get("torch_rng"))
        sampling_state = state.get("sampling")
        if isinstance(sampling_state, dict):
            self._load_sampling_state_dict(sampling_state)
        if bool(state.get("pipeline_was_training", True)):
            self.pipeline.train()
        else:
            self.pipeline.eval()
        self.objective.train(
            bool(state.get("objective_was_training", True))
        )

    def compute_validation_loss(self, batch: dict[str, Any]):
        result = self.compute_loss_result(
            batch,
            training=False,
            gradient_accumulation=1,
        )
        return result.loss_pre_accum

    def set_training_progress(self, *, step: int, max_steps: int) -> float:
        from mirai.core.training.masking import resolve_training_progress

        progress = resolve_training_progress(step=int(step), max_steps=int(max_steps))
        set_sampler_progress = getattr(self.timestep_sampler, "set_progress", None)
        if callable(set_sampler_progress):
            set_sampler_progress(progress)
        set_maskdit_progress = getattr(self.pipeline, "set_maskdit_progress", None)
        if callable(set_maskdit_progress):
            set_maskdit_progress(progress)
        return progress

    def _predict_once(self, inputs: Any) -> Any:
        try:
            with self._activation_saved_tensor_context(inputs) as tape:
                extra_kwargs = dict(inputs.extra_forward_kwargs)
                if (
                    float(getattr(self.config.training, "maskdit_mask_ratio", 0.0)) > 0.0
                    and inputs.loss_mask is not None
                    and "loss_mask" not in extra_kwargs
                ):
                    extra_kwargs["loss_mask"] = inputs.loss_mask
                result = self._forward_fn(
                    noisy_latents=inputs.noisy_latents,
                    timesteps=inputs.timestep,
                    text_embeds=inputs.text_embeds,
                    **extra_kwargs,
                )
                if tape is not None:
                    tape.set_output(result)
                return result
        except Exception as exc:
            if self.compile_enabled:
                warning = (
                    "training.compile=true was disabled after a compiled-region "
                    f"runtime error: {exc}"
                )
                self._compilation_session.disable(warning=warning)
                self.compile_enabled = False
                self.compile_warning = warning
                self._forward_fn = self.pipeline.forward
                with self._activation_saved_tensor_context(inputs):
                    return self._forward_fn(
                        noisy_latents=inputs.noisy_latents,
                        timesteps=inputs.timestep,
                        text_embeds=inputs.text_embeds,
                        **inputs.extra_forward_kwargs,
                    )
            else:
                raise

    def _predict(self, inputs: Any) -> Any:
        return self.training_policies.predict(
            pipeline=self.pipeline,
            inputs=inputs,
            predict=self._predict_once,
            training=self._pipeline_is_training(),
        )

    def prepare_calibration_inputs(
        self,
        batch: dict[str, Any],
        *,
        training: bool = False,
    ) -> Any:
        """Build one deterministic provider-owned forward input without a loss."""

        self._validate_input_batch(batch)
        self.training_policies.before_forward(
            self.pipeline,
            batch,
            training=bool(training),
        )
        kwargs: dict[str, Any] = {
            "batch": batch,
            "pipeline": self.pipeline,
            "timestep_sampler": self.timestep_sampler,
            "noise_generator": self.noise_generator,
        }
        if self._strategy_prepare_accepts_training:
            kwargs["training"] = bool(training)
        if self._strategy_prepare_accepts_objective:
            kwargs["objective"] = self.objective
        return self.strategy.prepare_inputs(**kwargs)

    def prepare_objective_calibration_inputs(
        self,
        batch: dict[str, Any],
        *,
        training: bool = False,
    ) -> Any:
        """Prepare one input with the configured objective-side noise offset."""

        inputs = self.prepare_calibration_inputs(batch, training=training)
        offset = float(self.config.training.noise_offset)
        if offset != 0.0:
            inputs.noise = apply_noise_offset(inputs.noise, offset)
            objective_timesteps = (
                inputs.timestep
                if inputs.objective_timestep is None
                else inputs.objective_timestep
            )
            inputs.noisy_latents = self.objective.corrupt(
                pipeline=self.pipeline,
                clean_latents=inputs.clean_latents,
                noise=inputs.noise,
                timesteps=objective_timesteps,
            )
        return inputs

    def predict_calibration_inputs(self, inputs: Any) -> Any:
        """Run a previously prepared input through the configured pipeline."""

        return self._predict(inputs)

    def predict_objective_calibration_inputs(
        self,
        inputs: Any,
        *,
        training: bool = False,
    ) -> Any:
        """Run the configured objective on one already prepared input."""

        return self.objective.predict(
            inputs=inputs,
            predict=self._predict,
            pipeline=self.pipeline,
            config=self.config,
            training=bool(training),
        )

    def evaluate_calibration_task_loss(
        self,
        *,
        batch: dict[str, Any],
        inputs: Any,
        prediction: Any,
    ) -> TrainingLossResult:
        """Evaluate the native task loss without resampling the prepared input."""

        return evaluate_prepared_task_loss(
            config=self.config,
            batch=batch,
            pipeline=self.pipeline,
            strategy=self.strategy,
            objective=self.objective,
            loss_fn=self.loss_fn,
            inputs=inputs,
            prediction=prediction,
        )

    def get_compilation_diagnostics(self) -> dict[str, Any]:
        """Return current compile regions, token buckets, and compiler counters."""
        return self._compilation_session.diagnostics()

    def compute_loss_result(
        self,
        batch: dict[str, Any],
        *,
        training: bool = True,
        gradient_accumulation: int | None = None,
    ) -> TrainingLossResult:
        from mirai.core.models.providers import get_model_family_provider

        provider = get_model_family_provider(str(self.config.model.type))
        if provider is not None and not provider.is_trainable_config(self.config):
            raise ValueError(
                f"Model family '{self.config.model.type}' is inference-only and does not "
                "support training, dry-run, or loss computation."
            )
        self._validate_input_batch(batch)
        self.training_policies.before_forward(
            self.pipeline,
            batch,
            training=bool(training),
        )
        result = compute_training_loss(
            config=self.config,
            batch=batch,
            pipeline=self.pipeline,
            strategy=self.strategy,
            objective=self.objective,
            loss_fn=self.loss_fn,
            timestep_sampler=self.timestep_sampler,
            noise_generator=self.noise_generator,
            predict=self._predict,
            strategy_prepare_accepts_training=self._strategy_prepare_accepts_training,
            strategy_prepare_accepts_objective=self._strategy_prepare_accepts_objective,
            training=training,
            gradient_accumulation=gradient_accumulation,
            prediction_auxiliary_losses=(
                self.training_policies.prediction_auxiliary_losses
            ),
            prepared_loss=self.training_policies.prepared_loss,
        )
        return result

    def compute_loss(
        self,
        batch: dict[str, Any],
        *,
        training: bool = True,
        gradient_accumulation: int | None = None,
    ):
        result = self.compute_loss_result(
            batch,
            training=training,
            gradient_accumulation=gradient_accumulation,
        )
        return result.loss, result.raw_metrics()

    def train_step(self, batch: dict[str, Any]) -> dict[str, Any]:
        result = self.compute_loss_result(batch)
        return {
            "loss": to_python_scalar(result.loss),
            "loss_pre_accum": to_python_scalar(result.loss_pre_accum),
            "per_sample_loss": to_list(result.per_sample_loss),
            "loss_weights": to_list(result.loss_weights),
            "weighted_loss": to_list(result.weighted_loss),
            "timesteps": to_list(result.timesteps),
            "auxiliary_losses": to_jsonable(result.auxiliary_losses or {}),
            "diagnostics": to_jsonable(result.diagnostics or {}),
        }

    def dry_run(self) -> dict[str, Any]:
        batch_size = self.config.training.batch_size
        batch = {
            "latents": [0.1 + (0.1 * i) for i in range(batch_size)],
            "text_embeds": [1.0] * batch_size,
        }
        return self.train_step(batch)

    def _objective_is_training(self) -> bool:
        adaptive = getattr(self.objective, "_adaptive_weighting", None)
        return bool(getattr(adaptive, "training", True))

    def _place_objective_trainables(self) -> None:
        pipeline_parameters = list(self.pipeline.get_trainable_parameters())
        if not pipeline_parameters:
            return
        self.objective.to(device=pipeline_parameters[0].device)

    def get_named_trainable_parameters(self):
        pipeline_parameters = tuple(
            self.pipeline.get_named_trainable_parameters()
        )
        objective_parameters = tuple(
            (f"objective.{name}", parameter)
            for name, parameter in self.objective.get_named_trainable_parameters()
        )
        return (*pipeline_parameters, *objective_parameters)

    def get_trainable_parameters(self):
        return tuple(
            parameter
            for _name, parameter in self.get_named_trainable_parameters()
        )

    def state_dict(self) -> dict[str, Any]:
        state = {
            "pipeline": self.pipeline.state_dict(),
            "seed": self.config.training.seed,
            "timestep_sampler": self.timestep_sampler.state_dict(),
            "noise_generator": self.noise_generator.state_dict(),
        }
        if self.training_policies.active_names:
            state["training_policies"] = self.training_policies.state_dict()
        if self._tape_sac_controller is not None:
            state["tape_sac"] = self._tape_sac_controller.state_dict()
        if self.loss_spike_detector is not None:
            state["loss_spike_detector"] = self.loss_spike_detector.state_dict()
        objective_state = self.objective.state_dict()
        if objective_state:
            state["objective"] = objective_state
        if float(getattr(self.config.training, "maskdit_mask_ratio", 0.0)) > 0.0:
            get_maskdit_rng = getattr(self.pipeline, "get_maskdit_rng_state", None)
            if callable(get_maskdit_rng):
                maskdit_rng = get_maskdit_rng()
                if maskdit_rng is not None:
                    state["maskdit_rng"] = maskdit_rng
        return state

    def _activation_saved_tensor_context(self, inputs: Any):
        training = self.config.training
        if self._tape_sac_controller is not None and torch is not None and torch.is_grad_enabled():
            values = (inputs.noisy_latents, inputs.timestep, inputs.text_embeds,
                      inputs.extra_forward_kwargs)
            return self._tape_sac_controller.context(values, self.pipeline)
        if bool(training.activation_compression):
            return activation_compression_context(
                enabled=True,
                rank=int(training.activation_compression_rank),
                min_bytes=int(training.activation_compression_min_mib) * 1024**2,
                seed=int(training.seed),
                codec=str(training.activation_compression_codec),
                block_size=int(training.activation_compression_block_size),
            )
        return self._activation_offload_session.context()

    def get_activation_offload_diagnostics(self) -> dict[str, Any]:
        return self._activation_offload_session.diagnostics()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("Checkpoint trainer_state must be a mapping.")
        tape_state = state.get("tape_sac")
        staged_tape = None
        if self._tape_sac_controller is not None:
            if not isinstance(tape_state, dict):
                raise ValueError("Checkpoint trainer_state has no TapeSAC policy state.")
            staged_tape = type(self._tape_sac_controller)(
                self._tape_sac_controller.budget_bytes,
                recompute_moe_act=self._tape_sac_controller.recompute_moe_act,
                dependency_search=self._tape_sac_controller.dependency_search,
                reload_cost_ms_per_gb=self._tape_sac_controller.reload_cost_ms_per_gb,
                layer_profile_path=self._tape_sac_controller.layer_profile_path,
                architecture=self._tape_sac_controller.architecture,
            )
            staged_tape.load_state_dict(tape_state)
        elif tape_state is not None:
            raise ValueError("Checkpoint requires the TapeSAC activation policy.")
        spike_state = state.get("loss_spike_detector")
        staged_spike = None
        if self.loss_spike_detector is not None:
            if not isinstance(spike_state, dict):
                raise ValueError("Checkpoint trainer_state has no loss_spike_detector state.")
            staged_spike = type(self.loss_spike_detector)(
                self.loss_spike_detector.config,
                timestep_bounds=self.loss_spike_detector._bounds,
                auto_record=self.loss_spike_detector._auto_record,
            )
            staged_spike.load_state_dict(spike_state)
        elif spike_state is not None:
            raise ValueError("Checkpoint requires training.loss_spike_detection to be enabled.")
        self.pipeline.load_state_dict(state.get("pipeline", {}))
        if staged_tape is not None:
            self._tape_sac_controller = staged_tape
        if staged_spike is not None:
            self.loss_spike_detector = staged_spike
        timestep_sampler_state = state.get("timestep_sampler")
        if isinstance(timestep_sampler_state, dict):
            self.timestep_sampler.load_state_dict(timestep_sampler_state)
        else:
            raise ValueError("Checkpoint trainer_state has no timestep sampler state.")
        noise_state = state.get("noise_generator")
        if isinstance(noise_state, dict):
            self.noise_generator.load_state_dict(noise_state)
        else:
            raise ValueError("Checkpoint trainer_state has no noise-generator state.")
        policy_state = state.get("training_policies")
        if isinstance(policy_state, dict):
            self.training_policies.load_state_dict(policy_state)
        elif self.training_policies.active_names:
            raise ValueError(
                "Checkpoint has no training policy state but the current run has "
                f"active policies: {list(self.training_policies.active_names)}."
            )
        objective_state = state.get("objective")
        if isinstance(objective_state, dict):
            self.objective.load_state_dict(objective_state)
        elif self.objective.state_dict():
            raise ValueError(
                "Checkpoint has no objective state but the current objective "
                "owns trainable state."
            )
        if "maskdit_rng" in state:
            set_maskdit_rng = getattr(self.pipeline, "set_maskdit_rng_state", None)
            if callable(set_maskdit_rng):
                set_maskdit_rng(state["maskdit_rng"])


def _instantiate_model_pipeline(model_cls: Any, config: TrainingConfig) -> Any:
    factory = getattr(model_cls, "from_training_config", None)
    if callable(factory):
        return factory(config)
    return model_cls(config.model)
