"""Training-session assembly for the train CLI."""

from __future__ import annotations

from dataclasses import dataclass
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from mirai.core.training.adapters import (
    load_adapter_payload,
    normalize_adapter_state,
)
from mirai.core.training.calibration.gora import maybe_initialize_gora
from mirai.core.training.calibration.esft import maybe_initialize_esft
from mirai.core.training.data.curriculum import CurriculumSchedule
from mirai.core.training.lifecycle.session_components import build_training_runtime_components
from mirai.core.training.observability.dispatch import close_step_callbacks
from mirai.core.training.observability.events import TrainingEventBus
from mirai.core.training.lifecycle.session_callbacks import build_session_callback_context
from mirai.core.training.lifecycle.resume_validation import ResumeValidationResult
from mirai.core.training.lifecycle.session_resume import apply_resume_checkpoint
from mirai.core.training.lifecycle.session_context import build_session_artifact_context
from mirai.core.training.lifecycle.session_state import (
    TrainingRunState,
    build_checkpoint_payload,
    init_training_run_state,
    seed_torch_rng,
)
from mirai.core.training.control.live_control import LiveTrainingController
from mirai.core.training.control.live_control_actions import (
    TrainingRuntimeOverrides,
    build_training_runtime_overrides,
)
from mirai.core.training.data.schema import resolve_training_batch_schema
from mirai.core.training.residency.device_placement import (
    place_pipeline_on_device,
    resolve_compute_device,
    resolve_compute_dtype,
)
from mirai.core.training.data.loader import load_prepared_training_data
from mirai.core.training.data.preprocessing import ensure_cache_artifacts_for_training
from mirai.core.training.trainer import Trainer
from mirai.core.models.providers import (
    NativeCacheEncoderConfig,
    get_model_family_provider,
    load_configured_model_provider_module,
)


def _native_cache_config_for_training(config: Any) -> NativeCacheEncoderConfig:
    return NativeCacheEncoderConfig(
        enabled=True, model_type=str(config.model.type),
        variant=str(getattr(config.model.params, "variant", "")),
        model_path=str(config.model.path), dtype_name=str(config.model.dtype), max_frames=1,
        strict_assets=bool(getattr(config.model.params, "strict_native_assets", True)),
        text_encoder_path=str(getattr(config.model.params, "text_encoder_path", "")),
        text_encoder_weight_quantization=str(
            getattr(getattr(config, "inference", None), "text_encoder_weight_quantization", "none")
        ),
        family_params=dict(getattr(config.model.params, "family_params", {}) or {}),
    )


@dataclass
class TrainingSession:
    config: Any
    config_path: str
    runtime_policy_notes: list[str]
    trainer: Any
    compute_device: Any
    compute_dtype: Any
    run_id: str
    manifest: Any
    manifest_path: Path
    output_dir: Path
    ckpt_dir: Path
    train_records: list[dict[str, Any]]
    val_records: list[dict[str, Any]]
    temporal_base_ids: list[str]
    temporal_groups: dict[str, list[dict[str, Any]]]
    cache_data_access_mode: str
    indexed_cache_enabled: bool
    indexed_cache_metadata_path: str
    indexed_cache_tensor_path: str
    curriculum: Any
    params: list[Any]
    named_params: list[tuple[str, Any]]
    optimizer: Any
    optimizer_result: Any
    scheduler: Any
    rng: random.Random
    run_state: TrainingRunState
    grad_accum: int
    max_steps: int
    log_on_this_rank: bool
    callbacks: list[object]
    event_bus: TrainingEventBus
    live_control: LiveTrainingController | None
    runtime_overrides: TrainingRuntimeOverrides
    resumed: bool
    build_ckpt_payload: Callable[[int], dict[str, object]]
    resume_checkpoint_path: str
    resume_checkpoint_step: int
    resume_lineage_verified: bool
    resume_validation_warnings: list[str]
    gora_initialization_report: dict[str, Any] | None
    esft_calibration_report: dict[str, Any] | None
    expert_selection_report: Any = None

    def close_callbacks(self) -> None:
        close_updates = getattr(self.optimizer, "close_async_updates", None)
        try:
            if callable(close_updates):
                close_updates()
        finally:
            self._close_step_callbacks()

    def _close_step_callbacks(self) -> None:
        owner = getattr(self.optimizer, "_mirai_in_backward_experts", None)
        if owner is not None:
            owner.close()
        close_step_callbacks(self.callbacks)


def create_training_session(
    *,
    config: Any,
    config_path: str,
    runtime_policy_notes: list[str],
    output_dir: str | Path,
    resume_path: str = "",
    preserve_native_parameter_dtypes: bool = False,
) -> TrainingSession:
    load_configured_model_provider_module(config)
    provider = get_model_family_provider(str(config.model.type))
    if provider is not None and not provider.is_trainable_config(config):
        raise ValueError(
            f"Model family '{provider.model_type}' is inference-only and does not support training."
        )
    try:
        ensure_cache_artifacts_for_training(config)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    try:
        context = build_session_artifact_context(
            config=config,
            config_path=config_path,
            output_dir=output_dir,
            resume_path=str(resume_path or ""),
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    # Seed process-global Torch RNG before model/adapter construction. The
    # checkpoint restore below will replace this state on resume.
    seed_torch_rng(int(config.training.seed))
    trainer = Trainer(config)
    try:
        trainer.pipeline.validate_adapter_artifact_lineage(
            dataset_snapshot_id=str(context.manifest.dataset_snapshot_id),
            model_snapshot_id=str(context.manifest.model_snapshot_id),
            config_snapshot_id=str(context.manifest.config_snapshot_id),
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    compute_device = resolve_compute_device()
    compute_dtype = resolve_compute_dtype(config)
    place_pipeline_on_device(
        trainer.pipeline,
        device=compute_device,
        dtype=compute_dtype,
        residency_strategy=str(getattr(trainer, "weight_residency_strategy", "disabled")),
        **({"preserve_native_parameter_dtypes": True} if preserve_native_parameter_dtypes else {}),
    )
    trainer.objective.to(device=compute_device)
    if config.adapter.init_from and not resume_path:
        init_payload = load_adapter_payload(config.adapter.init_from)
        trainer.pipeline.load_adapter_state(
            normalize_adapter_state(init_payload, lora_format="auto")
        )
    batch_schema = resolve_training_batch_schema(
        model_type=config.model.type,
        strategy_type=config.strategy.type,
        strategy=trainer.strategy,
        pipeline=trainer.pipeline,
    )

    try:
        prepared_data = load_prepared_training_data(
            cache_path=config.dataset.cache_path,
            model_type=config.model.type,
            strategy_type=config.strategy.type,
            val_every_n_steps=int(config.training.val_every_n_steps),
            dataset_snapshot_id=str(context.dataset_snapshot.snapshot_id),
            model_variant=str(getattr(config.model.params, "variant", "")),
            model_component_id=str(
                context.manifest.model_snapshot_meta.get("model_component_id", "")
            ),
            batch_schema=batch_schema,
            native_cache_config=_native_cache_config_for_training(config),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))

    if config.training.layerwise_joint_host_budget_gib:
        from mirai.core.training.runtime.layerwise_microbatch import LayerwiseDatasetStorage

        trainer.layerwise_dataset_storage = LayerwiseDatasetStorage.from_prepared_data(prepared_data)

    policy_record_errors = trainer.training_policies.validation_errors(
        prepared_data.train_records
    )
    if policy_record_errors:
        raise SystemExit(
            "Training policy record validation failed:\n- "
            + "\n- ".join(policy_record_errors)
        )

    rng = random.Random(config.training.seed)
    calibration_run_state = SimpleNamespace(global_step=0)
    try:
        curriculum = CurriculumSchedule.from_config(
            config.training.curriculum,
            max_steps=int(config.training.max_steps),
        )
        if curriculum.uses_task_mix and config.strategy.type != "multi_task_video":
            raise ValueError(
                "training.curriculum.task_mix_schedule requires "
                "strategy.type='multi_task_video'."
            )
        if config.strategy.type == "multi_task_video" and not curriculum.uses_task_mix:
            raise ValueError(
                "strategy.type='multi_task_video' requires an enabled "
                "training.curriculum.task_mix_schedule."
            )
        if curriculum.uses_pool_mix and curriculum.uses_task_mix:
            raise ValueError(
                "training.curriculum.pool_mix_schedule cannot be combined with "
                "task_mix_schedule."
            )
        if curriculum.uses_pool_mix and config.strategy.type == "multi_task_video":
            raise ValueError(
                "training.curriculum.pool_mix_schedule cannot be combined with "
                "strategy.type='multi_task_video'."
            )
        if curriculum.uses_pool_mix and config.dataset.caption_format != "raw":
            raise ValueError(
                "training.curriculum.pool_mix_schedule requires "
                "dataset.caption_format='raw'."
            )
        curriculum.validate_records(
            prepared_data.train_records,
            max_steps=int(config.training.max_steps),
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    try:
        gora_report = maybe_initialize_gora(
            trainer=trainer,
            config=config,
            prepared_data=prepared_data,
            compute_device=compute_device,
            compute_dtype=compute_dtype,
            curriculum=curriculum,
            rng=rng,
            run_state=calibration_run_state,
            grad_accum=max(1, int(config.training.gradient_accumulation)),
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))

    requires_selection = getattr(trainer.pipeline, "requires_pre_optimizer_expert_selection", None)
    compact_resume = bool(resume_path) and callable(requires_selection) and bool(requires_selection())
    esft_report = None
    if not compact_resume:
        try:
            esft_report = maybe_initialize_esft(
                trainer=trainer,
                config=config,
                prepared_data=prepared_data,
                compute_device=compute_device,
                compute_dtype=compute_dtype,
                curriculum=curriculum,
                rng=rng,
                run_state=calibration_run_state,
                grad_accum=max(1, int(config.training.gradient_accumulation)),
            )
        except (ValueError, RuntimeError, TypeError) as exc:
            raise SystemExit(str(exc))
    if esft_report is not None:
        selected_counts = [
            len(ids) for ids in esft_report.plan.selected_experts.values()
        ]
        print(
            "[esft] calibrated "
            f"{len(selected_counts)} layers from {esft_report.observed_samples} "
            f"samples; selected experts/layer "
            f"min={min(selected_counts)} max={max(selected_counts)}; "
            f"plan={esft_report.plan.fingerprint[:12]}",
            file=sys.stderr,
        )

    run_state = init_training_run_state(trainer=trainer, config=config)
    checkpoint_payload = None
    expert_selection_report = None
    if callable(requires_selection) and requires_selection():
        if resume_path:
            from mirai.core.persistence.checkpoints import load_checkpoint

            checkpoint_payload = load_checkpoint(resume_path)
            saved_trainer = checkpoint_payload.get("trainer_state")
            saved_pipeline = saved_trainer.get("pipeline") if isinstance(saved_trainer, dict) else None
            if not isinstance(saved_pipeline, dict):
                raise ValueError("Compact expert LoRA resume requires a saved pipeline state.")
            trainer.pipeline.prepare_compact_expert_lora(saved_pipeline)
        else:
            if esft_report is not None:
                trainer.pipeline.prepare_compact_expert_lora()
            else:
                from mirai.core.training.calibration.expert_selection import maybe_calibrate_expert_selection

                expert_selection_report = maybe_calibrate_expert_selection(SimpleNamespace(
                    config=config, trainer=trainer, curriculum=curriculum,
                    train_records=prepared_data.train_records,
                    temporal_base_ids=prepared_data.temporal_base_ids,
                    temporal_groups=prepared_data.temporal_groups,
                    compute_device=compute_device, compute_dtype=compute_dtype,
                    grad_accum=max(1, int(config.training.gradient_accumulation)),
                    rng=rng, run_state=run_state,
                ))
                if expert_selection_report is None:
                    raise ValueError("Pre-optimizer expert selection did not produce a routing plan.")
                trainer.pipeline.prepare_compact_expert_lora()
    try:
        components = build_training_runtime_components(
            trainer=trainer,
            config=config,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    if components.warmup_warning:
        print(f"[warning] {components.warmup_warning}", file=sys.stderr)

    runtime_overrides = build_training_runtime_overrides()

    resume_validation = ResumeValidationResult(
        checkpoint_path="",
        checkpoint_global_step=0,
        lineage_verified=False,
        warnings=[],
    )
    if resume_path:
        try:
            resume_result = apply_resume_checkpoint(
                resume_path=str(resume_path),
                config=config,
                trainer=trainer,
                optimizer=components.optimizer_result.optimizer,
                scheduler=components.scheduler,
                rng=rng,
                run_state=run_state,
                dataset_snapshot_id=str(context.manifest.dataset_snapshot_id),
                cache_snapshot_id=str(context.manifest.cache_snapshot_id),
                model_snapshot_id=str(context.manifest.model_snapshot_id),
                config_snapshot_id=str(context.manifest.config_snapshot_id),
                model_component_id=str(
                    context.manifest.model_snapshot_meta.get("model_component_id", "")
                ),
                runtime_overrides=runtime_overrides,
                optimizer_result=components.optimizer_result,
                checkpoint_payload=checkpoint_payload,
            )
        except ValueError as exc:
            raise SystemExit(str(exc))
        resume_validation = resume_result.validation
        run_state = resume_result.run_state

    def build_ckpt(step: int) -> dict[str, object]:
        return build_checkpoint_payload(
            step=step,
            trainer=trainer,
            optimizer=components.optimizer_result.optimizer,
            scheduler=components.scheduler,
            rng=rng,
            state=run_state,
            config=config,
            manifest_sha256=context.manifest.manifest_sha256,
            dataset_snapshot_id=context.manifest.dataset_snapshot_id,
            cache_snapshot_id=context.manifest.cache_snapshot_id,
            model_snapshot_id=context.manifest.model_snapshot_id,
            config_snapshot_id=context.manifest.config_snapshot_id,
            model_component_id=str(
                context.manifest.model_snapshot_meta.get("model_component_id", "")
            ),
            runtime_overrides=runtime_overrides,
            optimizer_result=components.optimizer_result,
        )

    callback_context = build_session_callback_context(
        config=config,
        output_dir=context.output_root,
        ckpt_dir=context.ckpt_dir,
        log_on_this_rank=True,
        run_id=context.run_id,
        build_ckpt_payload=build_ckpt,
    )
    if config.logging.async_checkpoint and config.training.layerwise_joint_host_budget_gib:
        from mirai.core.training.observability.callbacks import CheckpointSaver

        def reserve_snapshot(size):
            adapter = trainer.pipeline.build_layerwise_microbatch_adapter(trainer)
            return adapter.reserve_checkpoint_snapshot(size)

        for callback in callback_context.callbacks:
            if isinstance(callback, CheckpointSaver):
                callback.reserve_snapshot = reserve_snapshot

    return TrainingSession(
        config=config,
        config_path=str(config_path),
        runtime_policy_notes=list(runtime_policy_notes),
        trainer=trainer,
        compute_device=compute_device,
        compute_dtype=compute_dtype,
        run_id=context.run_id,
        manifest=context.manifest,
        manifest_path=context.manifest_path,
        output_dir=context.output_root,
        ckpt_dir=context.ckpt_dir,
        train_records=prepared_data.train_records,
        val_records=prepared_data.val_records,
        temporal_base_ids=prepared_data.temporal_base_ids,
        temporal_groups=prepared_data.temporal_groups,
        cache_data_access_mode=prepared_data.cache_data_access_mode,
        indexed_cache_enabled=bool(prepared_data.indexed_cache_enabled),
        indexed_cache_metadata_path=str(prepared_data.indexed_cache_metadata_path),
        indexed_cache_tensor_path=str(prepared_data.indexed_cache_tensor_path),
        curriculum=curriculum,
        params=components.params,
        named_params=components.named_params,
        optimizer=components.optimizer_result.optimizer,
        optimizer_result=components.optimizer_result,
        scheduler=components.scheduler,
        rng=rng,
        run_state=run_state,
        grad_accum=max(1, int(config.training.gradient_accumulation)),
        max_steps=int(config.training.max_steps),
        log_on_this_rank=True,
        callbacks=callback_context.callbacks,
        event_bus=callback_context.event_bus,
        live_control=LiveTrainingController.from_env(
            run_id=context.run_id,
            event_bus=callback_context.event_bus,
            callbacks=callback_context.callbacks,
            gradient_accumulation=max(1, int(config.training.gradient_accumulation)),
        ),
        runtime_overrides=runtime_overrides,
        resumed=bool(resume_path),
        build_ckpt_payload=build_ckpt,
        resume_checkpoint_path=str(resume_validation.checkpoint_path),
        resume_checkpoint_step=int(resume_validation.checkpoint_global_step),
        resume_lineage_verified=bool(resume_validation.lineage_verified),
        resume_validation_warnings=list(resume_validation.warnings),
        gora_initialization_report=(
            None if gora_report is None else gora_report.to_dict()
        ),
        esft_calibration_report=(
            None if esft_report is None else esft_report.to_dict()
        ),
        expert_selection_report=expert_selection_report,
    )
