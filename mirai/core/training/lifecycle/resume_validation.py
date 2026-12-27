"""Resume checkpoint compatibility validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from mirai.config.schema import (
    canonical_muon_quantization,
    AdapterConfig,
    DatasetConfig,
    MemoryConfig,
    ModelParams,
    OptimizerConfig,
    TrainingSection,
)


@dataclass(frozen=True)
class ResumeValidationResult:
    checkpoint_path: str
    checkpoint_global_step: int
    lineage_verified: bool
    warnings: list[str]


def _config_dict(config: Any) -> dict[str, Any]:
    if isinstance(config, dict):
        return dict(config)
    try:
        return asdict(config)
    except Exception:
        return {}


def _with_defaults(payload: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    result = dict(defaults)
    if isinstance(payload, dict):
        result.update(payload)
    return result


_RESIDENCY_TRANSPORT_MEMORY_FIELDS: frozenset[str] = frozenset(
    {
        "tape_sac_reload_cost_ms_per_gb",
        "tape_sac_layer_profile_path",
        "expert_prefetch_predictor_mode",
        "dual_orientation_packed_backward",
        "dual_orientation_host_budget_gib",
        "moe_permutation_elision",
        "moe_tile_skip_null_experts",
        "hardware_policy",
        "weight_residency_strategy",
        "stream_disk_keep_blocks_resident",
        "packed_pinned_host_layers",
        "packed_host_ring_slots",
        "packed_vram_resident_layers",
        "packed_vram_budget_gib",
        "stream_disk_direct_shards",
        "frozen_weight_packed_state_path",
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
        "cuda_memory_fraction",
        "minimum_system_memory_gib",
        "block_swap_memory_check_interval_seconds",
        "max_pinned_host_gib",
        "trainable_parameter_offload",
        "packed_state_preload",
        "packed_shard_size_mb",
        "int8_workspace_mb",
        "require_disk_streaming_budget",
        "block_residency_planner",
        "block_swap_prefetch_depth",
        "block_residency_priority",
        "block_swap_transfer_strategy",
        "block_swap_adaptive_budget",
        "block_swap_adaptive_target_free_gib",
        "residency_exclusive_vram_ram",
        "residency_unified_boundary_budget",
    }
)

_RESIDENCY_TRANSPORT_TRAINING_FIELDS: frozenset[str] = frozenset(
    {
        "expert_major_grad_accum",
        "training_stack_profile",
        "training_stack_profile_cache",
        "fused_dit_block",
        "blocks_to_swap",
        "block_swap_mode",
        "block_swap_backward",
        "pinned_memory_budget_fraction",
        "optimizer_cpu_offload",
        "gradient_cpu_offload",
        "activation_cpu_offload",
        "activation_cpu_offload_min_mib",
        "activation_cpu_offload_max_gib",
        "activation_cpu_offload_pin_memory",
        "activation_cpu_offload_defer_layers",
        "activation_cpu_offload_prefetch_layers",
        "activation_cpu_offload_view_replay",
        "moe_token_chunk_size",
        "compile",
        "compile_scope",
        "compile_mode",
        "compile_dynamic",
        "compile_token_buckets",
    }
)

_RESIDENCY_TRANSPORT_DATASET_FIELDS: frozenset[str] = frozenset(
    {
        "path",
        "cache_path",
        "auto_preprocess_cache",
        "preprocess_raw_media_to_pt",
        "num_workers",
        "prefetch_factor",
        "persistent_workers",
    }
)


def _is_residency_transport_memory_field(key: str) -> bool:
    return key in _RESIDENCY_TRANSPORT_MEMORY_FIELDS or key.startswith("packed_stream_")


def _extract_residency_transport_knobs(config: Any) -> dict[str, dict[str, Any]]:
    payload = _config_dict(config)
    training_payload = _with_defaults(
        payload.get("training", {}), asdict(TrainingSection())
    )
    memory_payload = _with_defaults(payload.get("memory", {}), asdict(MemoryConfig()))
    dataset_payload = _with_defaults(payload.get("dataset", {}), asdict(DatasetConfig()))
    return {
        "training": {
            key: value
            for key, value in training_payload.items()
            if key in _RESIDENCY_TRANSPORT_TRAINING_FIELDS
        },
        "memory": {
            key: value
            for key, value in memory_payload.items()
            if _is_residency_transport_memory_field(key)
        },
        "dataset": {
            key: value
            for key, value in dataset_payload.items()
            if key in _RESIDENCY_TRANSPORT_DATASET_FIELDS
        },
    }


def _resume_contract_from_config(config: Any) -> dict[str, Any]:
    payload = _config_dict(config)
    model_payload = payload.get("model", {})
    model_params = _with_defaults(model_payload.get("params", {}), asdict(ModelParams()))
    training_payload = _with_defaults(
        payload.get("training", {}), asdict(TrainingSection())
    )
    memory_payload = _with_defaults(payload.get("memory", {}), asdict(MemoryConfig()))
    dataset_payload = _with_defaults(payload.get("dataset", {}), asdict(DatasetConfig()))
    optimizer_payload = _with_defaults(
        payload.get("optimizer", {}), asdict(OptimizerConfig())
    )
    # Normalize the adapter snapshot against the current AdapterConfig defaults so
    # that a checkpoint written before a new adapter field existed still compares
    # equal when the current config leaves that field at its default. Without this,
    # every added adapter field silently breaks resume for pre-existing checkpoints.
    adapter_payload = _with_defaults(payload.get("adapter", {}), asdict(AdapterConfig()))
    optimizer_payload["muon_state_quantization"] = canonical_muon_quantization(
        optimizer_payload["type"], optimizer_payload["muon_state_quantization"]
    )
    scheduler = str(optimizer_payload.get("scheduler", "constant")).strip().lower()
    # Extending a constant-scheduler run does not alter any already-applied
    # update. Other schedulers derive their trajectory from max_steps, so their
    # horizon is checkpoint-bound.
    training_contract = {
        key: value
        for key, value in training_payload.items()
        if key not in _RESIDENCY_TRANSPORT_TRAINING_FIELDS
    }
    if scheduler == "constant":
        training_contract.pop("max_steps", None)
    memory_contract = {
        key: value
        for key, value in memory_payload.items()
        if not _is_residency_transport_memory_field(key)
    }
    dataset_contract = {
        key: value
        for key, value in dataset_payload.items()
        if key not in _RESIDENCY_TRANSPORT_DATASET_FIELDS
    }
    return {
        "model": {
            "type": model_payload.get("type"),
            "provider_module": model_payload.get("provider_module", ""),
            "dtype": model_payload.get("dtype"),
            "attention_backend": model_payload.get("attention_backend"),
            "params": model_params,
        },
        "strategy": payload.get("strategy", {}),
        "optimizer": optimizer_payload,
        "adapter": {
            key: value
            for key, value in adapter_payload.items()
            if key not in {"init_from"}
        },
        "training": training_contract,
        "dataset": dataset_contract,
        "memory": memory_contract,
    }


def optimizer_implementation_identity(optimizer_result: Any) -> dict[str, Any]:
    optimizer = optimizer_result.optimizer
    optimizer_type = type(optimizer)
    return {
        "resolved_type": str(optimizer_result.resolved_type),
        "used_fallback": bool(optimizer_result.used_fallback),
        "implementation": f"{optimizer_type.__module__}.{optimizer_type.__qualname__}",
    }


def _payload_or_metadata(payload: dict[str, Any], key: str) -> str:
    metadata = payload.get("metadata")
    metadata_dict = metadata if isinstance(metadata, dict) else {}
    return str(payload.get(key) or metadata_dict.get(key) or "").strip()


def validate_resume_checkpoint_compatibility(
    *,
    payload: dict[str, Any],
    config: Any,
    resume_path: str,
    dataset_snapshot_id: str,
    cache_snapshot_id: str,
    model_snapshot_id: str,
    config_snapshot_id: str = "",
    model_component_id: str = "",
    optimizer_result: Any | None = None,
) -> ResumeValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    metadata = payload.get("metadata")
    metadata_dict = metadata if isinstance(metadata, dict) else {}
    if _config_dict(config).get("training", {}).get("fp4_training_recipe", "off") != "off":
        from mirai.core.training.objectives.fp4_training_recipe import RNG_VERSION

        if type(payload.get("rng_version")) is not int or payload["rng_version"] != RNG_VERSION:
            errors.append("FP4 requires Philox rng_version=2. Start a new run for legacy checkpoints.")
    lineage_verified = True
    schema_version = int(metadata_dict.get("schema_version", 1) or 1)
    if schema_version >= 2:
        required_state = (
            "trainer_state",
            "strategy_metadata",
            "optimizer_state",
            "scheduler_state",
            "rng_state",
            "torch_rng_state",
            "skipped_steps",
            "consecutive_skipped_steps",
            "early_stop_state",
            "optimizer_identity",
            "runtime_overrides",
        )
        for key in required_state:
            if key not in payload or payload.get(key) is None:
                errors.append(
                    f"checkpoint schema v{schema_version} is missing required '{key}'."
                )
        checkpoint_config_payload = payload.get("config")
        checkpoint_training = (
            checkpoint_config_payload.get("training", {})
            if isinstance(checkpoint_config_payload, dict)
            else {}
        )
        if bool(checkpoint_training.get("ema_enabled", False)) and not isinstance(
            payload.get("ema_state"), dict
        ):
            errors.append("EMA-enabled checkpoint is missing required 'ema_state'.")
        if bool(checkpoint_training.get("posthoc_ema_enabled", False)) and not isinstance(
            payload.get("posthoc_ema_state"), dict
        ):
            errors.append(
                "Post-hoc-EMA-enabled checkpoint is missing required 'posthoc_ema_state'."
            )

    for key in (
        "manifest_sha256",
        "dataset_snapshot_id",
        "cache_snapshot_id",
        "model_snapshot_id",
        "config_snapshot_id",
        "model_component_id",
    ):
        top_level = str(payload.get(key) or "").strip()
        nested = str(metadata_dict.get(key) or "").strip()
        if top_level and nested and top_level != nested:
            errors.append(
                f"checkpoint metadata is internally inconsistent for '{key}': "
                f"top-level has '{top_level}' but metadata has '{nested}'."
            )

    lineage_expectations = {
        "dataset_snapshot_id": str(dataset_snapshot_id),
        "cache_snapshot_id": str(cache_snapshot_id),
        "model_snapshot_id": str(model_snapshot_id),
    }
    for key, expected in lineage_expectations.items():
        observed = _payload_or_metadata(payload, key)
        if not observed:
            warnings.append(
                f"Resume checkpoint is missing {key}; lineage verification for this field was skipped."
            )
            lineage_verified = False
            continue
        if observed != expected:
            errors.append(
                f"{key} mismatch: checkpoint has '{observed}' but current run expects '{expected}'."
            )
    expected_config_snapshot_id = str(config_snapshot_id).strip()
    if expected_config_snapshot_id:
        observed_config_snapshot_id = _payload_or_metadata(payload, "config_snapshot_id")
        if not observed_config_snapshot_id:
            warnings.append(
                "Resume checkpoint is missing config_snapshot_id; config-file lineage verification was skipped."
            )
            lineage_verified = False
        elif observed_config_snapshot_id != expected_config_snapshot_id:
            warnings.append(
                "Resume checkpoint was created from a different config snapshot id "
                f"('{observed_config_snapshot_id}' != '{expected_config_snapshot_id}'). "
                "The resolved training contract still matched, so resume remains allowed."
            )
            lineage_verified = False

    expected_model_component_id = str(model_component_id).strip()
    if expected_model_component_id:
        observed_model_component_id = _payload_or_metadata(payload, "model_component_id")
        if observed_model_component_id and observed_model_component_id != expected_model_component_id:
            errors.append(
                "model_component_id mismatch: checkpoint has "
                f"'{observed_model_component_id}' but current run expects "
                f"'{expected_model_component_id}'."
            )

    checkpoint_config = payload.get("config")
    if not isinstance(checkpoint_config, dict):
        warnings.append(
            "Resume checkpoint is missing embedded config; training contract compatibility checks were skipped."
        )
    else:
        current_contract = _resume_contract_from_config(config)
        checkpoint_contract = _resume_contract_from_config(checkpoint_config)
        for section, expected in current_contract.items():
            observed = checkpoint_contract.get(section)
            if observed != expected:
                errors.append(
                    f"resume contract mismatch in section '{section}'."
                )
        current_transport = _extract_residency_transport_knobs(config)
        checkpoint_transport = _extract_residency_transport_knobs(checkpoint_config)
        changed_transport: list[str] = []
        for section, fields in current_transport.items():
            prev_fields = checkpoint_transport.get(section, {})
            for key in sorted(fields):
                if prev_fields.get(key) != fields[key]:
                    changed_transport.append(f"{section}.{key}")
        if changed_transport:
            warnings.append(
                "Resume checkpoint residency/transport settings changed ("
                + ", ".join(changed_transport)
                + "); math-affecting training contract matched, so cross-hardware resume remains allowed."
            )

    if optimizer_result is not None:
        observed_identity = payload.get("optimizer_identity")
        expected_identity = optimizer_implementation_identity(optimizer_result)
        if isinstance(observed_identity, dict):
            if observed_identity != expected_identity:
                errors.append(
                    "optimizer implementation mismatch: checkpoint has "
                    f"{observed_identity!r}, current run resolved {expected_identity!r}."
                )
        elif schema_version >= 2:
            errors.append("checkpoint is missing optimizer implementation identity.")
        else:
            warnings.append(
                "Legacy checkpoint has no optimizer implementation identity; "
                "backend equivalence could not be verified."
            )

    if errors:
        raise ValueError(
            "Resume checkpoint is incompatible with the current run:\n- "
            + "\n- ".join(errors)
        )

    return ResumeValidationResult(
        checkpoint_path=str(resume_path),
        checkpoint_global_step=int(payload.get("global_step", 0)),
        lineage_verified=bool(lineage_verified),
        warnings=list(warnings),
    )
