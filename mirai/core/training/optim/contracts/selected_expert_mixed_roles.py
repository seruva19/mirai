"""Native mixed-role optimizer, checkpoint, and resource contracts."""

from __future__ import annotations

import copy

import pytest
import torch

from mirai.config.schema import (
    AdapterConfig, ConfigError, MemoryConfig, ModelConfig, ModelParams,
    StrategyConfig, TrainingConfig, TrainingSection,
)
from mirai.core.builtins import register_builtin_components
from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint
from mirai.core.training.lifecycle.artifacts import finalize_training_artifacts
from mirai.core.training.lifecycle.session_components import build_training_runtime_components
from mirai.core.training.optim.selected_expert_skew_mesh import (
    OptimizerParameterRole, optimizer_owned_tensor_bytes,
)
from mirai.core.training.residency.memory import current_resource_telemetry
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.trainer import Trainer


def _config(optimizer_type, *, mixed=True):
    config = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./nonexistent/lingbot-video",
                          params=ModelParams(variant="tiny-video", strict_native_assets=False,
                                             latent_channels=2, num_experts=4, experts_per_token=2,
                                             shared_experts=1, hidden_size=16, num_layers=1,
                                             attention_heads=2, patch_size=1, moe_expert_backend="loop")),
        strategy=StrategyConfig(type="text_to_video", params={}),
        adapter=AdapterConfig(type="selected_expert", selected_expert_mixed_roles=mixed),
        memory=MemoryConfig(frozen_weight_quantization="none", weight_residency_strategy="disabled"),
        training=TrainingSection(batch_size=1, max_steps=4, gradient_checkpointing="off"),
    )
    config.optimizer.type = optimizer_type
    config.optimizer.selected_expert_ids = [0, 1, 2]
    config.optimizer.weight_decay_filter = "none"
    return config


def _create(config):
    torch.manual_seed(537)
    trainer = Trainer(copy.deepcopy(config))
    trainer.pipeline.to(device="cpu", dtype=torch.float32)
    components = build_training_runtime_components(trainer=trainer, config=trainer.config)
    return trainer, components.optimizer_result.optimizer


@pytest.mark.parametrize("optimizer_type", ["selected_expert_skew_adam", "selected_expert_mesh_full"])
def test_native_mixed_update_checkpoint_and_resume(optimizer_type, tmp_path):
    register_builtin_components()
    config = _config(optimizer_type)
    validate_training_runtime_config(config)
    trainer, optimizer = _create(config)
    roles = trainer.pipeline.get_selected_expert_parameter_roles()
    named = dict(trainer.get_named_trainable_parameters())
    assert set(roles) == set(named)
    assert set(roles.values()) == set(OptimizerParameterRole)
    plan = trainer.pipeline.get_selected_expert_parameter_plan()
    before = {name: parameter.detach().clone() for name, parameter in named.items()}
    torch.manual_seed(23)
    loss, _ = trainer.compute_loss({"latents": torch.randn(1, 2, 1, 1, 1),
                                    "text_embeds": torch.randn(1, 16)})
    loss.backward()
    assert torch.isfinite(loss)
    for role in OptimizerParameterRole:
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   and torch.count_nonzero(parameter.grad).item() > 0
                   for name, parameter in named.items() if roles[name] == role)
    optimizer.step()
    for role in (OptimizerParameterRole.BACKBONE, OptimizerParameterRole.ROUTER):
        assert any(not torch.equal(before[name], parameter) for name, parameter in named.items()
                   if roles[name] == role)
    assert any(not torch.equal(before[name][list(ids)], named[name][list(ids)]) for name, ids in plan.items())
    for name in plan:
        assert torch.equal(before[name][3], named[name][3])
    counts = optimizer.owned_state_bytes_by_role()
    assert all(value > 0 for value in counts.values())
    assert sum(counts.values()) == optimizer_owned_tensor_bytes(optimizer)
    assert counts == {role.value: sum(
        value.numel() * value.element_size()
        for name, parameter in named.items() if roles[name] == role
        for value in _state_tensors(optimizer.state.get(parameter, {})))
        for role in OptimizerParameterRole}
    telemetry = current_resource_telemetry()
    assert {"process_peak_rss_mb", "cuda_peak_allocated_mb", "cuda_peak_reserved_mb"} <= set(telemetry)
    optimizer.zero_grad(set_to_none=True)
    path = tmp_path / "mixed.pt"
    save_checkpoint(path, {"trainer_state": trainer.state_dict(), "optimizer_state": optimizer.state_dict()})
    payload = load_checkpoint(path)
    restored, restored_optimizer = _create(config)
    restored.load_state_dict(payload["trainer_state"])
    restored_optimizer.load_state_dict(payload["optimizer_state"])
    restored_named = dict(restored.get_named_trainable_parameters())
    for name in named:
        assert torch.equal(named[name], restored_named[name])
    for index, name in enumerate(named):
        for candidate in (named[name], restored_named[name]):
            candidate.grad = torch.full_like(candidate, (index + 1) / 1000)
    optimizer.step()
    restored_optimizer.step()
    for name in named:
        assert torch.equal(named[name], restored_named[name])


def _state_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _state_tensors(child)


def test_mixed_checkpoint_rejects_bad_values_groups_and_legacy_cross_mode():
    register_builtin_components()
    config = _config("selected_expert_skew_adam")
    source, optimizer = _create(config)
    for parameter in source.get_trainable_parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    state = copy.deepcopy(source.pipeline.state_dict())
    restored, restored_optimizer = _create(config)
    before = {name: parameter.detach().clone() for name, parameter in restored.get_named_trainable_parameters()}
    bad = copy.deepcopy(state)
    mixed_key = next(key for key in bad if key.startswith("selected_expert_mixed."))
    bad[mixed_key] = torch.zeros(0)
    with pytest.raises(ValueError, match="incompatible dtype or shape"):
        restored.pipeline.load_state_dict(bad)
    assert all(torch.equal(before[name], parameter) for name, parameter in restored.get_named_trainable_parameters())
    bad = copy.deepcopy(optimizer.state_dict())
    bad["param_groups"].append(copy.deepcopy(bad["param_groups"][0]))
    with pytest.raises(ValueError, match="group count"):
        restored_optimizer.load_state_dict(bad)
    bad = copy.deepcopy(optimizer.state_dict())
    bad["param_groups"][0]["params"][1] = bad["param_groups"][0]["params"][0]
    with pytest.raises(ValueError, match="parameter count"):
        restored_optimizer.load_state_dict(bad)
    expert_only, _ = _create(_config("selected_expert_skew_adam", mixed=False))
    legacy = expert_only.pipeline.state_dict()
    assert "selected_expert_mixed_roles" not in legacy
    expert_only.pipeline.load_state_dict(legacy)
    with pytest.raises(ValueError, match="roles or topology"):
        restored.pipeline.load_state_dict(legacy)
    with pytest.raises(ValueError, match="requires mixed-role"):
        expert_only.pipeline.load_state_dict(state)


def test_mixed_final_artifact_keeps_native_state(tmp_path):
    register_builtin_components()
    config = _config("selected_expert_skew_adam")
    trainer, optimizer = _create(config)
    result = finalize_training_artifacts(
        config=config, run_id="mixed", output_dir=tmp_path, ckpt_dir=tmp_path / "checkpoints",
        trainer=trainer, manifest_path="manifest.json", manifest_sha256="",
        build_ckpt_payload=lambda step: {"global_step": step, "trainer_state": trainer.state_dict(),
                                         "optimizer_state": optimizer.state_dict()},
        global_step=0, stopped_early=False, skipped_steps=0, optimizer_type=config.optimizer.type,
        optimizer_fallback_used=False, lr=config.optimizer.lr, last_metrics={}, ema_state=None,
        gradient_offload_ops=0, optimizer_offload_ops=0, compile_enabled=False, compile_warning="",
        runtime_policy={}, runtime_policy_notes=[], log_on_this_rank=True, resource_telemetry={},
    )
    artifact = load_checkpoint(result.adapter_checkpoint_path)["adapter_state"]
    assert artifact["selected_expert_mixed_roles"] == trainer.pipeline.state_dict()["selected_expert_mixed_roles"]
    assert any(key.startswith("selected_expert_mixed.") for key in artifact)
    assert result.adapter_safetensors_path is None
    assert result.summary["adapter_safetensors_path"] == ""
    assert not (tmp_path / "adapter.safetensors").exists()


def test_mixed_configuration_fails_closed():
    register_builtin_components()
    with pytest.raises(ConfigError, match="must be a boolean"):
        TrainingConfig.from_dict({"adapter": {"selected_expert_mixed_roles": "false"}})
    for field, value in (("optimizer", "selected_expert_adamw"),
                         ("filter", "lora_b_bias"), ("offload", True),
                         ("router_master", True), ("ema", True)):
        config = _config("selected_expert_skew_adam")
        if field == "optimizer":
            config.optimizer.type = value
        elif field == "filter":
            config.optimizer.weight_decay_filter = value
        elif field == "offload":
            config.memory.trainable_parameter_offload = value
        elif field == "router_master":
            config.model.params.router_fp32_master = value
        else:
            config.training.ema_enabled = value
        with pytest.raises(ValueError, match="[Mm]ixed selected-expert"):
            validate_training_runtime_config(config)
