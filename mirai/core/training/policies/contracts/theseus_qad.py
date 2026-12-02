"""CPU contracts for resident native Theseus QAD and plain INT4."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import AdapterConfig, MemoryConfig, ModelConfig, ModelParams, TrainingConfig, TrainingSection
from mirai.core.training.objectives.theseus_qad_int4 import plain_int4_linear
from mirai.core.training.policies.contracts.alto_deoscillation import _same, _update
from mirai.core.training.runtime.execution import accumulate_training_gradients
from mirai.core.training.training_policy import TrainingPolicySet


def _reference_quantize(rows):
    width = rows.shape[-1]
    padded = F.pad(rows, (0, (-width) % 32)).reshape(-1, 32)
    scale = (padded.abs().amax(dim=-1, keepdim=True) / 7).clamp_min(torch.finfo(torch.float32).tiny)
    return ((padded / scale).round().clamp(-7, 7) * scale).reshape(*rows.shape[:-1], -1)[..., :width]


def exercise_plain_int4(device):
    x = torch.linspace(-1, 1, 66, device=device).reshape(2, 33).requires_grad_()
    x.data[1] *= 100
    w = torch.linspace(-0.9, 0.8, 99, device=device).reshape(3, 33).requires_grad_()
    actual = plain_int4_linear(x, w)
    loss = actual.square().mean()
    actual_grad = torch.autograd.grad(loss, (x, w))
    qx, qw = _reference_quantize(x.detach()), _reference_quantize(w.detach())
    xr = (x.detach() + (qx - x.detach())).requires_grad_()
    wr = (w.detach() + (qw - w.detach())).requires_grad_()
    expected = F.linear(xr, wr)
    expected_loss = expected.square().mean()
    expected_grad = torch.autograd.grad(expected_loss, (xr, wr))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(loss, expected_loss)
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right)
    first_only = plain_int4_linear(x[:1], w)
    torch.testing.assert_close(first_only, actual[:1])

    frozen = w.detach().to(torch.bfloat16)
    input_bf16 = x.detach().to(torch.bfloat16).requires_grad_()
    storage = frozen.untyped_storage().data_ptr()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append(value.untyped_storage().data_ptr()) or value,
        lambda value: value,
    ):
        plain_int4_linear(input_bf16, frozen).float().sum().backward()
    assert storage not in saved
    assert torch.isfinite(input_bf16.grad).all()


def _config():
    config = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./nonexistent/lingbot-video",
                          params=ModelParams(variant="tiny-video", strict_native_assets=False,
                                             latent_channels=2, num_experts=4, experts_per_token=2,
                                             shared_experts=1, hidden_size=16, num_layers=2,
                                             attention_heads=2, patch_size=1, moe_expert_backend="loop",
                                             moe_balance_mode="off")),
        adapter=AdapterConfig(type="selected_expert"),
        memory=MemoryConfig(frozen_weight_quantization="none", weight_residency_strategy="disabled"),
        training=TrainingSection(batch_size=1, gradient_accumulation=2, max_steps=4,
                                 gradient_checkpointing="off",
                                 policy_options={"theseus_qad": {"enabled": True, "teacher": "base",
                                                                 "warmup_steps": 2, "gamma": 1,
                                                                 "max_teacher_mib": 256}}),
    )
    config.optimizer.type = "selected_expert_adamw"
    config.optimizer.selected_expert_ids = [1]
    return config


def _make_trainer(device, config):
    from mirai.core.builtins import register_builtin_components
    from mirai.core.training.lifecycle.session_components import build_training_runtime_components
    from mirai.core.training.trainer import Trainer

    register_builtin_components()
    trainer = Trainer(copy.deepcopy(config))
    trainer.pipeline.to(device=device, dtype=torch.float32)
    components = build_training_runtime_components(trainer=trainer, config=trainer.config)
    return trainer, components.optimizer_result.optimizer


def _batch(device):
    return {"latents": torch.linspace(-1, 1, 8, device=device).reshape(1, 2, 1, 2, 2),
            "text_embeds": torch.linspace(-1, 1, 48, device=device).reshape(1, 3, 16)}


def _microbatches(trainer, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    result = accumulate_training_gradients(
        trainer=trainer, grad_accum=2, build_batch=lambda _: _batch(device),
        params=list(trainer.get_trainable_parameters()), gradient_cpu_offload=False,
    )
    assert not result.non_finite_loss and not result.non_finite_gradient
    return result


def exercise_native_theseus(device):
    config = _config()
    trainer, optimizer = _make_trainer(device, config)
    policy = trainer.training_policies._policies[0]
    assert policy.qad.width == 1
    from mirai.core.models.lingbot_video.theseus_qad import LingBotTheseusTeacher
    with pytest.raises(ValueError, match="budget"):
        LingBotTheseusTeacher(SimpleNamespace(transformer=policy.teacher.teacher), max_bytes=1)
    teacher_before = [p.detach().clone() for p in policy.teacher.teacher.parameters()]
    assert all(not p.requires_grad for p in policy.teacher.teacher.parameters())
    frozen_rows = [p.detach().clone()[[0, 2, 3]] for p in trainer.get_trainable_parameters()]

    teacher_outputs, student_inputs = [], []
    hooks = []
    for block in policy.teacher.teacher.blocks:
        hooks.append(block.register_forward_hook(lambda _m, _a, output: teacher_outputs.append(output.detach().clone())))
    for block in trainer.pipeline.transformer.blocks:
        hooks.append(block.register_forward_pre_hook(lambda _m, args: student_inputs.append(args[0].detach().clone())))
    try:
        result = trainer.compute_loss_result(_batch(device))
        assert result.diagnostics["theseus_width"] == 1
        assert len(teacher_outputs) == len(student_inputs) == 2
        torch.testing.assert_close(student_inputs[1], teacher_outputs[0], rtol=0, atol=0)
        result.loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert all(p.grad is None for p in policy.teacher.teacher.parameters())
    assert all(torch.isfinite(p.grad).all() for p in trainer.get_trainable_parameters())
    snapshot = copy.deepcopy(trainer.training_policies.state_dict())
    skipped = _update(list(trainer.get_trainable_parameters()), optimizer,
                      trainer.training_policies, non_finite=True, pipeline=trainer.pipeline)
    assert not skipped.advanced
    _same(snapshot, trainer.training_policies.state_dict())
    _microbatches(trainer, optimizer, device)
    assert _update(list(trainer.get_trainable_parameters()), optimizer,
                   trainer.training_policies, pipeline=trainer.pipeline).advanced
    assert policy.qad.width == 2 and policy.qad.step == 1
    trainer_state = copy.deepcopy(trainer.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())

    restored, restored_optimizer = _make_trainer(device, config)
    restored.load_state_dict(trainer_state)
    restored_optimizer.load_state_dict(optimizer_state)
    restored.training_policies.validate_completed_steps(1)
    with pytest.raises(ValueError, match="completed optimizer"):
        restored.training_policies.validate_completed_steps(0)
    bad = copy.deepcopy(trainer_state["training_policies"])
    bad["state"]["theseus_qad"]["teacher_sha256"] = "bad"
    with pytest.raises(ValueError, match="lineage"):
        restored.training_policies.load_state_dict(bad)
    different_config = copy.deepcopy(config)
    different_config.training.seed += 1
    different, _ = _make_trainer(device, different_config)
    with pytest.raises(ValueError, match="lineage"):
        different.load_state_dict(trainer_state)
    for current, opt in ((trainer, optimizer), (restored, restored_optimizer)):
        outcome = _microbatches(current, opt, device)
        assert outcome.last_metrics["diagnostics"]["theseus_width"] == 2
        assert _update(list(current.get_trainable_parameters()), opt,
                       current.training_policies, pipeline=current.pipeline).advanced
    for left, right, frozen in zip(trainer.get_trainable_parameters(),
                                   restored.get_trainable_parameters(), frozen_rows):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        assert torch.equal(left[[0, 2, 3]], frozen)
    assert policy.qad.width is None and not policy.teacher._placed
    assert policy.teacher.teacher.rope.freqs_cis is None
    assert not policy.teacher.teacher._text_lens_cache
    assert all(torch.equal(old, new.cpu()) for old, new in zip(teacher_before, policy.teacher.teacher.parameters()))
    task_result = trainer.compute_loss_result(_batch(device))
    assert "theseus_width" not in task_result.diagnostics
    assert torch.isfinite(task_result.loss)


def test_plain_int4_forward_loss_gradients_and_token_groups():
    exercise_plain_int4(torch.device("cpu"))


def test_native_theseus_segments_skip_resume_and_task_stage():
    exercise_native_theseus(torch.device("cpu"))


def test_disabled_and_unsupported_configurations_fail_closed():
    assert "theseus_qad" not in TrainingPolicySet.from_config(TrainingConfig()).active_names
    from mirai.core.training.policies.theseus_qad import _validate_config
    from mirai.core.models.providers import load_configured_model_provider_module

    config = _config()
    load_configured_model_provider_module(config)
    assert not _validate_config(config)
    for change in (lambda c: setattr(c.training, "gradient_checkpointing", "standard"),
                   lambda c: setattr(c.memory, "weight_residency_strategy", "block_swap"),
                   lambda c: setattr(c.memory, "hardware_policy", "tiered"),
                   lambda c: setattr(c.training, "fp4_training_recipe", "mxfp4_hybrid"),
                   lambda c: setattr(c.model.params, "moe_routing_mode", "expert_choice"),
                   lambda c: c.training.policy_options["theseus_qad"].pop("teacher")):
        invalid = copy.deepcopy(config)
        change(invalid)
        assert _validate_config(invalid)
