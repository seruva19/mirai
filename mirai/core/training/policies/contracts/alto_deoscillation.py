"""CPU contracts for selected-expert ALTO and the optimizer boundary."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from mirai.config.schema import TrainingConfig
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.core.training.optim.selected_expert_skew_mesh import SelectedExpertSkewAdam
from mirai.core.training.policies.alto_deoscillation import (
    AltoDeoscillationTrainingPolicy,
    AltoPolicySpec,
)
from mirai.core.training.runtime.execution import apply_optimizer_update
from mirai.core.training.training_policy import TrainingPolicySet, validate_training_policy_configs


class _Pipeline:
    def prepare_optimizer_step(self):
        pass

    def finish_optimizer_step(self):
        pass

    def discard_optimizer_step(self):
        pass

    def supports_runtime_offload_flush(self):
        return False


class _Scheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


def _update(parameters, optimizer, policies, *, non_finite=False, pipeline=None):
    return apply_optimizer_update(
        params=parameters, optimizer=optimizer, scheduler=_Scheduler(), pipeline=pipeline or _Pipeline(),
        max_grad_norm=1000.0, optimizer_cpu_offload=False,
        non_finite_gradients=non_finite, non_finite_grad_policy="skip_step",
        consecutive_skipped_steps=0, max_consecutive_skipped_steps=5,
        skipped_steps=0, global_step=0, training_policies=policies,
    )


def _same(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _same(first, second)
    else:
        assert left == right


def _policy(format="mxfp4", *, period=4, warmup_steps=0, max_state_mib=256):
    return AltoDeoscillationTrainingPolicy(AltoPolicySpec(
        format=format, optimizer_type="selected_expert_adamw", warmup_steps=warmup_steps,
        period=period, threshold=4.0, max_state_mib=max_state_mib,
    ))


def _optimizer(parameter, ids=(1,), name="expert.weight"):
    return SelectedExpertAdamW(
        [parameter], named_params=[(name, parameter)], expert_ids_by_name={name: ids},
        lr=0.02, betas=(0.0, 0.0),
    )


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_optimizer_boundary_snaps_only_selected_rows_and_skips_nonfinite(format):
    original = torch.tensor([[[6.0, 0.24], [1.0, -2.0]]] * 3)
    parameter = nn.Parameter(original.clone())
    optimizer = _optimizer(parameter)
    policy = _policy(format)
    policies = TrainingPolicySet([policy])
    policies.bind_optimizer(optimizer)
    parameter_identity = id(parameter)
    assert policy._controller.state_bytes == 4 * 4 * 4
    assert policy._controller._states == [None]

    for step, gradient in enumerate((-1.0, 1.0, -1.0, 1.0)):
        parameter.grad = torch.zeros_like(parameter)
        parameter.grad[1, 0, 1] = gradient
        if step == 2:
            before_weight = parameter.detach().clone()
            before_policy = copy.deepcopy(policies.state_dict())
            before_optimizer = copy.deepcopy(optimizer.state_dict())
            result = _update([parameter], optimizer, policies, non_finite=True)
            assert not result.advanced
            assert torch.equal(parameter, before_weight)
            _same(before_policy, policies.state_dict())
            _same(before_optimizer, optimizer.state_dict())
            parameter.grad = torch.zeros_like(parameter)
            parameter.grad[1, 0, 1] = gradient
        assert _update([parameter], optimizer, policies).advanced
    assert id(optimizer.param_groups[0]["params"][0]) == parameter_identity
    assert torch.equal(parameter[[0, 2]], original[[0, 2]])
    torch.testing.assert_close(parameter[1, 0, 1], torch.tensor(0.0), rtol=0, atol=0)
    state = policies.state_dict()["state"][policy.name]["controller"]
    assert state["step"] == 4 and state["within_window"] == 0
    assert all(value.shape == (1, 2, 2) for value in state["states"][0].values())
    assert optimizer.state[parameter]["exp_avg"].shape == (1, 2, 2)


def test_failed_optimizer_step_discards_first_snapshot():
    parameter = nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(parameter)
    policy = _policy()
    policies = TrainingPolicySet([policy])
    policies.bind_optimizer(optimizer)
    before = copy.deepcopy(policies.state_dict())
    parameter.grad = torch.ones_like(parameter)

    def fail():
        raise RuntimeError("optimizer failed")

    optimizer.step = fail
    with pytest.raises(RuntimeError, match="optimizer failed"):
        _update([parameter], optimizer, policies)
    _same(before, policies.state_dict())
    assert policy._controller._states == [None]


def test_failed_post_update_forbids_continuation_and_checkpoint():
    parameter = nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(parameter)
    policy = _policy()
    policies = TrainingPolicySet([policy])
    policies.bind_optimizer(optimizer)
    calls = []

    def failing_quantize(value):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("quantization failed")
        return value.clone()

    policy._controller.quantize = failing_quantize
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(RuntimeError, match="quantization failed"):
        _update([parameter], optimizer, policies)
    with pytest.raises(RuntimeError, match="cannot checkpoint"):
        policies.state_dict()
    with pytest.raises(RuntimeError, match="cannot continue"):
        policies.before_optimizer_step(optimizer)


def test_selection_names_optimizer_roles_budget_and_schedule_are_bound():
    parameter = nn.Parameter(torch.zeros(5, 128, 128))
    optimizer = _optimizer(parameter, ids=(1,))
    policy = _policy(max_state_mib=1)
    policy.bind_optimizer(optimizer)
    state = copy.deepcopy(policy.state_dict())
    assert policy._controller.state_bytes == 16 * 128 * 128
    assert policy._controller._states == [None]
    assert not optimizer.state

    for changed_ids, changed_name in (((2,), "expert.weight"), ((1,), "other.weight")):
        changed = nn.Parameter(parameter.detach().clone())
        other = _policy(max_state_mib=1)
        other.bind_optimizer(_optimizer(changed, ids=changed_ids, name=changed_name))
        with pytest.raises(ValueError, match="topology mismatch"):
            other.load_state_dict(state)
    changed_schedule = _policy(period=3, max_state_mib=1)
    changed_schedule.bind_optimizer(optimizer)
    with pytest.raises(ValueError, match="policy mismatch"):
        changed_schedule.load_state_dict(state)
    too_large = _policy(max_state_mib=1)
    with pytest.raises(ValueError, match="state requires"):
        too_large.bind_optimizer(_optimizer(parameter, ids=(0, 1, 2, 3, 4)))
    assert too_large._controller is None
    with pytest.raises(ValueError, match="selected expert regions"):
        _policy().bind_optimizer(torch.optim.AdamW([parameter]))
    backbone = nn.Parameter(torch.zeros(2, 2))
    mixed = SelectedExpertSkewAdam(
        [parameter, backbone], named_params=[("expert", parameter), ("backbone", backbone)],
        expert_ids_by_name={"expert": (1,)},
        parameter_roles={"expert": "expert", "backbone": "backbone"},
    )
    with pytest.raises(ValueError, match="only selected expert parameters"):
        _policy().bind_optimizer(mixed)


def test_warmup_and_checkpoint_corruption_fail_closed():
    parameter = nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(parameter)
    policy = _policy(period=3, warmup_steps=2)
    policies = TrainingPolicySet([policy])
    policies.bind_optimizer(optimizer)
    for _ in range(2):
        parameter.grad = torch.ones_like(parameter)
        _update([parameter], optimizer, policies)
        assert policy._controller._states == [None]
    checkpoint = copy.deepcopy(policies.state_dict())
    _update([parameter], optimizer, policies, non_finite=True)
    _same(checkpoint, policies.state_dict())
    parameter.grad = torch.ones_like(parameter)
    _update([parameter], optimizer, policies)
    assert policy._controller._states[0]["w"].shape == (1, 2, 2)
    checkpoint = copy.deepcopy(policies.state_dict())
    corrupt = copy.deepcopy(checkpoint)
    corrupt["state"][policy.name]["controller"]["within_window"] = 0
    with pytest.raises(ValueError, match="window state"):
        policies.load_state_dict(corrupt)
    corrupt = copy.deepcopy(checkpoint)
    corrupt["state"][policy.name]["controller"]["states"][0]["w"] = torch.zeros(3, 2, 2)
    with pytest.raises(ValueError, match="parameter state"):
        policies.load_state_dict(corrupt)
    _same(checkpoint, policies.state_dict())


def test_config_defaults_and_hybrid_gate():
    assert "alto_deoscillation" not in TrainingPolicySet.from_config(TrainingConfig()).active_names
    config = {"model": {"params": {"moe_expert_backend": "loop"}},
              "adapter": {"type": "selected_expert"},
              "optimizer": {"type": "selected_expert_adamw", "selected_expert_ids": [1]},
              "training": {"fp4_training_recipe": "mxfp4_hybrid",
                           "policy_options": {"alto_deoscillation": {"enabled": True}}}}
    assert "alto_deoscillation" in TrainingPolicySet.from_config(
        TrainingConfig.from_dict(config)).active_names
    config["training"]["fp4_training_recipe"] = "mxfp4_grad"
    assert any("hybrid" in error for error in validate_training_policy_configs(
        TrainingConfig.from_dict(config)))


def exercise_hybrid_resume(device, format):
    from mirai.core.training.objectives.contracts.fp4_training_recipe import _hybrid_block

    def create():
        block, extension = _hybrid_block(format)
        block = block.to(device)
        named = [(f"experts.{key}", getattr(block.experts, key)) for key in ("w1", "w2", "w3")]
        optimizer = SelectedExpertAdamW(
            [parameter for _, parameter in named], named_params=named,
            expert_ids_by_name={name: (1,) for name, _ in named}, lr=0.01,
        )
        policy = _policy(format)
        policies = TrainingPolicySet([policy])
        policies.bind_optimizer(optimizer)
        return block, extension, optimizer, policies, policy

    def step(items, seed):
        block, extension, optimizer, policies, _ = items
        optimizer.zero_grad(set_to_none=True)
        extension.set_microbatch(seed, 0)
        tokens = torch.tensor([[0.2, -0.5, 0.7, 0.1], [1.0, 0.2, -0.4, 0.6]], device=device)
        scores = torch.tensor([[0.7, 0.3], [0.4, 0.6]], device=device)
        indices = torch.tensor([[0, 1], [1, 2]], device=device)
        output = block._run_selected_experts(tokens, scores, indices, drop_slots=False)
        output.square().sum().backward()
        assert all(torch.isfinite(parameter.grad).all() for parameter in optimizer.param_groups[0]["params"])
        assert _update(optimizer.param_groups[0]["params"], optimizer, policies).advanced

    original = create()
    block, _, optimizer, policies, policy = original
    frozen = [parameter.detach().clone()[[0, 2]] for parameter in optimizer.param_groups[0]["params"]]
    step(original, 10)
    step(original, 11)
    checkpoint = (copy.deepcopy(block.state_dict()), copy.deepcopy(optimizer.state_dict()),
                  copy.deepcopy(policies.state_dict()))
    assert all(state["w"].shape[0] == 1 for state in policy._controller._states)
    restored = create()
    restored[0].load_state_dict(checkpoint[0])
    restored[2].load_state_dict(checkpoint[1])
    restored[3].load_state_dict(checkpoint[2])
    for seed in (12, 13):
        step(original, seed)
        step(restored, seed)
    for first, second, untouched in zip(optimizer.param_groups[0]["params"],
                                        restored[2].param_groups[0]["params"], frozen):
        assert torch.equal(first, second)
        assert torch.equal(first[[0, 2]], untouched)
    _same(policies.state_dict(), restored[3].state_dict())
    _same(optimizer.state_dict(), restored[2].state_dict())


def exercise_native_trainer_resume(device):
    from mirai.config.schema import AdapterConfig, MemoryConfig, ModelConfig, ModelParams, TrainingSection
    from mirai.core.builtins import register_builtin_components
    from mirai.core.training.lifecycle.session_components import build_training_runtime_components
    from mirai.core.training.trainer import Trainer

    config = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./nonexistent/lingbot-video",
                          params=ModelParams(variant="tiny-video", strict_native_assets=False,
                                             latent_channels=2, num_experts=4, experts_per_token=2,
                                             shared_experts=1, hidden_size=16, num_layers=1,
                                             attention_heads=2, patch_size=1, moe_expert_backend="loop")),
        adapter=AdapterConfig(type="selected_expert"),
        memory=MemoryConfig(frozen_weight_quantization="none", weight_residency_strategy="disabled"),
        training=TrainingSection(batch_size=1, max_steps=4, fp4_training_recipe="mxfp4_hybrid",
                                 policy_options={"alto_deoscillation": {"enabled": True,
                                                                       "warmup_steps": 0,
                                                                       "period": 3}}),
    )
    config.optimizer.type = "selected_expert_adamw"
    config.optimizer.selected_expert_ids = [1]
    register_builtin_components()

    def create():
        trainer = Trainer(copy.deepcopy(config))
        trainer.pipeline.to(device=device, dtype=torch.float32)
        components = build_training_runtime_components(trainer=trainer, config=trainer.config)
        return trainer, components.optimizer_result.optimizer

    source, optimizer = create()
    assert "alto_deoscillation" in source.training_policies.active_names
    parameters = list(source.get_trainable_parameters())
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    _update(parameters, optimizer, source.training_policies, pipeline=source.pipeline)
    trainer_state = copy.deepcopy(source.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    resumed, resumed_optimizer = create()
    resumed.load_state_dict(trainer_state)
    resumed_optimizer.load_state_dict(optimizer_state)
    _same(source.training_policies.state_dict(), resumed.training_policies.state_dict())
    for left, right in zip(source.get_trainable_parameters(), resumed.get_trainable_parameters()):
        assert torch.equal(left, right)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_resident_routed_selected_expert_resume(format):
    exercise_hybrid_resume(torch.device("cpu"), format)


def test_native_trainer_binds_and_restores_alto():
    exercise_native_trainer_resume(torch.device("cpu"))
