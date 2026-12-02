"""Hidden MESH lifecycle, numerical and checkpoint contracts."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.optim.gradients import clip_grad_norm_with_offload
from mirai.core.training.optim.selected_expert_skew_mesh import SelectedExpertMESH, SelectedExpertMESHFull
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.execution import accumulate_training_gradients, apply_optimizer_update


class Pipeline:
    def prepare_optimizer_step(self): pass
    def finish_optimizer_step(self): pass
    def discard_optimizer_step(self): pass
    def supports_runtime_offload_flush(self): return False


def _optimizer(cls, parameter):
    return cls([parameter], expert_ids=(0, 2), named_params=(("expert", parameter),),
               lr=0.01, weight_decay=0.02)


def _backward(optimizer, parameter, gradient):
    optimizer.zero_grad()
    optimizer.gradient_buffer.prepare_backward()
    (parameter * gradient).sum().backward()
    optimizer.gradient_buffer.finish_backward()


def _apply(optimizer, parameter, scheduler, *, non_finite=False):
    return apply_optimizer_update(
        params=[parameter], optimizer=optimizer, scheduler=scheduler, pipeline=Pipeline(),
        max_grad_norm=math.inf, optimizer_cpu_offload=False,
        non_finite_gradients=non_finite, non_finite_grad_policy="skip_step",
        consecutive_skipped_steps=0, max_consecutive_skipped_steps=4,
        skipped_steps=0, global_step=0,
    )


def exercise_fp32_reference_and_resume(device):
    initial = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 2, 2) / 10
    parameter = torch.nn.Parameter(initial.clone())
    reference = torch.nn.Parameter(initial.clone())
    optimizer = _optimizer(SelectedExpertMESH, parameter)
    full = _optimizer(SelectedExpertMESHFull, reference)
    for values in ((1.0, 7.0, -0.5), (0.0, 2.0, 0.3), (0.4, -1.0, 0.0)):
        gradient = torch.stack([torch.full((2, 2), value, device=device) for value in values])
        _backward(optimizer, parameter, gradient)
        full.zero_grad()
        (reference * gradient).sum().backward()
        assert clip_grad_norm_with_offload([parameter], max_norm=math.inf,
                                           gradient_buffer=optimizer.gradient_buffer) == pytest.approx(
                                               float(gradient.float().norm().item()))
        optimizer.step()
        full.step()
        torch.testing.assert_close(parameter, reference, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(parameter[1], initial[1], rtol=0, atol=0)
    assert optimizer.owned_state_bytes_by_role()["expert"] == 0
    assert optimizer.hidden_buffer_tensor_bytes() == 2 * 2 * 2 * 4
    assert all(not state for state in optimizer.state.values())
    checkpoint = copy.deepcopy(optimizer.state_dict())
    restored_parameter = torch.nn.Parameter(parameter.detach().clone())
    restored = _optimizer(SelectedExpertMESH, restored_parameter)
    restored.load_state_dict(checkpoint)
    gradient = torch.ones_like(parameter)
    for candidate, opt in ((parameter, optimizer), (restored_parameter, restored)):
        _backward(opt, candidate, gradient)
        opt.step()
    torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)
    assert restored.hidden_buffer_tensor_bytes() == optimizer.hidden_buffer_tensor_bytes()


def test_fp32_reference_and_resume():
    exercise_fp32_reference_and_resume("cpu")


def test_float64_gradient_norm_for_expert_and_backbone():
    expert = torch.nn.Parameter(torch.ones(3, 2, 2, dtype=torch.float64))
    backbone = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64))
    optimizer = SelectedExpertMESH(
        [expert, backbone], expert_ids=(0, 2),
        named_params=(("expert", expert), ("backbone", backbone)),
        parameter_roles={"expert": "expert", "backbone": "backbone"},
    )
    expert_gradient = torch.arange(12, dtype=torch.float64).reshape_as(expert) / 7
    backbone_gradient = torch.arange(4, dtype=torch.float64).reshape_as(backbone) / 3
    optimizer.zero_grad()
    optimizer.gradient_buffer.prepare_backward()
    ((expert * expert_gradient).sum() + (backbone * backbone_gradient).sum()).backward()
    optimizer.gradient_buffer.finish_backward()
    expected = torch.stack((expert_gradient.norm(), backbone_gradient.norm())).norm().item()
    actual = clip_grad_norm_with_offload(
        [expert, backbone], max_norm=math.inf, gradient_buffer=optimizer.gradient_buffer,
    )
    assert actual == pytest.approx(expected, rel=1e-14)
    optimizer.step()


def test_bfloat16_uses_gradient_dtype_rounding():
    parameter = torch.nn.Parameter(torch.ones(3, 2, 2, dtype=torch.bfloat16))
    optimizer = _optimizer(SelectedExpertMESH, parameter)
    previous = torch.zeros((2, 2), dtype=torch.bfloat16)
    for value in (0.123, 0.002, -0.07):
        gradient = torch.zeros_like(parameter)
        gradient[0].fill_(value)
        expected = (previous * 0.9).to(torch.bfloat16)
        expected.add_(gradient[0])
        _backward(optimizer, parameter, gradient)
        torch.testing.assert_close(parameter.grad[0], expected, rtol=0, atol=0)
        optimizer.step()
        previous = expected.clone()
    assert optimizer.hidden_buffer_tensor_bytes() == previous.numel() * previous.element_size()


def test_native_trainer_prepares_each_backward_and_discards_exceptions():
    parameter = torch.nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(SelectedExpertMESH, parameter)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    gradient = torch.ones_like(parameter)
    class Trainer:
        def compute_loss_result(self, _batch):
            loss = (parameter * gradient).sum()
            return SimpleNamespace(loss=loss, loss_pre_accum=loss.detach(), diagnostics={},
                                   per_sample_loss=loss.detach()[None], loss_weights=torch.ones(1),
                                   weighted_loss=loss.detach()[None], timesteps=torch.zeros(1), auxiliary_losses={})
    for _ in range(2):
        optimizer.zero_grad()
        result = accumulate_training_gradients(
            trainer=Trainer(), grad_accum=1, build_batch=lambda _: {}, params=[parameter],
            gradient_cpu_offload=False, gradient_buffer=optimizer.gradient_buffer,
        )
        assert not result.non_finite_loss
        assert optimizer.gradient_buffer.phase == "ready"
        update = _apply(optimizer, parameter, scheduler)
        assert update.grad_norm == pytest.approx(float(gradient.norm().item()))
    checkpoint = copy.deepcopy(optimizer.state_dict())
    class FailBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value): return value.sum()
        @staticmethod
        def backward(ctx, grad): raise RuntimeError("backward failed")
    class FailingTrainer:
        def compute_loss_result(self, _batch):
            loss = FailBackward.apply(parameter)
            return SimpleNamespace(loss=loss, loss_pre_accum=loss.detach(), diagnostics={})
    optimizer.zero_grad()
    with pytest.raises(RuntimeError, match="backward failed"):
        accumulate_training_gradients(
            trainer=FailingTrainer(), grad_accum=1, build_batch=lambda _: {}, params=[parameter],
            gradient_cpu_offload=False, gradient_buffer=optimizer.gradient_buffer,
        )
    assert optimizer.gradient_buffer.phase == "idle" and parameter.grad is None
    assert torch.equal(checkpoint["mirai_mesh_hidden_buffer"]["rows"][0][0],
                       optimizer.state_dict()["mirai_mesh_hidden_buffer"]["rows"][0][0])


def test_absent_and_zero_rows_do_not_advance_and_zero_grad_modes():
    parameter = torch.nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(SelectedExpertMESH, parameter)
    gradient = torch.zeros_like(parameter)
    gradient[0] = 1
    _backward(optimizer, parameter, gradient)
    optimizer.step()
    original = copy.deepcopy(optimizer.state_dict())
    before = parameter.detach().clone()
    optimizer.zero_grad(set_to_none=False)
    assert parameter.grad is not None and not torch.count_nonzero(parameter.grad)
    optimizer.gradient_buffer.prepare_backward()
    (torch.ones((), requires_grad=True) * 2).backward()
    optimizer.gradient_buffer.finish_backward()
    assert parameter.grad is None
    optimizer.step()
    assert torch.equal(before, parameter)
    assert torch.equal(original["mirai_mesh_hidden_buffer"]["rows"][0][0],
                       optimizer.state_dict()["mirai_mesh_hidden_buffer"]["rows"][0][0])
    _backward(optimizer, parameter, torch.zeros_like(parameter))
    optimizer.step()
    assert torch.equal(before, parameter)


def test_skips_preserve_hidden_buffer_and_checkpoint_rejects_inflight_or_mismatch():
    parameter = torch.nn.Parameter(torch.ones(3, 2, 2))
    optimizer = _optimizer(SelectedExpertMESH, parameter)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    _backward(optimizer, parameter, torch.ones_like(parameter))
    _apply(optimizer, parameter, scheduler)
    before = parameter.detach().clone()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    optimizer.zero_grad()
    optimizer.gradient_buffer.prepare_backward()
    with pytest.raises(RuntimeError, match="in-flight"):
        optimizer.state_dict()
    (parameter * torch.full_like(parameter, float("nan"))).sum().backward()
    optimizer.gradient_buffer.finish_backward()
    result = _apply(optimizer, parameter, scheduler, non_finite=True)
    assert not result.advanced and torch.equal(before, parameter)
    assert torch.equal(checkpoint["mirai_mesh_hidden_buffer"]["rows"][0][0],
                       optimizer.state_dict()["mirai_mesh_hidden_buffer"]["rows"][0][0])
    class Trainer:
        def compute_loss_result(self, _batch):
            return SimpleNamespace(loss=torch.tensor(float("inf")),
                                   loss_pre_accum=torch.tensor(float("inf")), diagnostics={})
    result = accumulate_training_gradients(
        trainer=Trainer(), grad_accum=1, build_batch=lambda _: {}, params=[parameter],
        gradient_cpu_offload=False, gradient_buffer=optimizer.gradient_buffer,
    )
    assert result.non_finite_loss and optimizer.gradient_buffer.phase == "idle"
    assert torch.equal(checkpoint["mirai_mesh_hidden_buffer"]["rows"][0][0],
                       optimizer.state_dict()["mirai_mesh_hidden_buffer"]["rows"][0][0])
    bad = copy.deepcopy(checkpoint)
    bad["mirai_mesh_hidden_buffer"]["rows"][0][1] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="selection"):
        optimizer.load_state_dict(bad)
    bad = copy.deepcopy(checkpoint)
    bad["mirai_mesh_hidden_buffer"]["rows"][0][0] = torch.zeros(2, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tensor mismatch"):
        optimizer.load_state_dict(bad)


@pytest.mark.parametrize("field,value", [
    ("accum", 2), ("clip", 1.0), ("checkpoint", "standard"), ("compile", True),
    ("offload", True), ("fp4", "mxfp4_grad"), ("in_backward", True),
])
def test_unsupported_configuration_fails_closed(field, value):
    config = TrainingConfig.from_dict({
        "adapter": {"type": "selected_expert"},
        "optimizer": {"type": "selected_expert_mesh", "selected_expert_ids": [0]},
        "training": {"gradient_checkpointing": "off", "max_grad_norm": math.inf},
    })
    validate_training_runtime_config(config)
    target, name = {
        "accum": (config.training, "gradient_accumulation"),
        "clip": (config.training, "max_grad_norm"),
        "checkpoint": (config.training, "gradient_checkpointing"),
        "compile": (config.training, "compile"),
        "offload": (config.training, "gradient_cpu_offload"),
        "fp4": (config.training, "fp4_training_recipe"),
        "in_backward": (config.optimizer, "in_backward_expert_step"),
    }[field]
    setattr(target, name, value)
    with pytest.raises(ValueError):
        validate_training_runtime_config(config)
