"""Hidden MESH lifecycle, numerical and checkpoint contracts."""

from __future__ import annotations

import copy
import gc
import json
import math
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint
from mirai.core.training.optim.gradient_buffer import optimizer_gradient_buffer
from mirai.core.training.optim.gradients import clip_grad_norm_with_offload
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.core.training.optim.selected_expert_skew_mesh import (
    SelectedExpertMESH, SelectedExpertMESHFull, SelectedExpertSkewAdam,
    optimizer_owned_tensor_bytes,
)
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


_MIXED_STEPS = 200
_MIXED_WARMUP = 10
_MIXED_SELECTION = (0, 2)
_MIXED_LR = {"mesh": 0.0005, "skew_adam": 0.003, "adamw": 0.003}


class _SyntheticMixedBlock(torch.nn.Module):
    """Fixed token routes with learned gate weights and an attention residual."""

    def __init__(self, initial, device):
        super().__init__()
        self.expert = torch.nn.Parameter(initial["expert"].to(device).clone())
        self.backbone = torch.nn.Parameter(initial["backbone"].to(device).clone())
        self.router = torch.nn.Parameter(initial["router"].to(device).clone())

    def forward(self, tokens, routes):
        hidden = tokens + tokens @ self.backbone
        gate = (hidden @ self.router).gather(1, routes).softmax(dim=-1)
        outputs = torch.einsum("ni,eij->nej", hidden, self.expert)
        chosen = outputs.gather(1, routes.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        return hidden + (chosen * gate.unsqueeze(-1)).sum(dim=1)


def _synthetic_mixed_workload(device):
    # All variants use the same CPU-generated input, initialization and teacher.
    generator = torch.Generator(device="cpu").manual_seed(918)
    positions = torch.linspace(-1, 1, 16)
    tokens = torch.stack((positions, positions.square() - 0.3,
                          torch.sin(positions * math.pi),
                          torch.cos(positions * math.pi)), dim=1)
    tokens = tokens + torch.softmax(tokens @ tokens.T * 0.5, dim=-1) @ tokens
    routes = torch.tensor([[0, 1] if index < 8 else [2, 3] for index in range(16)])
    initial = {
        "expert": torch.randn(4, 4, 4, generator=generator) * 0.1,
        "backbone": torch.randn(4, 4, generator=generator) * 0.02,
        "router": torch.randn(4, 4, generator=generator) * 0.1,
    }
    teacher = {name: value.clone() for name, value in initial.items()}
    teacher["backbone"] += torch.eye(4) * 0.08
    teacher["expert"][list(_MIXED_SELECTION)] += (
        torch.randn(2, 4, 4, generator=generator) * 0.02
    )
    teacher["router"] += torch.randn(4, 4, generator=generator) * 0.03
    tokens, routes = tokens.to(device), routes.to(device)
    with torch.no_grad():
        target = _SyntheticMixedBlock(teacher, device)(tokens, routes).detach()
    return initial, tokens, routes, target


def _synthetic_mixed_optimizers(kind, model):
    lr = _MIXED_LR[kind]
    if kind == "adamw":
        # SelectedExpertAdamW owns only the expert axis; AdamW owns the other
        # two roles with the same router-no-decay policy as the mixed optimizer.
        return (
            SelectedExpertAdamW([model.expert], expert_ids=_MIXED_SELECTION,
                                named_params=(("expert", model.expert),),
                                lr=lr, weight_decay=0.01),
            torch.optim.AdamW([
                {"params": [model.backbone], "weight_decay": 0.01},
                {"params": [model.router], "weight_decay": 0.0},
            ], lr=lr),
        )
    cls = {"mesh": SelectedExpertMESH, "skew_adam": SelectedExpertSkewAdam}[kind]
    named = tuple(model.named_parameters())
    return (cls([parameter for _, parameter in named], named_params=named,
                expert_ids_by_name={"expert": _MIXED_SELECTION},
                parameter_roles={"expert": "expert", "backbone": "backbone", "router": "router"},
                lr=lr, weight_decay=0.01),)


class _SyntheticTrainer:
    def __init__(self, model, tokens, routes, target):
        self.model, self.tokens, self.routes, self.target = model, tokens, routes, target

    def loss(self):
        return (self.model(self.tokens, self.routes) - self.target).square().mean()

    def compute_loss_result(self, _batch):
        loss = self.loss()
        detached = loss.detach()
        return SimpleNamespace(loss=loss, loss_pre_accum=detached, diagnostics={},
                               per_sample_loss=detached[None], loss_weights=torch.ones_like(detached)[None],
                               weighted_loss=detached[None], timesteps=torch.zeros_like(detached)[None],
                               auxiliary_losses={})


class _NoOpScheduler:
    def step(self):
        pass


def _synthetic_mixed_steps(kind, model, optimizers, trainer, start, stop, *, checkpoint=None):
    params = list(model.parameters())
    buffer = optimizer_gradient_buffer(optimizers[0])
    gradient_bytes = 0
    for step in range(start, stop):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = _MIXED_LR[kind] * min((step + 1) / _MIXED_WARMUP, 1.0)
        accumulated = accumulate_training_gradients(
            trainer=trainer, grad_accum=1, build_batch=lambda _: {}, params=params,
            gradient_cpu_offload=False, gradient_buffer=buffer,
        )
        assert not accumulated.non_finite_loss and not accumulated.non_finite_gradient
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in params)
        if step == 0:
            assert all(torch.count_nonzero(parameter.grad).item() for parameter in params)
            # Unselected rows receive a gradient, so immutability tests the mask.
            assert all(torch.count_nonzero(model.expert.grad[row]).item() for row in (1, 3))
        gradient_bytes = max(gradient_bytes, sum(
            parameter.grad.numel() * parameter.grad.element_size() for parameter in params
        ))
        for optimizer in optimizers:
            result = apply_optimizer_update(
                params=params, optimizer=optimizer, scheduler=_NoOpScheduler(), pipeline=Pipeline(),
                max_grad_norm=math.inf, optimizer_cpu_offload=False, non_finite_gradients=False,
                non_finite_grad_policy="skip_step", consecutive_skipped_steps=0,
                max_consecutive_skipped_steps=4, skipped_steps=0, global_step=step,
            )
            assert result.advanced and math.isfinite(result.grad_norm)
        if checkpoint is not None and step + 1 == _MIXED_STEPS // 2:
            save_checkpoint(checkpoint, {"step": step + 1, "model": model.state_dict(),
                                         "optimizers": [optimizer.state_dict() for optimizer in optimizers]})
    return gradient_bytes


def exercise_synthetic_mixed_fit(kind, device, checkpoint):
    """Run matched 200-step workloads and replay the checkpointed second half."""
    initial, tokens, routes, target = _synthetic_mixed_workload(device)
    # Warm up operators without carrying model or optimizer state into the run.
    warm_model = _SyntheticMixedBlock(initial, device)
    warm_optimizers = _synthetic_mixed_optimizers(kind, warm_model)
    warm_trainer = _SyntheticTrainer(warm_model, tokens, routes, target)
    _synthetic_mixed_steps(kind, warm_model, warm_optimizers, warm_trainer, 0, 2)
    del warm_trainer, warm_optimizers, warm_model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        allocated_at_start = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        allocated_at_start = None
    model = _SyntheticMixedBlock(initial, device)
    optimizers = _synthetic_mixed_optimizers(kind, model)
    trainer = _SyntheticTrainer(model, tokens, routes, target)
    initial_loss = float(trainer.loss().detach().cpu())
    gradient_bytes = _synthetic_mixed_steps(kind, model, optimizers, trainer, 0, _MIXED_STEPS,
                                             checkpoint=checkpoint)
    final_loss = float(trainer.loss().detach().cpu())
    hidden_bytes = optimizers[0].hidden_buffer_tensor_bytes() if kind == "mesh" else 0
    state_bytes = sum(optimizer_owned_tensor_bytes(optimizer) for optimizer in optimizers)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        cuda_peak = torch.cuda.max_memory_allocated(device)
    else:
        cuda_peak = None
    final = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}
    result = {
        "optimizer": kind, "device": str(device), "dtype": "float32", "seed": 918,
        "steps": _MIXED_STEPS, "warmup_steps": _MIXED_WARMUP, "learning_rate": _MIXED_LR[kind],
        "initial_loss": initial_loss, "final_loss": final_loss,
        "optimizer_state_tensor_bytes": state_bytes, "hidden_momentum_tensor_bytes": hidden_bytes,
        "optimizer_and_hidden_tensor_bytes": state_bytes + hidden_bytes,
        "ordinary_gradient_tensor_bytes": gradient_bytes,
        "cuda_allocated_at_start_bytes": allocated_at_start, "cuda_peak_allocated_bytes": cuda_peak,
    }
    del trainer, optimizers, model
    gc.collect()
    payload = load_checkpoint(checkpoint)
    restored = _SyntheticMixedBlock(initial, device)
    restored.load_state_dict(payload["model"])
    restored_optimizers = _synthetic_mixed_optimizers(kind, restored)
    for optimizer, saved in zip(restored_optimizers, payload["optimizers"]):
        optimizer.load_state_dict(saved)
    resumed_trainer = _SyntheticTrainer(restored, tokens, routes, target)
    assert payload["step"] == _MIXED_STEPS // 2
    _synthetic_mixed_steps(kind, restored, restored_optimizers, resumed_trainer,
                           payload["step"], _MIXED_STEPS)
    for name, parameter in restored.named_parameters():
        torch.testing.assert_close(parameter.detach().cpu(), final[name], rtol=0, atol=0)
    torch.testing.assert_close(final["expert"][[1, 3]], initial["expert"][[1, 3]], rtol=0, atol=0)
    for name in ("backbone", "router"):
        assert not torch.equal(final[name], initial[name])
    assert all(not torch.equal(final["expert"][row], initial["expert"][row])
               for row in _MIXED_SELECTION)
    assert state_bytes > 0 and gradient_bytes > 0
    assert (hidden_bytes > 0) == (kind == "mesh")
    return result


@pytest.mark.parametrize("kind", ("mesh", "skew_adam", "adamw"))
def test_synthetic_mixed_role_fit_and_resume(kind, tmp_path, record_property):
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = exercise_synthetic_mixed_fit(kind, "cpu", tmp_path / f"{kind}.pt")
    finally:
        torch.set_num_threads(old_threads)
    record_property("synthetic_mixed_role", json.dumps(result, sort_keys=True))
    print(json.dumps(result, sort_keys=True))
    # Match the existing 200-step synthetic expert contract's reduction floor.
    assert result["final_loss"] < result["initial_loss"] * 0.5


def test_mesh_lazy_raw_capture(monkeypatch):
    p = torch.nn.Parameter(torch.ones(8, 3, 3))
    opt = _optimizer(SelectedExpertMESH, p)
    _backward(opt, p, torch.ones_like(p))
    opt.step()
    opt.zero_grad()
    buffer = opt.gradient_buffer
    buffer.prepare_backward()
    assert p.grad is None
    raw = torch.full_like(p, 0.25)
    with monkeypatch.context() as m:
        for name in ("tolist", "item", "__bool__"):
            m.setattr(torch.Tensor, name, lambda *_: pytest.fail("host read inside hook"))
        (p * raw).sum().backward()
    buffer.finish_backward()
    torch.testing.assert_close(buffer.raw_norm(p), raw.norm(), rtol=0, atol=0)
    expected = raw[0] + buffer.rows[p][0] * opt.param_groups[0]["betas"][0]
    torch.testing.assert_close(p.grad[0], expected, rtol=0, atol=0)
    opt.step()
    torch.testing.assert_close(buffer.rows[p][0], expected, rtol=0, atol=0)
