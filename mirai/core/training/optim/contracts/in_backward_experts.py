"""CPU contracts and an opt-in CUDA peak probe for in-backward experts."""

from __future__ import annotations

import copy
import math
import os

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.optim.in_backward_experts import InBackwardExpertStep
from mirai.core.training.optim.selected_expert_adam_mini import SelectedExpertAdamMini
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.core.training.optim.selected_expert_muon import SelectedExpertAdaMuon, SelectedExpertMuon
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.execution import (
    accumulate_training_gradients,
    apply_optimizer_update,
)


class Experts(torch.nn.Module):
    def __init__(self, *, layers=3, experts=4, width=4, device="cpu"):
        super().__init__()
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.randn(experts, width, width, device=device) / math.sqrt(width))
             for _ in range(layers)]
        )

    def forward(self, x):
        for weight in self.weights:
            x = x @ weight[0]
        return x.square().mean()


class Pipeline:
    def prepare_optimizer_step(self): pass
    def finish_optimizer_step(self): pass
    def discard_optimizer_step(self): pass
    def supports_runtime_offload_flush(self): return False


def _optimizer(kind, model):
    kwargs = {"expert_ids": [0, 2], "lr": 0.002, "weight_decay": 0.01}
    if kind == "solo":
        return SelectedExpertAdamW(model.parameters(), state_format="solo_4_2",
                                   betas=(0.8, 0.999), **kwargs)
    cls = {"adamw": SelectedExpertAdamW, "mini": SelectedExpertAdamMini,
           "muon": SelectedExpertMuon, "adamuon": SelectedExpertAdaMuon}[kind]
    return cls(model.parameters(), **kwargs)


def _outer(model, optimizer, scheduler, owner=None, *, non_finite=False):
    return apply_optimizer_update(
        params=list(model.parameters()), optimizer=optimizer, scheduler=scheduler,
        pipeline=Pipeline(), max_grad_norm=math.inf, optimizer_cpu_offload=False,
        non_finite_gradients=non_finite, non_finite_grad_policy="skip_step",
        consecutive_skipped_steps=0, max_consecutive_skipped_steps=3,
        skipped_steps=0, global_step=0, in_backward_experts=owner,
    )


def _assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _assert_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("kind", ["adamw", "solo", "mini", "muon", "adamuon"])
def test_updates_loss_input_gradient_state_and_checkpoint_parity(kind):
    torch.manual_seed(29)
    reference = Experts()
    candidate = copy.deepcopy(reference)
    unselected = [parameter.detach().clone()[[1, 3]] for parameter in candidate.parameters()]
    ref_opt = _optimizer(kind, reference)
    opt = _optimizer(kind, candidate)
    ref_schedule = torch.optim.lr_scheduler.StepLR(ref_opt, step_size=1, gamma=0.8)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.8)
    owner = InBackwardExpertStep(opt, candidate)
    for _ in range(2):
        ref_opt.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        x = torch.randn(2, 4, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        ref_loss, loss = reference(x), candidate(y)
        torch.testing.assert_close(ref_loss, loss, rtol=0, atol=0)
        ref_loss.backward()
        owner.backward(loss)
        assert all(parameter.grad is None for parameter in candidate.parameters())
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
        ref_result = _outer(reference, ref_opt, ref_schedule)
        result = _outer(candidate, opt, schedule, owner)
        assert result.advanced and result.global_step == ref_result.global_step == 1
        for expected, actual in zip(reference.parameters(), candidate.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        _assert_equal(ref_opt.state_dict(), opt.state_dict())
        for original, parameter in zip(unselected, candidate.parameters()):
            torch.testing.assert_close(original, parameter.detach()[[1, 3]], rtol=0, atol=0)
        assert schedule.state_dict() == ref_schedule.state_dict()
    restored = copy.deepcopy(candidate)
    restored_opt = _optimizer(kind, restored)
    restored_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    _assert_equal(opt.state_dict(), restored_opt.state_dict())
    opt.zero_grad(set_to_none=True)
    restored_opt.zero_grad(set_to_none=True)
    next_input = torch.randn(2, 4, requires_grad=True)
    restored_input = next_input.detach().clone().requires_grad_()
    owner.backward(candidate(next_input))
    restored(restored_input).backward()
    owner.enter_outer(non_finite=False)
    opt.step()
    owner.commit()
    restored_opt.step()
    for actual, expected in zip(candidate.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _assert_equal(opt.state_dict(), restored_opt.state_dict())
    owner.close()


def test_hook_releases_one_tensor_before_earlier_layer_backward():
    model = Experts(layers=2)
    optimizer = _optimizer("adamw", model)
    owner = InBackwardExpertStep(optimizer, model)
    observed = []
    handle = model.weights[0].register_hook(
        lambda grad: observed.append(model.weights[1].grad is None) or grad
    )
    owner.backward(model(torch.randn(2, 4, requires_grad=True)))
    assert observed == [True]
    assert all(parameter.grad is None for parameter in model.parameters())
    owner.enter_outer(non_finite=False)
    optimizer.step()
    owner.commit()
    handle.remove()
    owner.close()


def test_outer_step_cannot_repeat_an_expert_update():
    model = Experts(layers=1)
    optimizer = _optimizer("adamw", model)
    owner = InBackwardExpertStep(optimizer, model)
    owner.backward(model(torch.randn(2, 4, requires_grad=True)))
    with pytest.raises(RuntimeError, match="incomplete or poisoned"):
        optimizer.state_dict()
    updated = model.weights[0].detach().clone()
    owner.enter_outer(non_finite=False)
    model.weights[0].grad = torch.ones_like(model.weights[0])
    with pytest.raises(RuntimeError, match="double update"):
        optimizer.step()
    torch.testing.assert_close(model.weights[0], updated, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="poisoned"):
        owner.fail()
    owner.close()


def test_nonfinite_loss_skips_before_backward():
    model = Experts(layers=1)
    optimizer = _optimizer("adamw", model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    owner = InBackwardExpertStep(optimizer, model)
    class Trainer:
        def compute_loss_result(self, _batch):
            from types import SimpleNamespace
            return SimpleNamespace(loss=torch.tensor(float("inf")),
                                   loss_pre_accum=torch.tensor(float("inf")),
                                   diagnostics={})
    result = accumulate_training_gradients(
        trainer=Trainer(), grad_accum=1, build_batch=lambda _index: {},
        params=list(model.parameters()), gradient_cpu_offload=False,
        in_backward_experts=owner,
    )
    assert result.non_finite_loss and not optimizer.state
    update = _outer(model, optimizer, scheduler, owner, non_finite=True)
    assert not update.advanced and update.skipped_steps == 1
    assert scheduler.last_epoch == 0
    owner.close()


def test_nonfinite_before_any_update_can_skip():
    model = Experts(layers=1)
    optimizer = _optimizer("adamw", model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    owner = InBackwardExpertStep(optimizer, model)
    owner.backward((model.weights[0].sum() * 0).sqrt())
    assert owner.non_finite
    result = _outer(model, optimizer, scheduler, owner, non_finite=True)
    assert not result.advanced and result.skipped_steps == 1
    assert not optimizer.state
    assert scheduler.last_epoch == 0
    owner.close()


def test_failure_after_partial_update_poison_guards_and_removes_hooks():
    model = Experts(layers=2)
    optimizer = _optimizer("adamw", model)
    owner = InBackwardExpertStep(optimizer, model)
    def fail(_parameter):
        raise RuntimeError("injected backward failure")
    external = model.weights[0].register_post_accumulate_grad_hook(fail)
    with pytest.raises(RuntimeError, match="injected backward failure"):
        owner.backward(model(torch.randn(2, 4, requires_grad=True)))
    assert all(parameter.grad is None for parameter in model.parameters())
    external.remove()
    with pytest.raises(RuntimeError, match="poisoned"):
        owner.fail()
    owner.close()
    with pytest.raises(RuntimeError, match="poisoned"):
        optimizer.step()
    with pytest.raises(RuntimeError, match="poisoned"):
        optimizer.state_dict()


def test_rejects_aliased_model_storage_and_detached_saved_weight():
    model = Experts(layers=1)
    model.register_buffer("alias", model.weights[0].detach())
    with pytest.raises(ValueError, match="shared or aliased"):
        InBackwardExpertStep(_optimizer("adamw", model), model)
    del model.alias
    owner = InBackwardExpertStep(_optimizer("adamw", model), model)
    x = torch.randn(2, 4, requires_grad=True)
    weight = model.weights[0][0]
    loss = (x @ weight.detach()).sum() + (weight * 2).sum()
    with pytest.raises(ValueError, match="without a gradient dependency"):
        owner.backward(loss)
    owner.close()


@pytest.mark.parametrize("field,value,reason", [
    ("accum", 2, "gradient_accumulation=1"),
    ("clip", 1.0, "max_grad_norm=inf"),
    ("checkpoint", "standard", "checkpointing"),
    ("compile", True, "compiled"),
    ("offload", True, "CPU offload"),
    ("rounding", True, "stochastic rounding"),
])
def test_config_fails_closed(field, value, reason):
    config = TrainingConfig.from_dict({
        "adapter": {"type": "selected_expert"},
        "optimizer": {"type": "selected_expert_adamw", "selected_expert_ids": [0],
                      "in_backward_expert_step": True},
        "training": {"gradient_checkpointing": "off", "max_grad_norm": math.inf},
    })
    validate_training_runtime_config(config)
    if field == "accum":
        config.training.gradient_accumulation = value
    if field == "clip":
        config.training.max_grad_norm = value
    if field == "checkpoint":
        config.training.gradient_checkpointing = value
    if field == "compile":
        config.training.compile = value
    if field == "offload":
        config.training.gradient_cpu_offload = value
    if field == "rounding":
        config.optimizer.stochastic_rounding = value
    with pytest.raises(ValueError, match=reason):
        validate_training_runtime_config(config)


@pytest.mark.skipif(
    os.environ.get("MIRAI_RUN_SONAR_GPU_PEAK") != "1" or not torch.cuda.is_available(),
    reason="requires an exclusive CUDA GPU and MIRAI_RUN_SONAR_GPU_PEAK=1",
)
def test_cuda_peak_is_lower_than_deferred_selected_expert_step():
    def measure(in_backward):
        torch.manual_seed(61)
        model = Experts(layers=8, experts=8, width=768, device="cuda")
        optimizer = _optimizer("adamw", model)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        owner = InBackwardExpertStep(optimizer, model) if in_backward else None
        def step():
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(8, 768, device="cuda", requires_grad=True)
            loss = model(x)
            if owner is None:
                loss.backward()
            else:
                owner.backward(loss)
            _outer(model, optimizer, scheduler, owner)
        step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        if owner is not None:
            owner.close()
        return peak
    reference_peak = measure(False)
    candidate_peak = measure(True)
    assert candidate_peak < reference_peak, (reference_peak, candidate_peak)


@pytest.mark.parametrize("value", [0.25, float("nan"), float("inf")])
def test_expert_device_guard(monkeypatch, value):
    import builtins

    torch.manual_seed(9)
    model = Experts(layers=3)
    optimizer = _optimizer("adamw", model)
    owner = InBackwardExpertStep(optimizer, model)
    original = [p.detach().clone() for p in model.parameters()]
    loss = sum((p * value).sum() for p in model.parameters())
    calls = []
    real_dir, real_item = builtins.dir, torch.Tensor.item

    def track_dir(node):
        calls.append(type(node))
        return real_dir(node)

    def track_item(t):
        calls.append(t.dtype)
        return real_item(t)

    with monkeypatch.context() as m:
        m.setattr("mirai.core.training.optim.in_backward_experts.dir", track_dir, raising=False)
        m.setattr(torch.Tensor, "item", track_item)
        owner.backward(loss)
    assert not calls
    assert owner.non_finite == (not math.isfinite(value))
    if owner.non_finite:
        assert not optimizer.state
        torch.testing.assert_close(list(model.parameters()), original, rtol=0, atol=0)
    else:
        assert len(owner.norms) == 3
        assert not torch.equal(model.weights[0], original[0])


@pytest.mark.parametrize("kind", ["adamw", "solo", "mini", "muon", "adamuon"])
def test_expert_device_guard_preserves_existing_moments(kind):
    torch.manual_seed(77)
    model = Experts(layers=2)
    optimizer = _optimizer(kind, model)
    owner = InBackwardExpertStep(optimizer, model)
    owner.backward(model(torch.randn(2, 4)))
    owner.enter_outer(non_finite=False)
    optimizer.step()
    owner.commit()
    before = copy.deepcopy(optimizer.state_dict())
    weights = copy.deepcopy(model.state_dict())
    owner.backward(sum((p * float("inf")).sum() for p in model.parameters()))
    assert owner.non_finite
    owner.enter_outer(non_finite=True)
    _assert_equal(optimizer.state_dict(), before)
    _assert_equal(model.state_dict(), weights)
    owner.close()


@pytest.mark.parametrize("cls", [SelectedExpertAdamW, SelectedExpertAdamMini])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_stochastic_bf16_skipped_step(cls, invalid):
    model = Experts(layers=1).bfloat16()
    param = model.weights[0]
    optimizer = cls(model.parameters(), expert_ids=[0, 2], lr=0.002, stochastic_rounding=True)
    with pytest.raises(ValueError, match="stochastic rounding"):
        InBackwardExpertStep(optimizer, model)
    # Exercise the masked optimizer branch independently of the public RNG restriction.
    optimizer.stochastic_rounding = False
    owner = InBackwardExpertStep(optimizer, model)
    optimizer.stochastic_rounding = True
    for _ in range(2):
        owner.backward(param.sum())
        owner.enter_outer(non_finite=False)
        optimizer.step()
        owner.commit()
    state = optimizer.state[param]
    assert int(state["step"]) == 2
    second = "exp_avg_sq" if cls is SelectedExpertAdamW else "exp_avg_sq_mean"
    assert state["exp_avg"].count_nonzero() and state[second].count_nonzero()
    before = copy.deepcopy(state)
    weights = param.detach().clone()
    owner.backward((param * invalid).sum())
    assert owner.non_finite
    owner.enter_outer(non_finite=True)
    assert torch.equal(param.view(torch.int16), weights.view(torch.int16))
    for key in ("exp_avg", second, "step"):
        assert torch.equal(state[key].reshape(-1).view(torch.uint8), before[key].reshape(-1).view(torch.uint8))
    owner.close()
