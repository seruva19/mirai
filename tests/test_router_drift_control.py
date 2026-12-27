from copy import deepcopy
import json
from pathlib import Path
import re

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mirai.core.moe.monitoring import drift
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

WEIGHT = "router_drift_control_weight"
DECAY = "router_drift_control_ema_decay"


def test_defaults():
    training = TrainingConfig.from_dict({}).training
    for key in (WEIGHT, DECAY):
        assert hasattr(training, key)
        assert getattr(training, key) == 0.0


@pytest.mark.parametrize("decay", [0.0, 0.95])
def test_config(decay):
    cfg = TrainingConfig.from_dict(
        {
            "training": {WEIGHT: 0.01, DECAY: decay},
            "adapter": {"train_router": True, "target_preset": "attn_router_routed_experts"},
        }
    )
    validate_training_runtime_config(cfg)
    assert cfg.training.router_drift_control_weight == 0.01
    assert cfg.training.router_drift_control_ema_decay == decay


@pytest.mark.parametrize("key,value", [(WEIGHT, -0.01), (DECAY, -0.1), (DECAY, 1.0)])
def test_domain(key, value):
    with pytest.raises(ConfigError, match=rf"{key}.*(must|range|>=|<)") as error:
        TrainingConfig.from_dict({"training": {key: value}})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def test_router_required():
    with pytest.raises(
        ValueError, match=rf"(?i){WEIGHT}.*(train_router|trainable router|router training)"
    ) as error:
        cfg = TrainingConfig.from_dict(
            {"training": {WEIGHT: 0.1}, "adapter": {"train_router": False}}
        )
        validate_training_runtime_config(cfg)
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


@pytest.mark.parametrize("key", [WEIGHT, DECAY])
def test_strict_resume(key):
    legacy = resume._resume_contract_from_config({})
    assert legacy["training"].get(key) == 0.0
    assert resume._resume_contract_from_config({"training": {key: 0.3}})["training"][key] == 0.3


def _control(weight=1.0, decay=0.0, interval=10):
    assert hasattr(drift, "RouterDriftControl"), "Missing checkpointable router drift controller"
    control = drift.RouterDriftControl(weight=weight, ema_decay=decay, log_interval=interval)
    for symbol in ("observe", "state_dict", "load_state_dict"):
        assert hasattr(control, symbol)
    return control


@pytest.mark.parametrize("decay", [0.0, 0.75])
def test_anchor_gradient_and_checkpoint(decay):
    control = _control(0.5, decay)
    initial = torch.tensor([[1.0, -2.0, 0.0], [0.0, 2.0, -1.0]], requires_grad=True)
    first, _ = control.observe(initial, step=0)
    assert first.abs() < 1e-6
    current = initial.detach().neg().requires_grad_()
    loss, _ = control.observe(current, step=1)
    assert loss > 0
    loss.backward()
    assert initial.grad is None
    assert current.grad is not None
    expected = 0.5 * (current - initial.detach()).square().mean()
    kl = 0.5 * torch.nn.functional.kl_div(
        current.log_softmax(-1), initial.detach().softmax(-1), reduction="batchmean"
    )
    reference = expected if torch.isclose(loss, expected) else kl
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(current.grad, torch.autograd.grad(reference, current)[0])
    restored = _control(0.5, decay)
    saved = deepcopy(drift.router_drift_checkpoint_state(control))
    drift.load_router_drift_checkpoint_state(restored, saved)
    torch.testing.assert_close(restored.state_dict(), control.state_dict())
    anchor = (
        initial.detach()
        if decay == 0
        else initial.detach() * decay + current.detach() * (1 - decay)
    )
    for controller in (control, restored):
        value, _ = controller.observe(anchor, step=2)
        assert value.abs() < 1e-6
        value, _ = controller.observe(current, step=3)
        assert value > 0
        if controller is control:
            original = value
        else:
            torch.testing.assert_close(value, original)


def _rank(logits):
    sv = torch.linalg.svdvals(logits)
    p = sv / sv.sum()
    return torch.special.entr(p).sum().exp()


class _Operations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


def test_telemetry_only_on_log_steps(monkeypatch):
    control = _control(interval=3)
    x = torch.diag(torch.tensor([1.0, 2.0, 3.0, 5.0], requires_grad=True))
    control.observe(x, step=0)
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("Host synchronization on non-log step")

        for method in ("item", "cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, method, forbidden)
        patch.setattr(torch.cuda, "synchronize", forbidden)
        with _Operations() as ops:
            loss, metrics = control.observe(x, step=2)
    assert not metrics and loss.requires_grad
    assert not any(
        re.search("local_scalar_dense|svd|eigval|bincount|entr\\.", op) for op in ops.names
    )
    _, metrics = control.observe(x, step=3)
    assert metrics["router_effective_rank"] == pytest.approx(_rank(x.detach()).item(), rel=1e-5)
    assert metrics["router_entropy"] == pytest.approx(torch.log(torch.tensor(4.0)).item())


def test_disabled_skips_all_tensor_work():
    control = _control(0.0)
    x = torch.randn(4, 3, requires_grad=True)
    with _Operations() as ops:
        loss, metrics = control.observe(x, step=0)
    assert not ops.names
    assert loss is None and not metrics and not control.state_dict()


def test_stabilizes_quantized_low_rank_updates():
    rng = torch.Generator().manual_seed(41)
    initial = torch.eye(8)
    target = torch.randn(8, 1, generator=rng) @ torch.randn(1, 8, generator=rng)
    noise = torch.randn(50, 8, 8, generator=rng) * 0.035

    def train(weight):
        control = _control(weight, interval=100)
        logits = initial.clone().requires_grad_()
        for step, perturbation in enumerate(noise):
            penalty, _ = control.observe(logits, step=step)
            objective = (logits - target).square().mean()
            if penalty is not None:
                objective = objective + penalty
            (grad,) = torch.autograd.grad(objective, logits)
            with torch.no_grad():
                update = grad * 32 + perturbation
                logits.sub_(0.04 * (update * 32).round() / 32)
        return _rank(logits.detach()), (logits.detach() - initial).norm()

    base_rank, base_drift = train(0.0)
    rank, distance = train(3.0)
    assert rank > base_rank
    assert distance < 0.5 * base_drift


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"training.router_drift_control_weight", "training.router_drift_control_ema_decay"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    lines = [
        line
        for line in section.splitlines()
        if re.search(r"router[-_ ]drift[-_ ]control", line, re.I)
    ]
    assert any(not re.search(r"lingbot|magi2|vidu|agnes", line, re.I) for line in lines), lines
