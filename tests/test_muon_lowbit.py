import importlib
import importlib.util
import re
import random
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.lifecycle import session_resume, session_state
from mirai.core.training.control.live_control_actions import build_training_runtime_overrides
from mirai.core.training.optim import optimizer as registry

MODULE = "mirai.core.training.optim.muon_lowbit"
KEY = "muon_state_quantization"
TYPES = {"muon_8bit": ("int8", "Muon8Bit", torch.int8, 7), "muon_q4": ("int4", "MuonQ4", torch.uint8, 12)}


def _api():
    assert importlib.util.find_spec(MODULE) is not None
    return importlib.import_module(MODULE)


def _require(owner, name):
    assert hasattr(owner, name), name
    return getattr(owner, name)


def _reject(payload, pattern):
    with pytest.raises(ValueError) as exc:
        validate_training_runtime_config(TrainingConfig.from_dict(payload))
    message = str(exc.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert re.search(pattern, message, re.I), message


def _config(kind, quant="none", offload=False):
    cfg = TrainingConfig.from_dict({"optimizer": {"type": kind, KEY: quant},
                                    "training": {"optimizer_cpu_offload": offload}})
    validate_training_runtime_config(cfg)
    assert cfg.optimizer.type == kind
    assert _require(cfg.optimizer, KEY) in {quant, TYPES[kind][0]}
    return cfg


@pytest.mark.parametrize("kind", TYPES)
def test_registry_and_canonical_resume(kind):
    assert _require(TrainingConfig.from_dict({}).optimizer, KEY) == "none"
    caps = registry.get_optimizer_capabilities(kind)
    assert caps.muon and caps.supports_cpu_offload
    implicit = _config(kind, offload=True)
    explicit = _config(kind, TYPES[kind][0], True)
    contract = resume._resume_contract_from_config
    assert contract(implicit) == contract(explicit)
    assert contract(explicit)["optimizer"][KEY] == TYPES[kind][0]
    assert contract(explicit) != contract(TrainingConfig.from_dict({}))


@pytest.mark.parametrize("kind,quant", [
    ("muon_8bit", "int4"), ("muon_q4", "int8"), ("adamw", False), ("adamw", "fp8"),
    *[(name, q) for name in ("adamw", "lora_muon", "selected_expert_muon") for q in ("int4", "int8")],
])
def test_invalid_quantization(kind, quant):
    _reject({"optimizer": {"type": kind, KEY: quant}},
            KEY + r".*(none|int4|int8|muon_8bit|muon_q4|string)")


@pytest.mark.parametrize("kind", TYPES)
def test_zenflow_requires_adamw(kind):
    _reject({"optimizer": {"type": kind, KEY: TYPES[kind][0], "zenflow_async_offload": True},
             "training": {"optimizer_cpu_offload": True}}, "zenflow.*adamw")


def test_shared_matrix_sign():
    name = "mirai.core.training.optim.muon_math"
    assert importlib.util.find_spec(name) is not None
    math = importlib.import_module(name)
    from mirai.core.training.optim import lora_muon
    sign = _require(math, "matrix_sign_newton_schulz")
    for module in (lora_muon, _api()):
        assert _require(module, sign.__name__) is sign
    matrix = torch.eye(8)
    torch.testing.assert_close(sign(matrix), matrix, atol=.1, rtol=.1)


def _build(kind, params, offload=False):
    cls = _require(_api(), TYPES[kind][1])
    result = registry.build_optimizer(params=params, optimizer_type=kind, lr=.01, weight_decay=0.,
                                      allow_fallback=False, muon_state_quantization=TYPES[kind][0])
    assert isinstance(result.optimizer, cls) and not result.used_fallback
    if offload:
        result.optimizer = registry.build_cpu_offload_optimizer(result.optimizer)
    return result


def _tensors(tree):
    if torch.is_tensor(tree):
        yield tree
    elif isinstance(tree, (list, tuple, dict)):
        for value in (tree.values() if isinstance(tree, dict) else tree):
            yield from _tensors(value)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("shape", [(1024, 32), (2048, 64), (1024, 1024)])
def test_total_persistent_state(kind, shape):
    torch.manual_seed(923)
    params = [torch.nn.Parameter(torch.randn(s)) for s in (shape, (16,), ())]
    opt = _build(kind, params).optimizer
    ref = torch.optim.AdamW([torch.nn.Parameter(p.detach().clone()) for p in params])
    for optimizer in (opt, ref):
        for p in optimizer.param_groups[0]["params"]:
            p.grad = torch.randn_like(p)
        optimizer.step()
    _, _, dtype, ratio = TYPES[kind]
    state = list(_tensors(opt.state[params[0]]))
    n = params[0].numel()
    assert sum(t.numel() for t in state if t.dtype == dtype) == (n if dtype == torch.int8 else n//2)
    assert any(t.dtype in (torch.float32, torch.bfloat16) and t.numel() == n//128 for t in state)
    assert all(p.isfinite().all() for p in params)

    def size(optimizer):
        return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                    for t in _tensors(optimizer.state_dict()["state"])}.values())

    assert size(ref) / size(opt) >= ratio


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("offload", [False, True])
def test_session_resume_packed_state(kind, offload):
    torch.manual_seed(3)
    cfg = _config(kind, offload=offload)
    p = torch.nn.Parameter(torch.randn(17, 9))
    first = _build(kind, [p], offload)
    p.grad = torch.randn_like(p)
    first.optimizer.step()
    q = torch.nn.Parameter(p.detach().clone())
    second = _build(kind, [q], offload)
    trainer = SimpleNamespace(pipeline=torch.nn.Identity(), strategy=SimpleNamespace(get_checkpoint_metadata=dict),
                              state_dict=dict, load_state_dict=lambda data: None)
    state = session_state.init_training_run_state(trainer=trainer, config=cfg)
    common = dict(config=cfg, trainer=trainer, rng=random.Random(15), dataset_snapshot_id="dataset",
                  cache_snapshot_id="cache", model_snapshot_id="model", runtime_overrides=build_training_runtime_overrides())
    payload = deepcopy(session_state.build_checkpoint_payload(
        step=1, state=state, optimizer=first.optimizer, optimizer_result=first, manifest_sha256="a"*64,
        scheduler=torch.optim.lr_scheduler.StepLR(first.optimizer, 10), **common))
    assert payload["optimizer_identity"] == resume.optimizer_implementation_identity(second)
    assert payload["optimizer_identity"]["resolved_type"] == kind
    session_resume.apply_resume_checkpoint(
        checkpoint_payload=payload, resume_path="resume.pt", run_state=state, optimizer=second.optimizer,
        optimizer_result=second, scheduler=torch.optim.lr_scheduler.StepLR(second.optimizer, 10), **common)
    assert any(t.dtype == TYPES[kind][2] for t in _tensors(second.optimizer.state_dict()))
    torch.testing.assert_close(first.optimizer.state_dict(), second.optimizer.state_dict(), rtol=0, atol=0)
    p.grad = torch.randn_like(p)
    q.grad = p.grad.clone()
    first.optimizer.step()
    second.optimizer.step()
    assert torch.equal(p, q)


@pytest.mark.parametrize("kind", TYPES)
def test_lora_convergence(kind):
    from mirai.core.training.optim.muon_math import matrix_sign_newton_schulz_batched

    _api()
    torch.manual_seed(365)
    x, a, target = torch.randn(64, 16), torch.randn(16, 4), torch.randn(4, 8)
    features = x @ a
    y = features @ target
    losses = []
    for name in (None, kind):
        b = torch.nn.Parameter(torch.zeros_like(target))
        opt = _build(name, [b]).optimizer if name else None
        momentum = torch.zeros_like(b)
        for _ in range(100):
            b.grad = None
            loss = (features @ b - y).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            if opt is not None:
                opt.step()
            else:
                with torch.no_grad():
                    momentum.lerp_(b.grad, .05)
                    direction = matrix_sign_newton_schulz_batched(b.grad.lerp(momentum, .95))
                    b.add_(direction, alpha=-.01 * .2 * max(b.shape)**.5)
        losses.append((features @ b - y).square().mean().item())
    assert max(losses) < y.square().mean().item()
    assert losses[1] == pytest.approx(losses[0], rel=.1)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("field,value", [
    ("muon_momentum", 1.), ("muon_ns_steps", 0), ("muon_eps", float("nan")), ("muon_rms_target", 0.),
])
def test_invalid_muon_hyperparameters(kind, field, value):
    config = _config(kind)
    setattr(config.optimizer, field, value)
    with pytest.raises(ValueError, match=field):
        validate_training_runtime_config(config)
