import inspect
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.residency import tape_sac as sac, selective_checkpoint
from mirai.core.training.runtime.contract import validate_training_runtime_config

COST = "tape_sac_reload_cost_ms_per_gb"
PATH = "tape_sac_layer_profile_path"
POLICY = {"activation_checkpointing_policy": "tape_sac", "tape_sac_budget_gib": .25}


def _require(owner, name):
    assert hasattr(owner, name), name
    return getattr(owner, name)


def _reject(payload, pattern):
    with pytest.raises(ValueError) as exc:
        validate_training_runtime_config(TrainingConfig.from_dict(payload))
    message = str(exc.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert re.search(pattern, message, re.I), message


def _payload(memory):
    return {"training": {"gradient_checkpointing": "off"}, "memory": memory}


def test_resident_reload_transport():
    base = TrainingConfig.from_dict(_payload(POLICY))
    assert _require(base.memory, COST) == 0 and _require(base.memory, PATH) == ""
    cfg = TrainingConfig.from_dict(_payload({**POLICY, COST: 2.5, PATH: "layers.json"}))
    assert getattr(cfg.memory, COST) == 2.5 and getattr(cfg.memory, PATH) == "layers.json"
    assert {COST, PATH} <= resume._RESIDENCY_TRANSPORT_MEMORY_FIELDS
    contract = resume._resume_contract_from_config
    assert contract(cfg) == contract(base)
    cfg.training.blocks_to_swap = 1
    with pytest.raises(ValueError) as exc:
        validate_training_runtime_config(cfg)
    assert not re.search("unknown|unsupported key", str(exc.value), re.I)
    assert "TapeSAC requires resident" in str(exc.value)


@pytest.mark.parametrize("memory,reason", [
    ({COST: 1}, COST + ".*requires.*tape_sac"), ({PATH: "x"}, PATH + ".*requires.*tape_sac"),
    ({**POLICY, PATH: 1}, PATH + ".*str"),
    *[({**POLICY, COST: v}, COST + ".*(finite|number|nonnegative|>= 0|float)")
      for v in (False, "1", -1, float("nan"), float("inf"))],
])
def test_reload_validation(memory, reason):
    _reject(_payload(memory), reason)


def _controller(cost, search=False, path=""):
    factory = selective_checkpoint.make_tape_sac_policy
    assert "reload_cost_ms_per_gb" in inspect.signature(factory).parameters
    assert "layer_profile_path" in inspect.signature(factory).parameters
    return factory(128 / 2**30, dependency_search=search,
                   reload_cost_ms_per_gb=cost, layer_profile_path=path)


@pytest.mark.parametrize("search", [False, True])
def test_frontier_and_final_cost(search):
    # Three 64-byte candidates leave one saved slot and one transient slot.
    reloads = [0, 0, 1000000]
    totals = []
    for cost in (0., 2.):
        tape = sac._Tape(_controller(cost, search), (), None, None)
        tape.nodes = [SimpleNamespace(sizes=(64,), edges=(), time_ns=ns, reload_bytes=size)
                      for ns, size in zip((900, 600, 100), reloads)]
        tape.slots = [SimpleNamespace(edge=sac._Edge(i, 0), nbytes=64, storage=("cpu", i))
                      for i in range(3)]
        plan = tape._solve("a"*64, [True]*3, [0, 1, 2])
        assert plan.retained_bytes + plan.transient_bytes == 128
        assert plan.recompute_slots == ((0, 1) if cost else (1, 2))
        assert plan.estimated_replay_ns == (1500 if cost else 700)
        totals.append(sum(reloads[i] for i in plan.recompute_slots))
    assert totals[1] < totals[0]


def test_shared_reload_rounding():
    tape = sac._Tape(_controller(2.5), (), None, None)
    tape.nodes = [SimpleNamespace(sizes=(16,), time_ns=7, reload_bytes=b) for b in (1500, 0, 0)]
    peak, ns, shared = tape._replay_cost([{0, 1}, {0, 2}], 64)
    assert peak == 32 and shared == {0: 2}
    assert ns == 3*7 + round(1500 * 2.5 * 1e-3)


def _profile():
    return dict(version=1, architecture="tiny", layers=[
        dict(layer_id=i, module_prefix=str(i), reload_bytes=128, compute_ms=.2, activation_bytes=64)
        for i in range(2)])


@pytest.mark.parametrize("field,value", [
    ("layer_id", 0), ("layer_id", -1), ("layer_id", 2), ("module_prefix", "0"),
    ("reload_bytes", True), ("activation_bytes", 1.5), ("reload_bytes", -1),
    ("compute_ms", float("nan")), ("compute_ms", -1), ("architecture", "other"), ("version", 2),
])
def test_invalid_layer_profile(tmp_path, field, value):
    load = _require(sac, "load_tape_sac_layer_profile")
    data = _profile()
    target = data if field in data else data["layers"][1]
    target[field] = value
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError) as exc:
        load(path, architecture="tiny", num_layers=2)
    assert not re.search("unknown|unsupported key", str(exc.value), re.I)
    assert field in str(exc.value)


def test_capture_one_step(tmp_path):
    capture = _require(sac, "capture_tape_sac_layer_profile")
    load = _require(sac, "load_tape_sac_layer_profile")
    assert (Path(__file__).resolve().parents[1] / "scripts/tools/capture_tape_sac_trace.py").is_file()
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    steps = []

    def step():
        steps.append(1)
        model(torch.ones(4, 4)).sum().backward()

    path = tmp_path / "trace.json"
    capture(model, step, architecture="tiny", path=path)
    assert steps == [1]
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["version"] == 1 and data["architecture"] == "tiny"
    assert [r["layer_id"] for r in data["layers"]] == [0, 1]
    assert all(r["activation_bytes"] == 64 and r["compute_ms"] >= 0 for r in data["layers"])
    assert load(path, architecture="tiny", num_layers=2) is not None


def test_trainer_dependency_search_resume():
    from mirai.core.training.trainer import Trainer

    controller = sac.TapeSACController(128, dependency_search=True)
    state = controller.state_dict()
    assert state == dict(version=1, budget_bytes=128, plans={}, dependency_search=True)
    stub = torch.nn.Identity()
    trainer = SimpleNamespace(_tape_sac_controller=controller, loss_spike_detector=None, pipeline=stub,
                              timestep_sampler=stub, noise_generator=stub, training_policies=stub, objective=stub)
    Trainer.load_state_dict(trainer, dict(tape_sac=state, timestep_sampler={}, noise_generator={},
                                         training_policies={}, objective={}))
    assert trainer._tape_sac_controller.dependency_search


@pytest.mark.parametrize("change", ["cost", "path"])
def test_resume_discards_stale_plans(tmp_path, change):
    paths = [tmp_path / f"{i}.json" for i in range(2)]
    for path in paths:
        path.write_text(json.dumps(_profile()), encoding="utf8")
    original = _controller(1., True, str(paths[0]))
    original.plans["b"*64] = sac.TapeSACPlan("a"*64, (0,), 0, 64, 64, 200)
    state = original.state_dict()
    same = _controller(1., True, str(paths[0]))
    same.load_state_dict(state)
    assert same.plans == original.plans
    changed = _controller(2. if change == "cost" else 1., True, str(paths[int(change == "path")]))
    changed.load_state_dict(state)
    assert not changed.plans and changed.dependency_search


@pytest.mark.parametrize("names", [("0", "0.0"), ("0.0", "0"), ("", "0")])
def test_overlapping_layer_owners(tmp_path, names):
    path = tmp_path / "trace.json"
    model = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(4, 4)))
    with pytest.raises(ValueError, match="module_prefix"):
        sac.capture_tape_sac_layer_profile(model, lambda: pytest.fail("step ran"), architecture="tiny",
                                           path=path, module_prefixes=names)
    data = _profile()
    for layer, name in zip(data["layers"], names):
        layer["module_prefix"] = name
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="module_prefix"):
        sac.load_tape_sac_layer_profile(path)


def test_pipeline_transformer_profile(tmp_path):
    model = SimpleNamespace(transformer=torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU()))
    x = torch.ones(4, 4, requires_grad=True)
    path = tmp_path / "trace.json"
    data = sac.capture_tape_sac_layer_profile(model, lambda: model.transformer(x), architecture="tiny", path=path)
    assert [row["module_prefix"] for row in data["layers"]] == ["0", "1"]
    controller = sac.TapeSACController(4096, reload_cost_ms_per_gb=1., layer_profile_path=str(path))
    with controller.context(x, model) as tape:
        y = model.transformer(x)
        tape.set_output(y)
    y.sum().backward()
    assert x.grad is not None and sum(node.reload_bytes for node in tape.nodes) == 80
